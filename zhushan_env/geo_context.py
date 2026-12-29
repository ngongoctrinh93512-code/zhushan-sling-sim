"""Spatial-Temporal Point + Time + Contours Context Query SDK for Zhushan UAV platform.

Provides fast (< 150 ms warm) multi-layer geospatial, meteorological, terrain-contour,
road-network, and historical sortie context retrieval for arbitrary (lat, lon, timestamp)
queries, plus structured bundle export and batch file processing.

Usage (Python):
    from zhushan_env.geo_context import (
        query_point_context,
        save_context_bundle,
        query_file_context,
    )

Usage (CLI):
    python -m zhushan_env.geo_context --lat 28.829 --lon 104.001 \
        --time "2026-05-23 15:00" --radius 500 --out /tmp/ctx_demo
    python -m zhushan_env.geo_context --input-file points.csv --radius 500 --out /tmp/batch_demo
"""

from __future__ import annotations

import argparse
import atexit
import glob
import json
import math
import os
import re
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import contourpy
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point, box
from shapely.ops import nearest_points

# ---------------------------------------------------------------------------
# Default read-only data layer paths on gpu016
# ---------------------------------------------------------------------------
DEFAULT_PATHS: Dict[str, Any] = {
    "dem_pingshan": "/data/bamboo_econ_20261103/haotian_site/rasters/FABDEM_pingshan.tif",
    "dem_cop30_glob": "/data/bamboo_econ_20261103/dem/Cop30_N*_E*.tif",
    "bamboo_pingshan": "/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif",
    "bamboo_chuannan": "/data/bamboo_econ_20261103/inputs/bamboo/bamboo_chuannan_10m.tif",
    "road_dist_tif": "/data/bamboo_econ_20261103/out/sc_roads/road_dist_z17s2_x4.tif",
    "roads_geojson": "/data/bamboo_econ_20261103/roi/pingshan_roads.geojson",
    "s2_summer": "/data/bamboo_econ_20261103/haotian_site/rasters/county_s2_summer.tif",
    "sorties_parquet": "/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet",
}

EARTH_RADIUS_M: float = 6371000.0
WEB_MERCATOR_R: float = 6378137.0

SORTIE_COLUMNS: Tuple[str, ...] = (
    "base_lon",
    "base_lat",
    "far_lon",
    "far_lat",
    "date",
    "hour",
    "temp_c",
    "rh_pct",
    "wind_ms",
    "precip_hour_mm",
    "precip_day_mm",
    "precip_prev1d_mm",
    "precip_prev1_3d_mm",
    "rain_today",
    "wet_prev3",
    "weather_regime",
    "range_m",
    "dh_m",
    "slope_far",
    "elev_far",
    "payload_per_lap_kg",
    "platform_laps",
    "battery_start_pct",
    "battery_end_pct",
    "road_far_any_m",
    "road_far_hard_m",
    "bamboo_far_share",
    "model",
    "site_id",
)


# ---------------------------------------------------------------------------
# Coordinate & serialization helpers
# ---------------------------------------------------------------------------
def _local_meters_per_deg(lat_deg: float) -> Tuple[float, float]:
    """Return accurate WGS-84 (m_per_deg_lat, m_per_deg_lon) at given latitude."""
    phi = math.radians(lat_deg)
    m_per_deg_lat = (
        111132.92
        - 559.82 * math.cos(2.0 * phi)
        + 1.175 * math.cos(4.0 * phi)
    )
    m_per_deg_lon = (
        111412.84 * math.cos(phi)
        - 93.5 * math.cos(3.0 * phi)
    )
    return m_per_deg_lat, max(m_per_deg_lon, 1e-6)


def _latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Convert arrays of (lat, lon) in degrees to 3D unit-sphere coordinates."""
    lat_r = np.radians(lat_deg)
    lon_r = np.radians(lon_deg)
    cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def _chord_from_meters(dist_m: float) -> float:
    """Unit-sphere chord length corresponding to great-circle distance in meters."""
    return 2.0 * math.sin(min(max(dist_m, 0.0) / (2.0 * EARTH_RADIUS_M), math.pi / 2.0))


def _meters_from_chord(chord: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Great-circle distance in meters from unit-sphere chord length."""
    half = np.clip(np.asarray(chord) * 0.5, 0.0, 1.0)
    res = 2.0 * EARTH_RADIUS_M * np.arcsin(half)
    return float(res) if np.ndim(chord) == 0 else res


def _wgs84_to_epsg3857(lon_deg: np.ndarray, lat_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact spherical Web Mercator (EPSG:3857) projection matching PROJ/GDAL."""
    x = WEB_MERCATOR_R * np.radians(lon_deg)
    lat_clipped = np.clip(lat_deg, -85.05112878, 85.05112878)
    y = WEB_MERCATOR_R * np.log(np.tan(np.pi / 4.0 + np.radians(lat_clipped) * 0.5))
    return x, y


def _parse_timestamp(
    timestamp: Union[str, datetime, int, float, None],
) -> Tuple[Optional[str], Optional[str], Optional[int], Optional[int]]:
    """Parse flexible timestamp input into (iso_str, date_str, hour_int, date_ordinal)."""
    if timestamp is None:
        return None, None, None, None
    if isinstance(timestamp, float) and math.isnan(timestamp):
        return None, None, None, None

    dt: Optional[datetime] = None
    has_explicit_hour = True

    if isinstance(timestamp, pd.Timestamp):
        if pd.isna(timestamp):
            return None, None, None, None
        dt = timestamp.to_pydatetime()
    elif isinstance(timestamp, datetime):
        dt = timestamp
    elif isinstance(timestamp, (int, float)):
        dt = datetime.fromtimestamp(float(timestamp), tz=timezone.utc).replace(tzinfo=None)
    elif isinstance(timestamp, str):
        s = timestamp.strip()
        if not s or s.lower() in ("none", "null", "nan", "nat"):
            return None, None, None, None
        if re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", s):
            has_explicit_hour = False
        ts = pd.to_datetime(s)
        if pd.isna(ts):
            return None, None, None, None
        dt = ts.to_pydatetime()
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
    else:
        raise TypeError(f"Unsupported timestamp type: {type(timestamp).__name__}")

    date_str = dt.strftime("%Y-%m-%d")
    date_ord = dt.date().toordinal()
    hour_int = int(dt.hour) if has_explicit_hour else None
    iso_str = dt.isoformat(timespec="seconds") if has_explicit_hour else date_str
    return iso_str, date_str, hour_int, date_ord


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_bool(val: Any) -> Optional[bool]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return bool(val)


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN objects into strict RFC 8259 JSON types."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    return str(obj)


def _classify_muddy_risk(
    rain_today: Optional[bool],
    wet_prev3: Optional[bool],
    precip_day_mm: Optional[float],
    precip_prev1_3d_mm: Optional[float],
    weather_regime: Optional[str],
) -> str:
    """Classify rural bamboo-forest ground muddy risk into low / medium / high."""
    p_day = precip_day_mm if precip_day_mm is not None else 0.0
    p_prev3 = precip_prev1_3d_mm if precip_prev1_3d_mm is not None else 0.0
    if (
        (rain_today and wet_prev3)
        or weather_regime == "前湿今雨"
        or p_day >= 10.0
        or p_prev3 >= 25.0
    ):
        return "high"
    if (
        bool(rain_today)
        or bool(wet_prev3)
        or weather_regime in ("前湿今晴", "前干今雨")
        or p_day >= 2.0
        or p_prev3 >= 10.0
    ):
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Lazy singleton data store (opened rasters, STRtree, KD-trees, weather index)
# ---------------------------------------------------------------------------
class _GeoContextStore:
    """Module-level lazy cache for rasters, vector road index, and parquet KD-trees."""

    def __init__(self, paths: Optional[Dict[str, Any]] = None) -> None:
        self.paths: Dict[str, Any] = dict(DEFAULT_PATHS)
        if paths:
            self.paths.update(paths)

        self._rasters_loaded = False
        self.dem_pingshan: Optional[rasterio.DatasetReader] = None
        self.dem_cop30: List[rasterio.DatasetReader] = []
        self.bamboo_pingshan: Optional[rasterio.DatasetReader] = None
        self.bamboo_chuannan: Optional[rasterio.DatasetReader] = None
        self.road_dist_tif: Optional[rasterio.DatasetReader] = None
        self.road_dist_wgs84_bounds: Optional[Tuple[float, float, float, float]] = None
        self.s2_summer: Optional[rasterio.DatasetReader] = None

        self._roads_loaded = False
        self.road_geoms: List[LineString] = []
        self.road_props: List[Dict[str, Any]] = []
        self.road_tree: Optional[STRtree] = None
        self.road_bounds: Optional[Tuple[float, float, float, float]] = None

        self._sorties_loaded = False
        self.sorties_df: Optional[pd.DataFrame] = None
        self.tree_far: Optional[cKDTree] = None
        self.tree_base: Optional[cKDTree] = None
        self.far_xyz: Optional[np.ndarray] = None
        self.base_xyz: Optional[np.ndarray] = None

        self.wx_cell_coords: Optional[np.ndarray] = None  # (N_cells, 2) [lat, lon]
        self.wx_cell_tree: Optional[cKDTree] = None
        self.wx_daily_by_cell: Dict[int, Dict[str, np.ndarray]] = {}
        self.wx_hourly_by_cell_date: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}

    def close(self) -> None:
        for ds in (
            [self.dem_pingshan, self.bamboo_pingshan, self.bamboo_chuannan, self.road_dist_tif, self.s2_summer]
            + list(self.dem_cop30)
        ):
            if ds is not None:
                try:
                    ds.close()
                except Exception:
                    pass
        self.dem_pingshan = None
        self.dem_cop30 = []
        self.bamboo_pingshan = None
        self.bamboo_chuannan = None
        self.road_dist_tif = None
        self.s2_summer = None
        self._rasters_loaded = False

    def ensure_rasters(self) -> None:
        if self._rasters_loaded:
            return
        self._rasters_loaded = True

        def _try_open(p: str) -> Optional[rasterio.DatasetReader]:
            if p and os.path.exists(p):
                return rasterio.open(p)
            return None

        self.dem_pingshan = _try_open(self.paths["dem_pingshan"])
        cop_files = sorted(glob.glob(self.paths["dem_cop30_glob"]))
        self.dem_cop30 = [rasterio.open(f) for f in cop_files if os.path.exists(f)]
        self.bamboo_pingshan = _try_open(self.paths["bamboo_pingshan"])
        self.bamboo_chuannan = _try_open(self.paths["bamboo_chuannan"])
        self.road_dist_tif = _try_open(self.paths["road_dist_tif"])
        if self.road_dist_tif is not None:
            b = self.road_dist_tif.bounds
            lon_min = math.degrees(b.left / WEB_MERCATOR_R)
            lon_max = math.degrees(b.right / WEB_MERCATOR_R)
            lat_min = math.degrees(2.0 * math.atan(math.exp(b.bottom / WEB_MERCATOR_R)) - math.pi / 2.0)
            lat_max = math.degrees(2.0 * math.atan(math.exp(b.top / WEB_MERCATOR_R)) - math.pi / 2.0)
            self.road_dist_wgs84_bounds = (lon_min, lat_min, lon_max, lat_max)
        self.s2_summer = _try_open(self.paths["s2_summer"])

    def ensure_roads(self) -> None:
        if self._roads_loaded:
            return
        self._roads_loaded = True
        rp = self.paths["roads_geojson"]
        if not rp or not os.path.exists(rp):
            return
        with open(rp, "r", encoding="utf-8") as f:
            gj = json.load(f)
        geoms: List[LineString] = []
        props: List[Dict[str, Any]] = []
        minx = float("inf")
        miny = float("inf")
        maxx = float("-inf")
        maxy = float("-inf")
        for feat in gj.get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            gtype = geom.get("type")
            coords = geom.get("coordinates")
            if gtype == "LineString" and coords and len(coords) >= 2:
                ls = LineString(coords)
                if not ls.is_empty:
                    geoms.append(ls)
                    props.append(dict(feat.get("properties") or {}))
                    b = ls.bounds
                    minx = min(minx, b[0])
                    miny = min(miny, b[1])
                    maxx = max(maxx, b[2])
                    maxy = max(maxy, b[3])
            elif gtype == "MultiLineString" and coords:
                for part in coords:
                    if part and len(part) >= 2:
                        ls = LineString(part)
                        if not ls.is_empty:
                            geoms.append(ls)
                            props.append(dict(feat.get("properties") or {}))
                            b = ls.bounds
                            minx = min(minx, b[0])
                            miny = min(miny, b[1])
                            maxx = max(maxx, b[2])
                            maxy = max(maxy, b[3])
        if geoms:
            self.road_geoms = geoms
            self.road_props = props
            self.road_tree = STRtree(geoms)
            self.road_bounds = (minx, miny, maxx, maxy)

    def ensure_sorties(self) -> None:
        if self._sorties_loaded:
            return
        self._sorties_loaded = True
        pq_path = self.paths["sorties_parquet"]
        if not pq_path or not os.path.exists(pq_path):
            return

        df = pd.read_parquet(pq_path, columns=list(SORTIE_COLUMNS))
        self.sorties_df = df

        far_lat = df["far_lat"].to_numpy(dtype=np.float64)
        far_lon = df["far_lon"].to_numpy(dtype=np.float64)
        base_lat = df["base_lat"].to_numpy(dtype=np.float64)
        base_lon = df["base_lon"].to_numpy(dtype=np.float64)

        self.far_xyz = _latlon_to_unit_xyz(far_lat, far_lon)
        self.base_xyz = _latlon_to_unit_xyz(base_lat, base_lon)
        self.tree_far = cKDTree(self.far_xyz)
        self.tree_base = cKDTree(self.base_xyz)

        self._build_weather_index(df)

    def _build_weather_index(self, df: pd.DataFrame) -> None:
        wx_mask = df["precip_day_mm"].notna().to_numpy()
        if not np.any(wx_mask):
            return
        wdf = df.loc[
            wx_mask,
            [
                "far_lat",
                "far_lon",
                "date",
                "hour",
                "temp_c",
                "rh_pct",
                "wind_ms",
                "precip_hour_mm",
                "precip_day_mm",
                "precip_prev1d_mm",
                "precip_prev1_3d_mm",
                "rain_today",
                "wet_prev3",
                "weather_regime",
            ],
        ].copy()

        lat_r = np.round(wdf["far_lat"].to_numpy(dtype=np.float64), 2)
        lon_r = np.round(wdf["far_lon"].to_numpy(dtype=np.float64), 2)
        cell_key = (np.round(lat_r * 100).astype(np.int64) * 100000) + np.round(lon_r * 100).astype(np.int64)
        _, inv = np.unique(cell_key, return_inverse=True)

        wdf["cell_id"] = inv.astype(np.int32)
        # Fast vectorized ordinal calculation from datetime64[us]
        epoch_ord = datetime(1970, 1, 1).toordinal()
        days_since_epoch = wdf["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
        wdf["date_ord"] = (days_since_epoch + epoch_ord).astype(np.int32)

        cell_centroids = wdf.groupby("cell_id", sort=True)[["far_lat", "far_lon"]].mean()
        self.wx_cell_coords = cell_centroids.to_numpy(dtype=np.float64)
        cell_xyz = _latlon_to_unit_xyz(self.wx_cell_coords[:, 0], self.wx_cell_coords[:, 1])
        self.wx_cell_tree = cKDTree(cell_xyz)

        daily = (
            wdf.groupby(["cell_id", "date_ord"], sort=True)
            .agg(
                temp_c=("temp_c", "median"),
                rh_pct=("rh_pct", "median"),
                wind_ms=("wind_ms", "median"),
                precip_hour_mm=("precip_hour_mm", "median"),
                precip_day_mm=("precip_day_mm", "first"),
                precip_prev1d_mm=("precip_prev1d_mm", "first"),
                precip_prev1_3d_mm=("precip_prev1_3d_mm", "first"),
                rain_today=("rain_today", "first"),
                wet_prev3=("wet_prev3", "first"),
                weather_regime=("weather_regime", "first"),
            )
            .reset_index()
        )
        cids = daily["cell_id"].to_numpy(dtype=np.int32)
        split_idx = np.flatnonzero(np.diff(cids)) + 1
        starts = np.concatenate(([0], split_idx))
        ends = np.concatenate((split_idx, [len(cids)]))

        col_arrays = {
            "date_ord": daily["date_ord"].to_numpy(dtype=np.int32),
            "temp_c": daily["temp_c"].to_numpy(dtype=np.float32),
            "rh_pct": daily["rh_pct"].to_numpy(dtype=np.float32),
            "wind_ms": daily["wind_ms"].to_numpy(dtype=np.float32),
            "precip_hour_mm": daily["precip_hour_mm"].to_numpy(dtype=np.float32),
            "precip_day_mm": daily["precip_day_mm"].to_numpy(dtype=np.float32),
            "precip_prev1d_mm": daily["precip_prev1d_mm"].to_numpy(dtype=np.float32),
            "precip_prev1_3d_mm": daily["precip_prev1_3d_mm"].to_numpy(dtype=np.float32),
            "rain_today": daily["rain_today"].to_numpy(dtype=object),
            "wet_prev3": daily["wet_prev3"].to_numpy(dtype=object),
            "weather_regime": daily["weather_regime"].to_numpy(dtype=object),
        }
        daily_by_cell: Dict[int, Dict[str, np.ndarray]] = {}
        for s, e in zip(starts, ends):
            cid = int(cids[s])
            daily_by_cell[cid] = {k: v[s:e] for k, v in col_arrays.items()}
        self.wx_daily_by_cell = daily_by_cell

        hr_mask = wdf["hour"].notna().to_numpy() & wdf["temp_c"].notna().to_numpy()
        if np.any(hr_mask):
            hdf = wdf.loc[
                hr_mask,
                ["cell_id", "date_ord", "hour", "temp_c", "rh_pct", "wind_ms", "precip_hour_mm"],
            ].copy()
            hdf["hour_int"] = hdf["hour"].round().astype(np.int16)
            hourly = (
                hdf.groupby(["cell_id", "date_ord", "hour_int"], sort=True)
                .agg(
                    temp_c=("temp_c", "median"),
                    rh_pct=("rh_pct", "median"),
                    wind_ms=("wind_ms", "median"),
                    precip_hour_mm=("precip_hour_mm", "median"),
                )
                .reset_index()
            )
            h_cid = hourly["cell_id"].to_numpy(dtype=np.int32)
            h_ord = hourly["date_ord"].to_numpy(dtype=np.int32)
            h_key = h_cid.astype(np.int64) * 10_000_000 + h_ord.astype(np.int64)
            h_split = np.flatnonzero(np.diff(h_key)) + 1
            h_starts = np.concatenate(([0], h_split))
            h_ends = np.concatenate((h_split, [len(h_key)]))
            h_cols = {
                "hour_int": hourly["hour_int"].to_numpy(dtype=np.int16),
                "temp_c": hourly["temp_c"].to_numpy(dtype=np.float32),
                "rh_pct": hourly["rh_pct"].to_numpy(dtype=np.float32),
                "wind_ms": hourly["wind_ms"].to_numpy(dtype=np.float32),
                "precip_hour_mm": hourly["precip_hour_mm"].to_numpy(dtype=np.float32),
            }
            hourly_map: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
            for s, e in zip(h_starts, h_ends):
                hourly_map[(int(h_cid[s]), int(h_ord[s]))] = {k: v[s:e] for k, v in h_cols.items()}
            self.wx_hourly_by_cell_date = hourly_map


_STORE: Optional[_GeoContextStore] = None


def get_store() -> _GeoContextStore:
    global _STORE
    if _STORE is None:
        _STORE = _GeoContextStore()
        atexit.register(_STORE.close)
    return _STORE


def close_store() -> None:
    global _STORE
    if _STORE is not None:
        _STORE.close()
        _STORE = None


# ---------------------------------------------------------------------------
# Fast raster window sampling onto arbitrary target grids
# ---------------------------------------------------------------------------
def _bbox_intersects(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _sample_raster_grid(
    ds: rasterio.DatasetReader,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    order: int = 1,
    nodata_override: Optional[float] = None,
    band: int = 1,
) -> np.ndarray:
    """Sample a single raster band onto 2D target (x_coords, y_coords) in dataset CRS.

    Returns a float32 array of shape x_coords.shape with np.nan outside valid coverage.
    """
    out = np.full(x_coords.shape, np.nan, dtype=np.float32)
    xmin = float(np.min(x_coords))
    xmax = float(np.max(x_coords))
    ymin = float(np.min(y_coords))
    ymax = float(np.max(y_coords))
    b = ds.bounds
    if not _bbox_intersects((xmin, ymin, xmax, ymax), (b.left, b.bottom, b.right, b.top)):
        return out

    win = from_bounds(xmin, ymin, xmax, ymax, transform=ds.transform)
    col_off = int(math.floor(win.col_off)) - 2
    row_off = int(math.floor(win.row_off)) - 2
    col_end = int(math.ceil(win.col_off + win.width)) + 2
    row_end = int(math.ceil(win.row_off + win.height)) + 2

    col_off_c = max(0, col_off)
    row_off_c = max(0, row_off)
    col_end_c = min(ds.width, col_end)
    row_end_c = min(ds.height, row_end)
    if col_end_c <= col_off_c or row_end_c <= row_off_c:
        return out

    read_win = Window(col_off_c, row_off_c, col_end_c - col_off_c, row_end_c - row_off_c)
    raw = ds.read(band, window=read_win).astype(np.float32)

    nd = nodata_override if nodata_override is not None else ds.nodata
    if nd is not None and math.isfinite(float(nd)):
        raw[raw == float(nd)] = np.nan

    inv_t = ~ds.transform
    fcol = inv_t.a * x_coords + inv_t.b * y_coords + inv_t.c - 0.5 - col_off_c
    frow = inv_t.d * x_coords + inv_t.e * y_coords + inv_t.f - 0.5 - row_off_c

    h, w = raw.shape
    in_bounds = (frow >= -0.5) & (frow <= h - 0.5) & (fcol >= -0.5) & (fcol <= w - 0.5)
    if not np.any(in_bounds):
        return out

    coords = np.vstack((frow[in_bounds], fcol[in_bounds]))
    if order == 0:
        sampled = map_coordinates(raw, coords, order=0, mode="nearest", prefilter=False)
    else:
        if np.isnan(raw).any():
            valid_mask = (~np.isnan(raw)).astype(np.float32)
            filled = np.where(np.isnan(raw), 0.0, raw)
            num = map_coordinates(filled, coords, order=1, mode="nearest", prefilter=False)
            den = map_coordinates(valid_mask, coords, order=1, mode="nearest", prefilter=False)
            sampled = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)
        else:
            sampled = map_coordinates(raw, coords, order=1, mode="nearest", prefilter=False)

    out[in_bounds] = sampled.astype(np.float32)
    return out


def _sample_single_point_dem(store: _GeoContextStore, lat: float, lon: float) -> Optional[float]:
    """Sample bare-earth DEM elevation (m) at a single (lat, lon) point."""
    x_arr = np.array([[lon]], dtype=np.float64)
    y_arr = np.array([[lat]], dtype=np.float64)
    if store.dem_pingshan is not None:
        v = _sample_raster_grid(store.dem_pingshan, x_arr, y_arr, order=1)[0, 0]
        if math.isfinite(float(v)):
            return float(v)
    for ds in store.dem_cop30:
        v = _sample_raster_grid(ds, x_arr, y_arr, order=1)[0, 0]
        if math.isfinite(float(v)):
            return float(v)
    return None


# ---------------------------------------------------------------------------
# Contours extraction (RFC 7946 WGS-84 LineStrings via contourpy)
# ---------------------------------------------------------------------------
def _extract_contours_geojson(
    x_m: np.ndarray,
    y_m: np.ndarray,
    elev_m: np.ndarray,
    lat0: float,
    lon0: float,
    m_per_deg_lat: float,
    m_per_deg_lon: float,
    contour_interval_m: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Extract RFC 7946 FeatureCollection of contour LineStrings and summary dict."""
    valid = np.isfinite(elev_m)
    if not np.any(valid) or contour_interval_m <= 0:
        return (
            {"type": "FeatureCollection", "features": []},
            {
                "n_lines": 0,
                "elev_min_m": None,
                "elev_max_m": None,
                "interval_m": float(contour_interval_m),
            },
        )

    z_min = float(np.nanmin(elev_m))
    z_max = float(np.nanmax(elev_m))
    interval = float(contour_interval_m)
    major_step = 5.0 * interval

    lvl_start = math.ceil(z_min / interval) * interval
    lvl_end = math.floor(z_max / interval) * interval

    features: List[Dict[str, Any]] = []
    if lvl_end >= lvl_start:
        n_levels = int(round((lvl_end - lvl_start) / interval)) + 1
        levels = [lvl_start + i * interval for i in range(n_levels)]

        cg = contourpy.contour_generator(
            x=x_m.astype(np.float64),
            y=y_m.astype(np.float64),
            z=elev_m.astype(np.float64),
            line_type=contourpy.LineType.Separate,
        )
        inv_lon = 1.0 / m_per_deg_lon
        inv_lat = 1.0 / m_per_deg_lat

        for lvl in levels:
            lines = cg.lines(lvl)
            if not lines:
                continue
            rem = abs(lvl / major_step - round(lvl / major_step))
            is_major = rem < 1e-6
            lvl_val = round(float(lvl), 3)
            for seg in lines:
                if seg.shape[0] < 2:
                    continue
                lons = lon0 + seg[:, 0] * inv_lon
                lats = lat0 + seg[:, 1] * inv_lat
                coords = [
                    [round(float(lo), 6), round(float(la), 6)]
                    for lo, la in zip(lons, lats)
                ]
                if len(coords) < 2:
                    continue
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "LineString", "coordinates": coords},
                        "properties": {
                            "elevation_m": lvl_val,
                            "is_major": bool(is_major),
                        },
                    }
                )

    fc = {"type": "FeatureCollection", "features": features}
    summary = {
        "n_lines": len(features),
        "elev_min_m": round(z_min, 2),
        "elev_max_m": round(z_max, 2),
        "interval_m": interval,
    }
    return fc, summary


# ---------------------------------------------------------------------------
# Vector roads query & clipping
# ---------------------------------------------------------------------------
def _query_roads_vector(
    store: _GeoContextStore,
    lat0: float,
    lon0: float,
    m_per_deg_lat: float,
    m_per_deg_lon: float,
    radius_m: float,
) -> Tuple[
    bool,
    Dict[str, Any],
    Optional[Dict[str, Any]],
    Optional[float],
    Optional[float],
    Optional[float],
]:
    """Query pingshan_roads.geojson within radius_m and locate nearest road / Pad A."""
    empty_fc: Dict[str, Any] = {"type": "FeatureCollection", "features": []}
    if store.road_tree is None or store.road_bounds is None:
        return False, empty_fc, None, None, None, None

    margin_deg = 5000.0 / 111000.0
    rb = store.road_bounds
    if not (
        (rb[0] - margin_deg) <= lon0 <= (rb[2] + margin_deg)
        and (rb[1] - margin_deg) <= lat0 <= (rb[3] + margin_deg)
    ):
        return False, empty_fc, None, None, None, None

    search_m = max(radius_m + 50.0, 2500.0)
    dlon = search_m / m_per_deg_lon
    dlat = search_m / m_per_deg_lat
    query_box = box(lon0 - dlon, lat0 - dlat, lon0 + dlon, lat0 + dlat)
    cand_idxs = store.road_tree.query(query_box)
    if len(cand_idxs) == 0:
        nearest_idx = store.road_tree.nearest(Point(lon0, lat0))
        cand_idxs = np.array([int(nearest_idx)], dtype=np.int64)

    origin = Point(0.0, 0.0)
    clip_circle = origin.buffer(radius_m, quad_segs=24)

    inv_lon = 1.0 / m_per_deg_lon
    inv_lat = 1.0 / m_per_deg_lat

    best_dist = float("inf")
    best_x = 0.0
    best_y = 0.0
    clipped_features: List[Dict[str, Any]] = []

    for idx in cand_idxs:
        ls = store.road_geoms[int(idx)]
        arr = np.asarray(ls.coords, dtype=np.float64)
        xm = (arr[:, 0] - lon0) * m_per_deg_lon
        ym = (arr[:, 1] - lat0) * m_per_deg_lat
        ls_m = LineString(np.column_stack((xm, ym)))

        d = float(origin.distance(ls_m))
        if d < best_dist:
            best_dist = d
            _, p_road = nearest_points(origin, ls_m)
            best_x = float(p_road.x)
            best_y = float(p_road.y)

        if d <= radius_m:
            inter = ls_m.intersection(clip_circle)
            if inter.is_empty:
                continue
            parts: List[LineString] = []
            if isinstance(inter, LineString):
                parts = [inter]
            elif isinstance(inter, MultiLineString):
                parts = list(inter.geoms)
            elif hasattr(inter, "geoms"):
                parts = [g for g in inter.geoms if isinstance(g, LineString)]

            base_props = dict(store.road_props[int(idx)])
            base_props["dist_to_query_m"] = round(d, 2)
            for part in parts:
                p_arr = np.asarray(part.coords, dtype=np.float64)
                if p_arr.shape[0] < 2:
                    continue
                coords = [
                    [round(float(lon0 + px * inv_lon), 6), round(float(lat0 + py * inv_lat), 6)]
                    for px, py in p_arr
                ]
                clipped_features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "LineString", "coordinates": coords},
                        "properties": dict(base_props),
                    }
                )

    if not math.isfinite(best_dist):
        return True, empty_fc, None, None, None, None

    nr_lon = round(lon0 + best_x * inv_lon, 6)
    nr_lat = round(lat0 + best_y * inv_lat, 6)
    nr_dist = round(best_dist, 2)
    pad_a_elev = _sample_single_point_dem(store, nr_lat, nr_lon)
    pad_a = {
        "lat": nr_lat,
        "lon": nr_lon,
        "dist_m": nr_dist,
        "elev_m": round(pad_a_elev, 2) if pad_a_elev is not None else None,
    }
    fc = {"type": "FeatureCollection", "features": clipped_features}
    return True, fc, pad_a, nr_lon, nr_lat, nr_dist


# ---------------------------------------------------------------------------
# Weather matching from 02_竹山架次.parquet ERA5 index
# ---------------------------------------------------------------------------
def _query_weather(
    store: _GeoContextStore,
    lat: float,
    lon: float,
    date_ord: Optional[int],
    hour_int: Optional[int],
) -> Tuple[bool, Dict[str, Any]]:
    """Match (lat, lon, date/hour) to nearest-in-date within exact/nearby ERA5 cells."""
    empty_wx = {
        "match_mode": "no_data",
        "matched_date": None,
        "matched_hour": None,
        "day_diff": None,
        "spatial_dist_km": None,
        "temp_c": None,
        "rh_pct": None,
        "wind_ms": None,
        "precip_hour_mm": None,
        "precip_day_mm": None,
        "precip_prev1d_mm": None,
        "precip_prev1_3d_mm": None,
        "rain_today": None,
        "wet_prev3": None,
        "weather_regime": None,
        "ground_muddy_risk": "low",
    }
    if store.wx_cell_tree is None or store.wx_cell_coords is None:
        return False, empty_wx

    q_xyz = _latlon_to_unit_xyz(np.array([lat]), np.array([lon]))[0]

    cand_cells: List[int] = []
    tier = "local_25km"
    for r_km, label in ((25.0, "local_25km"), (100.0, "regional_100km")):
        hits = store.wx_cell_tree.query_ball_point(q_xyz, _chord_from_meters(r_km * 1000.0))
        if hits:
            cand_cells = list(hits)
            tier = label
            break
    if not cand_cells:
        k = min(5, len(store.wx_cell_coords))
        _, idxs = store.wx_cell_tree.query(q_xyz, k=k)
        cand_cells = [int(i) for i in np.atleast_1d(idxs)]
        tier = "distant_fallback"

    cand_xyz = _latlon_to_unit_xyz(
        store.wx_cell_coords[cand_cells, 0],
        store.wx_cell_coords[cand_cells, 1],
    )
    chords = np.linalg.norm(cand_xyz - q_xyz, axis=1)
    dists_km = _meters_from_chord(chords) / 1000.0

    best_score: Optional[Tuple[int, float]] = None
    best_cid: int = -1
    best_row_idx: int = -1
    best_dist_km: float = float("inf")
    best_day_diff: Optional[int] = None

    for cid, d_km in zip(cand_cells, dists_km):
        rec = store.wx_daily_by_cell.get(cid)
        if rec is None:
            continue
        ords = rec["date_ord"]
        if len(ords) == 0:
            continue
        if date_ord is not None:
            pos = int(np.searchsorted(ords, date_ord))
            candidates_pos = []
            if pos < len(ords):
                candidates_pos.append(pos)
            if pos > 0:
                candidates_pos.append(pos - 1)
            for p in candidates_pos:
                dd = abs(int(ords[p]) - date_ord)
                score = (dd, float(d_km))
                if best_score is None or score < best_score:
                    best_score = score
                    best_cid = cid
                    best_row_idx = p
                    best_dist_km = float(d_km)
                    best_day_diff = dd
        else:
            p = len(ords) - 1
            score = (0, float(d_km))
            if best_score is None or score < best_score:
                best_score = score
                best_cid = cid
                best_row_idx = p
                best_dist_km = float(d_km)
                best_day_diff = None

    if best_cid < 0:
        return False, empty_wx

    rec = store.wx_daily_by_cell[best_cid]
    matched_ord = int(rec["date_ord"][best_row_idx])
    matched_date = datetime.fromordinal(matched_ord).strftime("%Y-%m-%d")

    temp_c = _safe_float(rec["temp_c"][best_row_idx])
    rh_pct = _safe_float(rec["rh_pct"][best_row_idx])
    wind_ms = _safe_float(rec["wind_ms"][best_row_idx])
    precip_hour_mm = _safe_float(rec["precip_hour_mm"][best_row_idx])
    precip_day_mm = _safe_float(rec["precip_day_mm"][best_row_idx])
    precip_prev1d_mm = _safe_float(rec["precip_prev1d_mm"][best_row_idx])
    precip_prev1_3d_mm = _safe_float(rec["precip_prev1_3d_mm"][best_row_idx])
    rain_today = _safe_bool(rec["rain_today"][best_row_idx])
    wet_prev3 = _safe_bool(rec["wet_prev3"][best_row_idx])
    regime_raw = rec["weather_regime"][best_row_idx]
    weather_regime = str(regime_raw) if regime_raw is not None and not pd.isna(regime_raw) else None

    matched_hour: Optional[int] = None
    hour_diff: Optional[int] = None
    hrec = store.wx_hourly_by_cell_date.get((best_cid, matched_ord))
    if hrec is not None and len(hrec["hour_int"]) > 0:
        hrs = hrec["hour_int"]
        if hour_int is not None:
            h_idx = int(np.argmin(np.abs(hrs.astype(np.int32) - hour_int)))
            hour_diff = abs(int(hrs[h_idx]) - hour_int)
        else:
            h_idx = int(np.argmin(np.abs(hrs.astype(np.int32) - 12)))
        matched_hour = int(hrs[h_idx])
        temp_c = _safe_float(hrec["temp_c"][h_idx])
        rh_pct = _safe_float(hrec["rh_pct"][h_idx])
        wind_ms = _safe_float(hrec["wind_ms"][h_idx])
        precip_hour_mm = _safe_float(hrec["precip_hour_mm"][h_idx])

    if date_ord is None:
        match_mode = "nearest_spatial_latest" if best_dist_km <= 100.0 else "distant_spatial_latest"
    elif tier == "distant_fallback":
        match_mode = "distant_fallback"
    elif best_day_diff == 0 and hour_diff == 0 and best_dist_km <= 5.0:
        match_mode = "exact_cell_date_hour"
    elif best_day_diff == 0 and hour_diff is not None and hour_diff <= 2 and best_dist_km <= 25.0:
        match_mode = "nearby_cell_exact_date_hour"
    elif best_day_diff == 0:
        match_mode = "exact_date_nearby_cell"
    elif best_day_diff is not None and best_day_diff <= 7:
        match_mode = "nearest_date_local_cell"
    else:
        match_mode = "nearest_date_fallback"

    muddy = _classify_muddy_risk(
        rain_today=rain_today,
        wet_prev3=wet_prev3,
        precip_day_mm=precip_day_mm,
        precip_prev1_3d_mm=precip_prev1_3d_mm,
        weather_regime=weather_regime,
    )

    weather_ok = bool(best_dist_km <= 200.0)
    wx_dict = {
        "match_mode": match_mode,
        "matched_date": matched_date,
        "matched_hour": matched_hour,
        "day_diff": best_day_diff,
        "spatial_dist_km": round(best_dist_km, 3),
        "temp_c": round(temp_c, 2) if temp_c is not None else None,
        "rh_pct": round(rh_pct, 2) if rh_pct is not None else None,
        "wind_ms": round(wind_ms, 2) if wind_ms is not None else None,
        "precip_hour_mm": round(precip_hour_mm, 3) if precip_hour_mm is not None else None,
        "precip_day_mm": round(precip_day_mm, 3) if precip_day_mm is not None else None,
        "precip_prev1d_mm": round(precip_prev1d_mm, 3) if precip_prev1d_mm is not None else None,
        "precip_prev1_3d_mm": round(precip_prev1_3d_mm, 3) if precip_prev1_3d_mm is not None else None,
        "rain_today": rain_today,
        "wet_prev3": wet_prev3,
        "weather_regime": weather_regime,
        "ground_muddy_risk": muddy,
    }
    return weather_ok, wx_dict


# ---------------------------------------------------------------------------
# Nearby historical sorties query (checking both far_lat/lon and base_lat/lon)
# ---------------------------------------------------------------------------
def _query_nearby_history(
    store: _GeoContextStore,
    lat: float,
    lon: float,
    radius_m: float,
) -> Tuple[bool, Dict[str, Any], Dict[str, Optional[float]]]:
    """Query historical sorties within radius_m and return fallback terrain/road stats."""
    empty_hist = {
        "n_sorties": 0,
        "n_sites": 0,
        "model_counts": {},
        "med_range_m": None,
        "med_dh_m": None,
        "med_payload_kg": None,
        "med_laps": None,
        "med_end_soc_pct": None,
        "nearest_sortie_m": None,
        "top_pads": [],
    }
    fallback_point: Dict[str, Optional[float]] = {
        "elev_m": None,
        "slope_deg": None,
        "road_dist_m": None,
        "bamboo_share": None,
    }
    if store.sorties_df is None or store.tree_far is None or store.tree_base is None:
        return False, empty_hist, fallback_point

    q_xyz = _latlon_to_unit_xyz(np.array([lat]), np.array([lon]))[0]
    r_chord = _chord_from_meters(radius_m)

    idx_far = store.tree_far.query_ball_point(q_xyz, r_chord)
    idx_base = store.tree_base.query_ball_point(q_xyz, r_chord)

    d_far_1, i_far_1 = store.tree_far.query(q_xyz, k=1)
    d_base_1, i_base_1 = store.tree_base.query(q_xyz, k=1)
    nearest_m = float(_meters_from_chord(min(float(d_far_1), float(d_base_1))))

    if idx_far or idx_base:
        union_idx = np.unique(
            np.concatenate(
                (
                    np.asarray(idx_far, dtype=np.int64),
                    np.asarray(idx_base, dtype=np.int64),
                )
            )
        )
    else:
        union_idx = np.empty(0, dtype=np.int64)

    df = store.sorties_df
    if len(union_idx) == 0:
        empty_hist["nearest_sortie_m"] = round(nearest_m, 2)
        if nearest_m <= 2000.0:
            near_i = int(i_far_1 if d_far_1 <= d_base_1 else i_base_1)
            row = df.iloc[near_i]
            fallback_point["elev_m"] = _safe_float(row["elev_far"])
            fallback_point["slope_deg"] = _safe_float(row["slope_far"])
            fallback_point["road_dist_m"] = _safe_float(row["road_far_any_m"])
            fallback_point["bamboo_share"] = _safe_float(row["bamboo_far_share"])
        return False, empty_hist, fallback_point

    sub = df.iloc[union_idx]
    c_far = np.linalg.norm(store.far_xyz[union_idx] - q_xyz, axis=1)
    c_base = np.linalg.norm(store.base_xyz[union_idx] - q_xyz, axis=1)
    dists_m = _meters_from_chord(np.minimum(c_far, c_base))

    def _nanmed(series: pd.Series) -> Optional[float]:
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return None
        return round(float(np.median(arr)), 3)

    models_raw = sub["model"].dropna().astype(str).tolist()
    model_counts = dict(Counter(models_raw).most_common())
    n_sites = int(sub["site_id"].nunique(dropna=True))

    pad_df = pd.DataFrame(
        {
            "site_id": sub["site_id"].astype(str).to_numpy(),
            "base_lat": sub["base_lat"].to_numpy(dtype=np.float64),
            "base_lon": sub["base_lon"].to_numpy(dtype=np.float64),
            "far_lat": sub["far_lat"].to_numpy(dtype=np.float64),
            "far_lon": sub["far_lon"].to_numpy(dtype=np.float64),
            "range_m": sub["range_m"].to_numpy(dtype=np.float64),
            "dh_m": sub["dh_m"].to_numpy(dtype=np.float64),
            "dist_m": dists_m,
        }
    )
    grouped = (
        pad_df.groupby("site_id", sort=False)
        .agg(
            n_sorties=("dist_m", "size"),
            base_lat=("base_lat", "median"),
            base_lon=("base_lon", "median"),
            far_lat=("far_lat", "median"),
            far_lon=("far_lon", "median"),
            range_m=("range_m", "median"),
            dh_m=("dh_m", "median"),
            dist_m=("dist_m", "min"),
        )
        .reset_index()
        .sort_values(by=["n_sorties", "dist_m"], ascending=[False, True])
        .head(5)
    )
    top_pads = [
        {
            "site_id": str(r["site_id"]),
            "n_sorties": int(r["n_sorties"]),
            "base_lat": round(float(r["base_lat"]), 6),
            "base_lon": round(float(r["base_lon"]), 6),
            "far_lat": round(float(r["far_lat"]), 6),
            "far_lon": round(float(r["far_lon"]), 6),
            "range_m": round(float(r["range_m"]), 2),
            "dh_m": round(float(r["dh_m"]), 2),
            "dist_m": round(float(r["dist_m"]), 2),
        }
        for _, r in grouped.iterrows()
    ]

    fallback_point["elev_m"] = _nanmed(sub["elev_far"])
    fallback_point["slope_deg"] = _nanmed(sub["slope_far"])
    fallback_point["road_dist_m"] = _nanmed(sub["road_far_any_m"])
    fallback_point["bamboo_share"] = _nanmed(sub["bamboo_far_share"])

    hist = {
        "n_sorties": int(len(union_idx)),
        "n_sites": n_sites,
        "model_counts": model_counts,
        "med_range_m": _nanmed(sub["range_m"]),
        "med_dh_m": _nanmed(sub["dh_m"]),
        "med_payload_kg": _nanmed(sub["payload_per_lap_kg"]),
        "med_laps": _nanmed(sub["platform_laps"]),
        "med_end_soc_pct": _nanmed(sub["battery_end_pct"]),
        "nearest_sortie_m": round(nearest_m, 2),
        "top_pads": top_pads,
    }
    return True, hist, fallback_point


# ---------------------------------------------------------------------------
# Public API 1: Single-Point Query
# ---------------------------------------------------------------------------
def query_point_context(
    lat: float,
    lon: float,
    timestamp: Union[str, datetime, int, float, None] = None,
    radius_m: float = 500.0,
    grid_step_m: float = 10.0,
    contour_interval_m: float = 10.0,
    include_grids: bool = True,
    include_contours: bool = True,
) -> Dict[str, Any]:
    """Query comprehensive spatial-temporal context around (lat, lon, timestamp)."""
    lat = float(lat)
    lon = float(lon)
    radius_m = float(radius_m)
    grid_step_m = float(grid_step_m)
    contour_interval_m = float(contour_interval_m)
    if radius_m <= 0 or grid_step_m <= 0:
        raise ValueError("radius_m and grid_step_m must be positive")

    store = get_store()
    store.ensure_rasters()
    store.ensure_roads()
    store.ensure_sorties()

    timestamp_iso, date_str, hour_int, date_ord = _parse_timestamp(timestamp)
    m_per_deg_lat, m_per_deg_lon = _local_meters_per_deg(lat)

    n_half = max(1, int(round(radius_m / grid_step_m)))
    x_m = np.linspace(-n_half * grid_step_m, n_half * grid_step_m, 2 * n_half + 1, dtype=np.float32)
    y_m = np.linspace(-n_half * grid_step_m, n_half * grid_step_m, 2 * n_half + 1, dtype=np.float32)
    X, Y = np.meshgrid(x_m.astype(np.float64), y_m.astype(np.float64), indexing="xy")
    R_grid = np.hypot(X, Y)
    lon_grid = lon + X / m_per_deg_lon
    lat_grid = lat + Y / m_per_deg_lat
    cy = len(y_m) // 2
    cx = len(x_m) // 2

    # 1. DEM sampling (FABDEM Pingshan priority 1 -> Cop30 fallback)
    elev_grid = np.full(X.shape, np.nan, dtype=np.float32)
    dem_source = "none"
    if store.dem_pingshan is not None:
        e_fab = _sample_raster_grid(store.dem_pingshan, lon_grid, lat_grid, order=1)
        if np.isfinite(e_fab).any():
            elev_grid = e_fab
            dem_source = "FABDEM_pingshan"

    if np.isnan(elev_grid).any() and store.dem_cop30:
        cop_used = False
        for ds in store.dem_cop30:
            if not np.isnan(elev_grid).any():
                break
            e_cop = _sample_raster_grid(ds, lon_grid, lat_grid, order=1)
            fill_mask = np.isnan(elev_grid) & np.isfinite(e_cop)
            if np.any(fill_mask):
                elev_grid[fill_mask] = e_cop[fill_mask]
                cop_used = True
        if cop_used and dem_source == "none":
            dem_source = "Cop30"

    dem_ok = bool(np.isfinite(elev_grid[cy, cx]) or np.isfinite(elev_grid).any())

    if dem_ok:
        dz_dy, dz_dx = np.gradient(elev_grid.astype(np.float64), grid_step_m)
        slope_grid = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
        aspect_grid = ((np.degrees(np.arctan2(-dz_dx, -dz_dy)) + 360.0) % 360.0).astype(np.float32)
        elev_center = _safe_float(elev_grid[cy, cx])
        slope_center = _safe_float(slope_grid[cy, cx])
        aspect_center = _safe_float(aspect_grid[cy, cx])
        tpi_r = min(radius_m, 150.0)
        tpi_mask = (R_grid <= tpi_r) & np.isfinite(elev_grid)
        if elev_center is not None and np.any(tpi_mask):
            tpi_m = round(elev_center - float(np.mean(elev_grid[tpi_mask])), 3)
        else:
            tpi_m = None
    else:
        slope_grid = np.full(X.shape, np.nan, dtype=np.float32)
        aspect_grid = np.full(X.shape, np.nan, dtype=np.float32)
        elev_center = None
        slope_center = None
        aspect_center = None
        tpi_m = None

    # 2. Bamboo cover sampling (10m Pingshan -> 10m Chuannan fallback)
    bamboo_grid = np.full(X.shape, np.nan, dtype=np.float32)
    if store.bamboo_pingshan is not None:
        b_ps = _sample_raster_grid(store.bamboo_pingshan, lon_grid, lat_grid, order=0, nodata_override=255.0)
        if np.isfinite(b_ps).any():
            bamboo_grid = b_ps
    if np.isnan(bamboo_grid).any() and store.bamboo_chuannan is not None:
        b_cn = _sample_raster_grid(store.bamboo_chuannan, lon_grid, lat_grid, order=0, nodata_override=255.0)
        fill_mask = np.isnan(bamboo_grid) & np.isfinite(b_cn)
        if np.any(fill_mask):
            bamboo_grid[fill_mask] = b_cn[fill_mask]

    bamboo_ok = bool(np.isfinite(bamboo_grid).any())

    if bamboo_ok:
        if radius_m >= 500.0:
            b_ref, r_ref = bamboo_grid, R_grid
        else:
            n_500 = 50
            ax5 = np.linspace(-500.0, 500.0, 2 * n_500 + 1, dtype=np.float64)
            X5, Y5 = np.meshgrid(ax5, ax5, indexing="xy")
            r_ref = np.hypot(X5, Y5)
            lon5 = lon + X5 / m_per_deg_lon
            lat5 = lat + Y5 / m_per_deg_lat
            b_ref = np.full(X5.shape, np.nan, dtype=np.float32)
            if store.bamboo_pingshan is not None:
                b_ref = _sample_raster_grid(store.bamboo_pingshan, lon5, lat5, order=0, nodata_override=255.0)
            if np.isnan(b_ref).any() and store.bamboo_chuannan is not None:
                b5_cn = _sample_raster_grid(store.bamboo_chuannan, lon5, lat5, order=0, nodata_override=255.0)
                fm = np.isnan(b_ref) & np.isfinite(b5_cn)
                b_ref[fm] = b5_cn[fm]

        def _share(rad: float) -> Optional[float]:
            m = (r_ref <= rad) & np.isfinite(b_ref)
            if not np.any(m):
                return None
            return round(float(np.mean(b_ref[m] > 0.5)), 4)

        bamboo_share_100m = _share(100.0)
        bamboo_share_300m = _share(300.0)
        bamboo_share_500m = _share(500.0)
    else:
        bamboo_share_100m = None
        bamboo_share_300m = None
        bamboo_share_500m = None

    # 3. Road distance raster (EPSG:3857 uint16 meters)
    road_dist_grid = np.full(X.shape, np.nan, dtype=np.float32)
    road_raster_ok = False
    if store.road_dist_tif is not None and store.road_dist_wgs84_bounds is not None:
        q_wgs_bbox = (
            float(lon_grid.min()),
            float(lat_grid.min()),
            float(lon_grid.max()),
            float(lat_grid.max()),
        )
        if _bbox_intersects(q_wgs_bbox, store.road_dist_wgs84_bounds):
            x3857, y3857 = _wgs84_to_epsg3857(lon_grid, lat_grid)
            road_dist_grid = _sample_raster_grid(
                store.road_dist_tif,
                x3857,
                y3857,
                order=1,
                nodata_override=65535.0,
            )
            road_raster_ok = bool(np.isfinite(road_dist_grid).any())

    road_dist_center = _safe_float(road_dist_grid[cy, cx]) if road_raster_ok else None

    # 4. Vector road network (pingshan_roads.geojson)
    (
        road_vector_ok,
        roads_nearby_geojson,
        nearest_candidate_pad_a,
        nearest_road_lon,
        nearest_road_lat,
        nearest_road_dist_m,
    ) = _query_roads_vector(store, lat, lon, m_per_deg_lat, m_per_deg_lon, radius_m)

    # 5. Contours (RFC 7946 WGS-84 LineStrings)
    if include_contours and dem_ok:
        contours_geojson, contour_summary = _extract_contours_geojson(
            x_m,
            y_m,
            elev_grid,
            lat,
            lon,
            m_per_deg_lat,
            m_per_deg_lon,
            contour_interval_m,
        )
    else:
        contours_geojson = {"type": "FeatureCollection", "features": []}
        contour_summary = {
            "n_lines": 0,
            "elev_min_m": round(float(np.nanmin(elev_grid)), 2) if dem_ok else None,
            "elev_max_m": round(float(np.nanmax(elev_grid)), 2) if dem_ok else None,
            "interval_m": contour_interval_m,
        }

    # 6. Weather & Historical sorties from 02_竹山架次.parquet
    weather_ok, weather_state = _query_weather(store, lat, lon, date_ord, hour_int)
    history_ok, nearby_history, fallback_pt = _query_nearby_history(store, lat, lon, radius_m)

    # 7. Graceful fallback for points OUTSIDE raster coverage
    if elev_center is None and fallback_pt["elev_m"] is not None:
        elev_center = fallback_pt["elev_m"]
    if slope_center is None and fallback_pt["slope_deg"] is not None:
        slope_center = fallback_pt["slope_deg"]
    if road_dist_center is None:
        if nearest_road_dist_m is not None:
            road_dist_center = nearest_road_dist_m
        elif fallback_pt["road_dist_m"] is not None:
            road_dist_center = fallback_pt["road_dist_m"]
    if not bamboo_ok and fallback_pt["bamboo_share"] is not None:
        bamboo_share_500m = round(float(fallback_pt["bamboo_share"]), 4)

    point_state: Dict[str, Any] = {
        "elev_m": round(elev_center, 2) if elev_center is not None else None,
        "slope_deg": round(slope_center, 2) if slope_center is not None else None,
        "aspect_deg": round(aspect_center, 2) if aspect_center is not None else None,
        "tpi_m": tpi_m,
        "road_dist_m": round(road_dist_center, 2) if road_dist_center is not None else None,
        "bamboo_share_100m": bamboo_share_100m,
        "bamboo_share_300m": bamboo_share_300m,
        "bamboo_share_500m": bamboo_share_500m,
        "nearest_road_lon": nearest_road_lon,
        "nearest_road_lat": nearest_road_lat,
        "nearest_road_dist_m": nearest_road_dist_m,
    }

    s2_ok = False
    if store.s2_summer is not None:
        sb = store.s2_summer.bounds
        if sb.left <= lon <= sb.right and sb.bottom <= lat <= sb.top:
            s2_ok = True

    coverage: Dict[str, Any] = {
        "dem_ok": dem_ok,
        "dem_source": dem_source,
        "bamboo_ok": bamboo_ok,
        "road_raster_ok": road_raster_ok,
        "road_vector_ok": road_vector_ok,
        "weather_ok": weather_ok,
        "history_ok": history_ok,
        "s2_ok": s2_ok,
    }

    result: Dict[str, Any] = {
        "query": {
            "lat": lat,
            "lon": lon,
            "timestamp_iso": timestamp_iso,
            "date": date_str,
            "hour": hour_int,
            "radius_m": radius_m,
            "grid_step_m": grid_step_m,
            "contour_interval_m": contour_interval_m,
        },
        "point_state": point_state,
        "weather_state": weather_state,
        "nearby_history": nearby_history,
        "contours_geojson": contours_geojson,
        "contour_summary": contour_summary,
        "roads_nearby_geojson": roads_nearby_geojson,
        "nearest_candidate_pad_a": nearest_candidate_pad_a,
        "coverage": coverage,
    }

    if include_grids:
        result["grids"] = {
            "x_m": x_m,
            "y_m": y_m,
            "elev_m": elev_grid,
            "slope_deg": slope_grid,
            "aspect_deg": aspect_grid,
            "bamboo_mask": bamboo_grid,
            "road_dist_m": road_dist_grid,
        }

    return result


# ---------------------------------------------------------------------------
# Public API 2: Bundle Export
# ---------------------------------------------------------------------------
def save_context_bundle(
    ctx: Dict[str, Any],
    out_dir: Union[str, Path],
    make_zip: bool = False,
) -> Path:
    """Save a query_point_context() result to a clean 4-file directory bundle (or zip)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    grids_file = out_path / "patch_grids.npz"
    contours_file = out_path / "contours.geojson"
    roads_file = out_path / "roads_nearby.geojson"
    context_file = out_path / "context.json"

    # 1. patch_grids.npz
    grids = ctx.get("grids")
    if isinstance(grids, dict) and grids:
        np.savez_compressed(
            grids_file,
            x_m=np.asarray(grids["x_m"], dtype=np.float32),
            y_m=np.asarray(grids["y_m"], dtype=np.float32),
            elev_m=np.asarray(grids["elev_m"], dtype=np.float32),
            slope_deg=np.asarray(grids["slope_deg"], dtype=np.float32),
            aspect_deg=np.asarray(grids["aspect_deg"], dtype=np.float32),
            bamboo_mask=np.asarray(grids["bamboo_mask"], dtype=np.float32),
            road_dist_m=np.asarray(grids["road_dist_m"], dtype=np.float32),
        )
        grid_shape = list(np.asarray(grids["elev_m"]).shape)
    else:
        empty1 = np.empty(0, dtype=np.float32)
        empty2 = np.empty((0, 0), dtype=np.float32)
        np.savez_compressed(
            grids_file,
            x_m=empty1,
            y_m=empty1,
            elev_m=empty2,
            slope_deg=empty2,
            aspect_deg=empty2,
            bamboo_mask=empty2,
            road_dist_m=empty2,
        )
        grid_shape = [0, 0]

    # 2. contours.geojson
    contours_gj = ctx.get("contours_geojson") or {"type": "FeatureCollection", "features": []}
    with open(contours_file, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(contours_gj), f, ensure_ascii=False, allow_nan=False)

    # 3. roads_nearby.geojson (clipped roads + nearest candidate Pad A point feature)
    roads_gj = ctx.get("roads_nearby_geojson") or {"type": "FeatureCollection", "features": []}
    roads_features = list(roads_gj.get("features", []))
    pad_a = ctx.get("nearest_candidate_pad_a")
    if isinstance(pad_a, dict) and pad_a.get("lon") is not None and pad_a.get("lat") is not None:
        roads_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(pad_a["lon"]), float(pad_a["lat"])],
                },
                "properties": {
                    "role": "nearest_candidate_pad_a",
                    "dist_m": pad_a.get("dist_m"),
                    "elev_m": pad_a.get("elev_m"),
                },
            }
        )
    roads_out = {"type": "FeatureCollection", "features": roads_features}
    with open(roads_file, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(roads_out), f, ensure_ascii=False, allow_nan=False)

    # 4. context.json (all JSON-serializable metadata + artifact references)
    ctx_meta = {
        k: v
        for k, v in ctx.items()
        if k not in ("grids", "contours_geojson", "roads_nearby_geojson")
    }
    ctx_meta["artifacts"] = {
        "grids_npz": grids_file.name,
        "grid_shape": grid_shape,
        "contours_geojson": contours_file.name,
        "roads_nearby_geojson": roads_file.name,
    }
    with open(context_file, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(ctx_meta), f, ensure_ascii=False, indent=2, allow_nan=False)

    if make_zip:
        zip_path = out_path.parent / f"{out_path.name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in (context_file, grids_file, contours_file, roads_file):
                zf.write(fp, arcname=fp.name)
        return zip_path

    return out_path


# ---------------------------------------------------------------------------
# Public API 3: Batch File Query (.csv, .parquet, .geojson)
# ---------------------------------------------------------------------------
def _load_input_points(input_path: Path) -> List[Dict[str, Any]]:
    """Load point records from .csv, .parquet, or .geojson Point FeatureCollection."""
    suffix = input_path.suffix.lower()
    records: List[Dict[str, Any]] = []

    if suffix in (".geojson", ".json"):
        with open(input_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        feats = gj.get("features", [])
        for i, feat in enumerate(feats):
            props = dict(feat.get("properties") or {})
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates")
            lon: Optional[float] = None
            lat: Optional[float] = None
            if gtype == "Point" and coords and len(coords) >= 2:
                lon, lat = float(coords[0]), float(coords[1])
            elif gtype == "MultiPoint" and coords and len(coords[0]) >= 2:
                lon, lat = float(coords[0][0]), float(coords[0][1])
            else:
                lon = _safe_float(props.get("lon", props.get("longitude", props.get("lng"))))
                lat = _safe_float(props.get("lat", props.get("latitude")))
            if lat is None or lon is None:
                raise ValueError(f"Feature {i} in {input_path} missing valid lat/lon coordinates")

            ts = props.get("timestamp", props.get("time", props.get("datetime")))
            if ts is None and props.get("date") is not None:
                ts = str(props["date"])
                if props.get("hour") is not None and not pd.isna(props["hour"]):
                    ts = f"{ts} {int(round(float(props['hour']))):02d}:00:00"
            raw_id = props.get("id", props.get("point_id", feat.get("id", f"pt_{i:04d}")))
            records.append({"id": str(raw_id), "lat": lat, "lon": lon, "timestamp": ts})
        return records

    if suffix == ".csv":
        df = pd.read_csv(input_path)
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(input_path)
    else:
        raise ValueError(f"Unsupported input file extension: {suffix} (expected .csv, .parquet, .geojson)")

    cols_lower = {c.lower(): c for c in df.columns}
    lat_col = cols_lower.get("lat") or cols_lower.get("latitude")
    lon_col = cols_lower.get("lon") or cols_lower.get("longitude") or cols_lower.get("lng")
    if not lat_col or not lon_col:
        raise ValueError(f"Input table {input_path} must contain 'lat' and 'lon' columns")

    ts_col = cols_lower.get("timestamp") or cols_lower.get("time") or cols_lower.get("datetime")
    date_col = cols_lower.get("date")
    hour_col = cols_lower.get("hour")
    id_col = cols_lower.get("id") or cols_lower.get("point_id") or cols_lower.get("name")

    for _, row in df.iterrows():
        lat = float(row[lat_col])
        lon = float(row[lon_col])
        ts: Any = None
        if ts_col is not None and not pd.isna(row[ts_col]):
            ts = row[ts_col]
        elif date_col is not None and not pd.isna(row[date_col]):
            d_val = row[date_col]
            d_str = d_val.strftime("%Y-%m-%d") if isinstance(d_val, (datetime, pd.Timestamp)) else str(d_val)
            if hour_col is not None and not pd.isna(row[hour_col]):
                ts = f"{d_str} {int(round(float(row[hour_col]))):02d}:00:00"
            else:
                ts = d_str
        raw_id = row[id_col] if (id_col is not None and not pd.isna(row[id_col])) else f"pt_{len(records):04d}"
        records.append({"id": str(raw_id), "lat": lat, "lon": lon, "timestamp": ts})

    return records


def _sanitize_id(raw_id: str, fallback_idx: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id.strip()).strip("._")
    return cleaned if cleaned else f"pt_{fallback_idx:04d}"


def query_file_context(
    input_path: Union[str, Path],
    out_dir: Union[str, Path],
    radius_m: float = 500.0,
    contour_interval_m: float = 10.0,
    grid_step_m: float = 10.0,
) -> Dict[str, Any]:
    """Batch-query all points in a .csv, .parquet, or .geojson file and export bundles."""
    t0 = time.perf_counter()
    in_path = Path(input_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    points_dir = out_path / "points"
    points_dir.mkdir(parents=True, exist_ok=True)

    records = _load_input_points(in_path)
    seen_ids: Dict[str, int] = {}
    summary_rows: List[Dict[str, Any]] = []
    manifest_points: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        base_id = _sanitize_id(rec["id"], idx)
        cnt = seen_ids.get(base_id, 0)
        seen_ids[base_id] = cnt + 1
        pt_id = base_id if cnt == 0 else f"{base_id}_{cnt}"

        ctx = query_point_context(
            lat=rec["lat"],
            lon=rec["lon"],
            timestamp=rec["timestamp"],
            radius_m=radius_m,
            grid_step_m=grid_step_m,
            contour_interval_m=contour_interval_m,
            include_grids=True,
            include_contours=True,
        )
        bundle_dir = save_context_bundle(ctx, points_dir / pt_id, make_zip=False)

        q = ctx["query"]
        ps = ctx["point_state"]
        wx = ctx["weather_state"]
        nh = ctx["nearby_history"]
        cs = ctx["contour_summary"]
        cov = ctx["coverage"]
        pad_a = ctx.get("nearest_candidate_pad_a") or {}

        rel_bundle = str(bundle_dir.relative_to(out_path))
        summary_rows.append(
            {
                "id": pt_id,
                "lat": q["lat"],
                "lon": q["lon"],
                "timestamp_iso": q["timestamp_iso"],
                "date": q["date"],
                "hour": q["hour"],
                "elev_m": ps["elev_m"],
                "slope_deg": ps["slope_deg"],
                "aspect_deg": ps["aspect_deg"],
                "tpi_m": ps["tpi_m"],
                "road_dist_m": ps["road_dist_m"],
                "nearest_road_dist_m": ps["nearest_road_dist_m"],
                "bamboo_share_100m": ps["bamboo_share_100m"],
                "bamboo_share_300m": ps["bamboo_share_300m"],
                "bamboo_share_500m": ps["bamboo_share_500m"],
                "pad_a_lat": pad_a.get("lat"),
                "pad_a_lon": pad_a.get("lon"),
                "pad_a_dist_m": pad_a.get("dist_m"),
                "pad_a_elev_m": pad_a.get("elev_m"),
                "wx_match_mode": wx["match_mode"],
                "wx_day_diff": wx["day_diff"],
                "wx_spatial_dist_km": wx["spatial_dist_km"],
                "temp_c": wx["temp_c"],
                "rh_pct": wx["rh_pct"],
                "wind_ms": wx["wind_ms"],
                "precip_day_mm": wx["precip_day_mm"],
                "precip_prev1_3d_mm": wx["precip_prev1_3d_mm"],
                "rain_today": wx["rain_today"],
                "wet_prev3": wx["wet_prev3"],
                "weather_regime": wx["weather_regime"],
                "ground_muddy_risk": wx["ground_muddy_risk"],
                "n_sorties": nh["n_sorties"],
                "n_sites": nh["n_sites"],
                "med_range_m": nh["med_range_m"],
                "med_dh_m": nh["med_dh_m"],
                "med_payload_kg": nh["med_payload_kg"],
                "med_laps": nh["med_laps"],
                "med_end_soc_pct": nh["med_end_soc_pct"],
                "nearest_sortie_m": nh["nearest_sortie_m"],
                "contour_n_lines": cs["n_lines"],
                "contour_elev_min_m": cs["elev_min_m"],
                "contour_elev_max_m": cs["elev_max_m"],
                "dem_ok": cov["dem_ok"],
                "dem_source": cov["dem_source"],
                "bamboo_ok": cov["bamboo_ok"],
                "road_raster_ok": cov["road_raster_ok"],
                "road_vector_ok": cov["road_vector_ok"],
                "weather_ok": cov["weather_ok"],
                "history_ok": cov["history_ok"],
                "bundle_dir": rel_bundle,
            }
        )
        manifest_points.append(
            {
                "id": pt_id,
                "lat": q["lat"],
                "lon": q["lon"],
                "timestamp_iso": q["timestamp_iso"],
                "bundle_dir": rel_bundle,
                "files": {
                    "context_json": f"{rel_bundle}/context.json",
                    "patch_grids_npz": f"{rel_bundle}/patch_grids.npz",
                    "contours_geojson": f"{rel_bundle}/contours.geojson",
                    "roads_nearby_geojson": f"{rel_bundle}/roads_nearby.geojson",
                },
                "coverage": cov,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    parquet_file = out_path / "batch_summary.parquet"
    csv_file = out_path / "batch_summary.csv"
    manifest_file = out_path / "manifest.json"

    summary_df.to_parquet(parquet_file, index=False)
    summary_df.to_csv(csv_file, index=False)

    elapsed_s = round(time.perf_counter() - t0, 4)
    manifest = {
        "input_path": str(in_path),
        "out_dir": str(out_path),
        "n_points": len(records),
        "params": {
            "radius_m": float(radius_m),
            "grid_step_m": float(grid_step_m),
            "contour_interval_m": float(contour_interval_m),
        },
        "outputs": {
            "batch_summary_parquet": parquet_file.name,
            "batch_summary_csv": csv_file.name,
            "manifest_json": manifest_file.name,
        },
        "elapsed_s": elapsed_s,
        "points": manifest_points,
    }
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(manifest), f, ensure_ascii=False, indent=2, allow_nan=False)

    return manifest


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m zhushan_env.geo_context",
        description="Zhushan Spatial-Temporal Point+Time+Contours Context Query CLI",
    )
    p.add_argument("--lat", type=float, default=None, help="Query latitude (WGS-84)")
    p.add_argument("--lon", type=float, default=None, help="Query longitude (WGS-84)")
    p.add_argument(
        "--time",
        dest="timestamp",
        type=str,
        default=None,
        help="Timestamp/date string (e.g. '2026-05-10 09:00')",
    )
    p.add_argument("--input-file", type=str, default=None, help="Batch input file (.csv, .parquet, .geojson)")
    p.add_argument("--radius", type=float, default=500.0, help="Query radius in meters (default: 500)")
    p.add_argument("--grid-step", type=float, default=10.0, help="Grid step in meters (default: 10)")
    p.add_argument("--contour-interval", type=float, default=10.0, help="Contour interval in meters (default: 10)")
    p.add_argument("--out", type=str, required=True, help="Output directory for bundle or batch outputs")
    p.add_argument("--zip", dest="make_zip", action="store_true", help="Also package single-point bundle into a .zip archive")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.input_file:
        res = query_file_context(
            input_path=args.input_file,
            out_dir=args.out,
            radius_m=args.radius,
            contour_interval_m=args.contour_interval,
            grid_step_m=args.grid_step,
        )
        print(
            json.dumps(
                {
                    "mode": "batch",
                    "n_points": res["n_points"],
                    "out_dir": res["out_dir"],
                    "elapsed_s": res["elapsed_s"],
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.lat is None or args.lon is None:
        parser.error("Provide either --input-file or both --lat and --lon")

    t0 = time.perf_counter()
    ctx = query_point_context(
        lat=args.lat,
        lon=args.lon,
        timestamp=args.timestamp,
        radius_m=args.radius,
        grid_step_m=args.grid_step,
        contour_interval_m=args.contour_interval,
        include_grids=True,
        include_contours=True,
    )
    saved = save_context_bundle(ctx, args.out, make_zip=args.make_zip)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(
        json.dumps(
            {
                "mode": "point",
                "saved_path": str(saved),
                "elapsed_ms": elapsed_ms,
                "coverage": ctx["coverage"],
                "point_state": ctx["point_state"],
                "contour_summary": ctx["contour_summary"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
