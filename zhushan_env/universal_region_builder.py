#!/usr/bin/env python3
"""Universal Regional Real-Time Sling-Load Scene Builder, Flown-Area 3m Radar Terrain Fusion,
and Communication Line-of-Sight (LOS) / Pilot Highpoint & Relay Analyzer.

Purely additive module for Zhushan 500 Hz MuJoCo & /ai universal regional planning:
- NEVER touches env_gym.py or scenes_20/manifest_20sites.json.
- Supports ANY coordinate or A->B corridor inside our real DEM + 2025 z17 road coverage
  (full Nanping 10 counties, Jian'ou, Dikou Township, and Fujian Copernicus 30m DEM bounds).
- Multi-tier terrain fusion:
    1) Base: Copernicus 30m DEM (/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt)
    2) Higher-res local UAV DSM auto-fusion (e.g. Jian'ou Dongyou 2.1m Feima DSM where overlapping)
    3) Flown-area 3m Empirical Radar Surface Update (exact elev_v24_20261226 Bayesian shrinkage
       on 10 Hz DJI mmWave radar trajectories from /data/dji_agras_db_20261219/)
- Real 1m Meta WRI Canopy Height Model (cached COG range reads via local proxy)
- Real 2025 z17 (~1.19m) satellite-segmented roads (class 1 土路/机耕道, class 2 硬化路) + road width
- Real historical lifting endpoints + Wu Quanbei 267 delivery records (incl. 45 Dikou Gangxi sorties)
- Real Esri World Imagery z17 (~1.1m) true-color terrain texture (cached tile pyramid)
- Real-time corridor Radio LOS & Optimal Pilot Standing Highpoint / Relay Point recommendation
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.warp import transform as rio_transform
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates, zoom as nd_zoom

from zhushan_env.site_library import (
    SCENES_20_DIR,
    MANIFEST_PATH,
    _write_v5_terrain_xml,
    get_site_spec as _get_20_site_spec,
    load_site_manifest as _load_20_manifest,
)
from src.terrain.scene_io import (
    bilinear_sample_grid,
    compute_slope_stats,
    write_hfield_files,
)

SIM_ROOT = Path(os.environ.get("ZHUSHAN_SIM_ROOT", "/data/bamboo_mujoco_sim")).resolve()
UNIVERSAL_SCENES_DIR = SIM_ROOT / "outputs" / "universal_region_scenes"
UNIVERSAL_MANIFEST_PATH = UNIVERSAL_SCENES_DIR / "manifest_universal.json"
ROAD_HIST_DIR = SIM_ROOT / "outputs" / "ai_pad_road_hist"
ESRI_TILE_CACHE_DIR = SIM_ROOT / "inputs" / "meta_chm_1m" / "meta_chm_pack" / "esri_z17"
META_CHM_CACHE_DIR = SIM_ROOT / "inputs" / "meta_chm_1m" / "nanping_cache"

NP_DEM_VRT = Path("/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt")
NP_ROAD_TYPE_TIF = Path("/data/nanping_roads_v3_20261225/nanping_2025_roads_type_z17_v3.tif")
NP_ROAD_WIDTH_TIF = Path("/data/nanping_roads_v3_20261225/nanping_2025_roads_width_dm_z17_v3.tif")
JIANOU_TOWNSHIPS_GJ = Path("/data/jianou_ae25_v2_20261205/cube/jianou_townships.geojson")

LOCAL_HD_DSMS: List[Tuple[str, Path, float]] = [
    ("Feima_UAV_DSM_2.1m", Path("/data/dehua_pipeline/dsm/jianou_dsm_max_2p1m.tif"), 2.1),
]

RADAR_INDEX_PARQUET = Path("/data/dji_agras_db_20261219/downward_radar_agl/lift_radar_agl_index.parquet")
TRAJ_LIFT_DIR = Path("/data/dji_agras_db_20261219/tables/trajectories_lift")
HIST_LIFT_ENDPOINTS = Path("/data/bamboo_roads_all_lifting_20261125/endpoints.parquet")
HIST_ALL_ENDPOINTS = Path("/data/road_z17_20261125/full_283501/endpoints.parquet")
WUQUANBEI_CSV = UNIVERSAL_SCENES_DIR / "wuquanbei_267_delivery.csv"

PROXY_URL = os.environ.get("ZHUSHAN_HTTP_PROXY", "http://127.0.0.1:18888")

# Exact elev_v24_20261226 global shrinkage constants
ELEV_V24_VERSION = "elev_v24_20261226"
ELEV_V24_ALPHA = 0.008489835108680384
ELEV_V24_BETA = 2.8380651330812228
ELEV_V24_SIGMA_CELLS = 1.0
ELEV_V24_KAPPA_FLIGHTS = 2.0

_MANIFEST_LOCK = threading.RLock()
_BUILD_LOCKS_GUARD = threading.RLock()
_BUILD_LOCKS: Dict[str, threading.Lock] = {}
_CACHE_LOCK = threading.RLock()
_RADAR_INDEX_CACHE: Optional[pd.DataFrame] = None
_LIFT_EP_CACHE: Optional[pd.DataFrame] = None
_ALL_EP_CACHE: Optional[pd.DataFrame] = None
_DIKOU_OVERVIEW_CACHE: Optional[Dict[str, Any]] = None


def _get_build_lock(key: str) -> threading.Lock:
    with _BUILD_LOCKS_GUARD:
        lk = _BUILD_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _BUILD_LOCKS[key] = lk
        return lk


def _load_radar_index() -> pd.DataFrame:
    global _RADAR_INDEX_CACHE
    with _CACHE_LOCK:
        if _RADAR_INDEX_CACHE is not None:
            return _RADAR_INDEX_CACHE
        if RADAR_INDEX_PARQUET.is_file():
            cols = ["rid", "owner", "drone_type", "start_ts_ms", "takeoff_lon", "takeoff_lat", "n_frames", "radar_clean_valid_frac"]
            df = pd.read_parquet(RADAR_INDEX_PARQUET, columns=cols)
            _RADAR_INDEX_CACHE = df
            return df
        _RADAR_INDEX_CACHE = pd.DataFrame(columns=["rid", "takeoff_lon", "takeoff_lat"])
        return _RADAR_INDEX_CACHE


def _load_endpoints() -> Tuple[pd.DataFrame, pd.DataFrame]:
    global _LIFT_EP_CACHE, _ALL_EP_CACHE
    with _CACHE_LOCK:
        if _LIFT_EP_CACHE is None:
            if HIST_LIFT_ENDPOINTS.is_file():
                df = pd.read_parquet(HIST_LIFT_ENDPOINTS, columns=["record_id", "end", "lon", "lat"])
                _LIFT_EP_CACHE = df[df["lon"].between(115.5, 120.5) & df["lat"].between(25.5, 29.5)].reset_index(drop=True)
            else:
                _LIFT_EP_CACHE = pd.DataFrame(columns=["record_id", "end", "lon", "lat"])
        if _ALL_EP_CACHE is None:
            if HIST_ALL_ENDPOINTS.is_file():
                df2 = pd.read_parquet(HIST_ALL_ENDPOINTS, columns=["record_id", "end", "lon", "lat"])
                _ALL_EP_CACHE = df2[df2["lon"].between(115.5, 120.5) & df2["lat"].between(25.5, 29.5)].reset_index(drop=True)
            else:
                _ALL_EP_CACHE = pd.DataFrame(columns=["record_id", "end", "lon", "lat"])
        return _LIFT_EP_CACHE, _ALL_EP_CACHE


def load_universal_manifest() -> List[Dict[str, Any]]:
    if not UNIVERSAL_MANIFEST_PATH.is_file():
        return []
    try:
        raw = json.loads(UNIVERSAL_MANIFEST_PATH.read_text(encoding="utf-8"))
        sites = raw.get("sites", []) if isinstance(raw, dict) else raw
        valid = []
        for s in sites:
            sid = str(s.get("site_id", ""))
            if sid and (UNIVERSAL_SCENES_DIR / sid / "scene_meta.json").is_file():
                valid.append(s)
        return valid
    except Exception:
        return []


def _upsert_universal_manifest(entry: Dict[str, Any]) -> None:
    UNIVERSAL_SCENES_DIR.mkdir(parents=True, exist_ok=True)
    with _MANIFEST_LOCK:
        existing = load_universal_manifest()
        sid = str(entry["site_id"])
        out = [e for e in existing if str(e.get("site_id")) != sid]
        # Keep DIKOU_XIELONGGANG pinned first if present
        if sid == "DIKOU_XIELONGGANG":
            out.insert(0, entry)
        else:
            pinned = [e for e in out if str(e.get("site_id")) == "DIKOU_XIELONGGANG"]
            rest = [e for e in out if str(e.get("site_id")) != "DIKOU_XIELONGGANG"]
            out = pinned + [entry] + rest
        # Keep at most 40 dynamic REG_ sites (never drop named presets)
        named = [e for e in out if not str(e.get("site_id", "")).startswith("REG_")]
        dyn = [e for e in out if str(e.get("site_id", "")).startswith("REG_")][:40]
        final = named + dyn
        tmp = UNIVERSAL_MANIFEST_PATH.with_suffix(".tmp.json")
        tmp.write_text(json.dumps({"version": "universal_v1", "sites": final}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, UNIVERSAL_MANIFEST_PATH)


def resolve_any_site_dir(site_id: str) -> Optional[Path]:
    if not isinstance(site_id, str) or not site_id or "/" in site_id or "\\" in site_id or ".." in site_id:
        return None
    p20 = (SCENES_20_DIR / site_id).resolve()
    if p20.parent == SCENES_20_DIR.resolve() and (p20 / "scene_meta.json").is_file():
        return p20
    pu = (UNIVERSAL_SCENES_DIR / site_id).resolve()
    if pu.parent == UNIVERSAL_SCENES_DIR.resolve() and (pu / "scene_meta.json").is_file():
        return pu
    return None


def get_any_site_spec(site_id: str) -> Dict[str, Any]:
    p20 = (SCENES_20_DIR / site_id).resolve()
    if p20.parent == SCENES_20_DIR.resolve() and (p20 / "scene_meta.json").is_file():
        return _get_20_site_spec(site_id, manifest_path=MANIFEST_PATH)
    for sc in load_universal_manifest():
        if str(sc.get("site_id")) == site_id:
            return sc
    pu = (UNIVERSAL_SCENES_DIR / site_id).resolve()
    if pu.parent == UNIVERSAL_SCENES_DIR.resolve() and (pu / "scene_meta.json").is_file():
        meta = json.loads((pu / "scene_meta.json").read_text(encoding="utf-8"))
        return {
            "site_id": site_id,
            "scene_dir": str(pu),
            "terrain_xml": str(pu / "terrain.xml"),
            "scene_meta_path": str(pu / "scene_meta.json"),
            "d_m": float(meta.get("distance_m", 220.0)),
            "dh_m": float(meta.get("dz_m", 0.0)),
            "base_lon": float(meta["lon_lat_A"][0]),
            "base_lat": float(meta["lon_lat_A"][1]),
            "far_lon": float(meta["lon_lat_B"][0]),
            "far_lat": float(meta["lon_lat_B"][1]),
            "azimuth_deg": float(meta.get("azimuth_deg", 0.0)),
            "is_regional": True,
        }
    raise KeyError(f"Unknown site_id: {site_id}")


def _make_local_transforms(lon_a: float, lat_a: float, azimuth_deg: float):
    proj_crs = CRS.from_proj4(
        f"+proj=tmerc +lat_0={lat_a:.9f} +lon_0={lon_a:.9f} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )
    wgs_to_enu = Transformer.from_crs("EPSG:4326", proj_crs, always_xy=True)
    enu_to_wgs = Transformer.from_crs(proj_crs, "EPSG:4326", always_xy=True)
    az = math.radians(azimuth_deg)
    # +X along azimuth (CW from North): ux = (sin(az), cos(az)), +Y 90deg CCW: uy = (-cos(az), sin(az))
    ux = (math.sin(az), math.cos(az))
    uy = (-math.cos(az), math.sin(az))
    return wgs_to_enu, enu_to_wgs, ux, uy


def _local_to_lonlat(enu_to_wgs: Transformer, ux: Tuple[float, float], uy: Tuple[float, float], x: np.ndarray, y: np.ndarray):
    e = x * ux[0] + y * uy[0]
    n = x * ux[1] + y * uy[1]
    return enu_to_wgs.transform(e, n)


def _lonlat_to_local(wgs_to_enu: Transformer, ux: Tuple[float, float], uy: Tuple[float, float], lon: np.ndarray, lat: np.ndarray):
    e, n = wgs_to_enu.transform(lon, lat)
    x = e * ux[0] + n * ux[1]
    y = e * uy[0] + n * uy[1]
    return x, y


def _bilinear_sample_raster(ds: rasterio.DatasetReader, lons: np.ndarray, lats: np.ndarray, order: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    shape = lons.shape
    if str(ds.crs) == "EPSG:4326":
        xs, ys = lons.ravel(), lats.ravel()
    else:
        tf = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        xs, ys = tf.transform(lons.ravel(), lats.ravel())
    inv = ~ds.transform
    cols, rows = inv * (xs, ys)
    cols = np.asarray(cols, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.float64)
    in_b = (cols >= 0.0) & (cols <= ds.width - 1.0) & (rows >= 0.0) & (rows <= ds.height - 1.0)
    if not np.any(in_b):
        return np.full(shape, np.nan, dtype=np.float64), np.zeros(shape, dtype=bool)
    c0 = max(0, int(np.floor(cols[in_b].min())) - 3)
    c1 = min(ds.width, int(np.ceil(cols[in_b].max())) + 4)
    r0 = max(0, int(np.floor(rows[in_b].min())) - 3)
    r1 = min(ds.height, int(np.ceil(rows[in_b].max())) + 4)
    win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
    arr = ds.read(1, window=win).astype(np.float64)
    nd = ds.nodata
    valid_px = np.isfinite(arr)
    if nd is not None and np.isfinite(nd):
        valid_px &= np.abs(arr - float(nd)) > 1e-4
    if not np.any(valid_px):
        return np.full(shape, np.nan, dtype=np.float64), np.zeros(shape, dtype=bool)
    fill_val = float(np.median(arr[valid_px]))
    arr_filled = np.where(valid_px, arr, fill_val)
    rc = np.clip(rows - r0, 0.0, arr.shape[0] - 1.0)
    cc = np.clip(cols - c0, 0.0, arr.shape[1] - 1.0)
    vals = map_coordinates(arr_filled, [rc, cc], order=order, mode="nearest")
    # Validity mask via nearest neighbor
    nn_valid = valid_px[np.clip(np.round(rc).astype(int), 0, arr.shape[0] - 1), np.clip(np.round(cc).astype(int), 0, arr.shape[1] - 1)]
    ok = in_b & nn_valid
    vals = np.where(ok, vals, np.nan)
    return vals.reshape(shape), ok.reshape(shape)


def _latlon_to_quadkey(lat: float, lon: float, zoom: int = 9) -> str:
    lat_c = max(-85.05112878, min(85.05112878, lat))
    sin_lat = math.sin(math.radians(lat_c))
    n = 2 ** zoom
    tx = int(min(n - 1, max(0, math.floor((lon + 180.0) / 360.0 * n))))
    ty = int(min(n - 1, max(0, math.floor((0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * n))))
    qk = []
    for i in range(zoom, 0, -1):
        d = 0
        mask = 1 << (i - 1)
        if tx & mask:
            d += 1
        if ty & mask:
            d += 2
        qk.append(str(d))
    return "".join(qk)


def _fetch_meta_chm_1m(lons_1m: np.ndarray, lats_1m: np.ndarray, fetch_remote: bool = True) -> Tuple[np.ndarray, str]:
    """Fetch real Meta WRI 1m Canopy Height Model window via COG range read (cached locally)."""
    META_CHM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lon_min, lon_max = float(lons_1m.min()), float(lons_1m.max())
    lat_min, lat_max = float(lats_1m.min()), float(lats_1m.max())
    qks = sorted({
        _latlon_to_quadkey(la, lo, 9)
        for la in (lat_min, lat_max)
        for lo in (lon_min, lon_max)
    })

    out = np.full(lons_1m.shape, np.nan, dtype=np.float32)
    any_ok = False
    if fetch_remote:
        env_opts = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_TIMEOUT": "25",
            "GDAL_HTTP_CONNECTTIMEOUT": "12",
            "GDAL_HTTP_MAX_RETRY": "2",
            "GDAL_HTTP_RETRY_DELAY": "1",
            "AWS_NO_SIGN_REQUEST": "YES",
        }
        if PROXY_URL:
            env_opts["GDAL_HTTP_PROXY"] = PROXY_URL
        for qk in qks:
            cache_key = hashlib.sha1(f"{qk}|{lon_min:.4f}|{lat_min:.4f}|{lon_max:.4f}|{lat_max:.4f}".encode()).hexdigest()[:12]
            cache_tif = META_CHM_CACHE_DIR / f"chm_{qk}_{cache_key}.tif"
            try:
                if cache_tif.is_file():
                    with rasterio.open(cache_tif) as ds:
                        vals, ok = _bilinear_sample_raster(ds, lons_1m, lats_1m, order=1)
                        m = ok & np.isfinite(vals)
                        if np.any(m):
                            out[m] = np.clip(vals[m], 0.0, 45.0).astype(np.float32)
                            any_ok = True
                    continue

                url = f"/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{qk}.tif"
                with rasterio.Env(**env_opts):
                    with rasterio.open(url) as ds:
                        tf = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
                        xs, ys = tf.transform([lon_min - 0.002, lon_max + 0.002], [lat_min - 0.002, lat_max + 0.002])
                        inv = ~ds.transform
                        c0f, r0f = inv * (min(xs), max(ys))
                        c1f, r1f = inv * (max(xs), min(ys))
                        c0 = max(0, int(math.floor(min(c0f, c1f))) - 4)
                        c1 = min(ds.width, int(math.ceil(max(c0f, c1f))) + 4)
                        r0 = max(0, int(math.floor(min(r0f, r1f))) - 4)
                        r1 = min(ds.height, int(math.ceil(max(r0f, r1f))) + 4)
                        if r1 > r0 and c1 > c0:
                            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                            arr = ds.read(1, window=win)
                            prof = ds.profile.copy()
                            prof.update(
                                driver="GTiff",
                                height=arr.shape[0],
                                width=arr.shape[1],
                                transform=ds.window_transform(win),
                                compress="deflate",
                            )
                            tmp_tif = cache_tif.with_suffix(".tmp.tif")
                            with rasterio.open(tmp_tif, "w", **prof) as dst:
                                dst.write(arr, 1)
                            os.replace(tmp_tif, cache_tif)
                            with rasterio.open(cache_tif) as cds:
                                vals, ok = _bilinear_sample_raster(cds, lons_1m, lats_1m, order=1)
                                m = ok & np.isfinite(vals)
                                if np.any(m):
                                    out[m] = np.clip(vals[m], 0.0, 45.0).astype(np.float32)
                                    any_ok = True
            except Exception as exc:
                print(f"[UNIVERSAL_CHM] warn qk={qk}: {exc}", flush=True)

    if any_ok:
        med = float(np.nanmedian(out)) if np.isfinite(out).any() else 10.0
        out = np.where(np.isfinite(out), out, med).astype(np.float32)
        return out, "Meta_WRI_HighResCanopyHeight_1m_v6"
    # Honest labeled fallback
    return np.full(lons_1m.shape, 11.2, dtype=np.float32), "fallback_nanping_prior_11p2m"


def _fetch_esri_tile(zoom: int, tx: int, ty: int, fetch_remote: bool = True) -> Optional[Path]:
    ESRI_TILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tp = ESRI_TILE_CACHE_DIR / f"{zoom}_{ty}_{tx}.jpg"
    if tp.is_file() and tp.stat().st_size > 800:
        return tp
    if not fetch_remote:
        return None
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
    handlers = []
    if PROXY_URL:
        handlers.append(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ZhushanSim/2.6"})
    for _ in range(2):
        try:
            with opener.open(req, timeout=10) as resp:
                data = resp.read()
                if len(data) > 800:
                    tmp = tp.with_suffix(".tmp.jpg")
                    tmp.write_bytes(data)
                    os.replace(tmp, tp)
                    return tp
        except Exception:
            time.sleep(0.3)
    return None


def _build_esri_texture(
    enu_to_wgs: Transformer,
    ux: Tuple[float, float],
    uy: Tuple[float, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_mj: np.ndarray,
    dx: float,
    dy: float,
    fetch_remote: bool = True,
    max_edge_px: int = 1280,
) -> Tuple[Image.Image, str]:
    span_x = x_max - x_min
    span_y = y_max - y_min
    scale = min(1.0, max_edge_px / max(span_x, span_y))
    tw = max(256, int(round(span_x * scale)))
    th = max(256, int(round(span_y * scale)))
    xs_t = np.linspace(x_min, x_max, tw)
    # texture row0 = +Y (north/top), row[-1] = -Y (south/bottom)
    ys_t = np.linspace(y_max, y_min, th)
    XX, YY = np.meshgrid(xs_t, ys_t)
    lons_t, lats_t = _local_to_lonlat(enu_to_wgs, ux, uy, XX, YY)

    zoom = 17 if max(span_x, span_y) <= 1600.0 else 16
    n = 2 ** zoom
    lat_r = np.radians(lats_t)
    fx = (lons_t + 180.0) / 360.0 * n
    fy = (1.0 - np.arcsinh(np.tan(lat_r)) / np.pi) / 2.0 * n
    tx0, tx1 = int(np.floor(fx.min())), int(np.floor(fx.max()))
    ty0, ty1 = int(np.floor(fy.min())), int(np.floor(fy.max()))

    coords = [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
    mosaic_w = (tx1 - tx0 + 1) * 256
    mosaic_h = (ty1 - ty0 + 1) * 256
    mosaic = np.zeros((mosaic_h, mosaic_w, 3), dtype=np.uint8)
    found = 0

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {(tx, ty): ex.submit(_fetch_esri_tile, zoom, tx, ty, fetch_remote) for tx, ty in coords}
        for (tx, ty), fut in futs.items():
            tp = fut.result()
            if tp is not None and tp.is_file():
                try:
                    im = np.array(Image.open(tp).convert("RGB"))
                    ox = (tx - tx0) * 256
                    oy = (ty - ty0) * 256
                    mosaic[oy:oy + 256, ox:ox + 256] = im
                    found += 1
                except Exception:
                    pass

    if found > 0:
        px = np.clip((fx - tx0) * 256.0, 0.0, mosaic_w - 1.001)
        py = np.clip((fy - ty0) * 256.0, 0.0, mosaic_h - 1.001)
        rgb = np.zeros((th, tw, 3), dtype=np.float32)
        for c in range(3):
            rgb[:, :, c] = map_coordinates(mosaic[:, :, c].astype(np.float32), [py, px], order=1, mode="nearest")
        tex_src = f"esri_world_imagery_z{zoom}"
    else:
        # Terrain hillshade fallback
        z_up = nd_zoom(z_mj[::-1, :].astype(np.float32), (th / z_mj.shape[0], tw / z_mj.shape[1]), order=1)
        zn = (z_up - z_up.min()) / max(1.0, float(z_up.max() - z_up.min()))
        rgb = np.stack([55 + 65 * zn, 92 + 75 * zn, 52 + 45 * zn], axis=-1).astype(np.float32)
        tex_src = "dem_hillshade_fallback"

    # Subtle 15% hillshade modulation
    dz_dy, dz_dx = np.gradient(z_mj.astype(np.float32), dy, dx)
    gx = nd_zoom(dz_dx[::-1, :], (th / z_mj.shape[0], tw / z_mj.shape[1]), order=1)
    gy = nd_zoom(dz_dy[::-1, :], (th / z_mj.shape[0], tw / z_mj.shape[1]), order=1)
    norm = np.sqrt(gx * gx + gy * gy + 1.0) + 1e-6
    shade = np.clip((-gx * 0.45 + gy * 0.55 + 0.70) / norm, 0.25, 1.0)
    mod = 0.86 + 0.24 * (shade - 0.5)
    rgb = np.clip(rgb * mod[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(rgb), tex_src


def _extract_road_polylines(mask_bin: np.ndarray, xs_r: np.ndarray, ys_r: np.ndarray, width_grid: np.ndarray, cls_id: int, cls_name: str, max_segs: int = 120) -> List[Dict[str, Any]]:
    """Extract clean simplified road polylines from a high-res local road raster mask."""
    if not np.any(mask_bin):
        return []
    lbl, n_comp = label(mask_bin)
    if n_comp == 0:
        return []
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    order = np.argsort(-counts)
    out: List[Dict[str, Any]] = []
    for cid in order[:max_segs]:
        if counts[cid] < 6:
            break
        ry, rx = np.where(lbl == cid)
        wx = xs_r[rx]
        wy = ys_r[ry]
        wm = float(np.nanmedian(width_grid[ry, rx])) if width_grid is not None else 0.0
        # Order points along principal axis and bin into smooth centerline samples
        mx, my = float(wx.mean()), float(wy.mean())
        dx_p = wx - mx
        dy_p = wy - my
        cov = np.array([[np.mean(dx_p * dx_p), np.mean(dx_p * dy_p)], [np.mean(dx_p * dy_p), np.mean(dy_p * dy_p)]])
        vals, vecs = np.linalg.eigh(cov)
        axis = vecs[:, 1]
        proj = dx_p * axis[0] + dy_p * axis[1]
        pmin, pmax = float(proj.min()), float(proj.max())
        span = pmax - pmin
        if span < 8.0:
            continue
        n_bins = max(2, min(28, int(round(span / 18.0)) + 1))
        edges = np.linspace(pmin, pmax + 1e-6, n_bins + 1)
        pts = []
        for b in range(n_bins):
            bm = (proj >= edges[b]) & (proj < edges[b + 1])
            if np.any(bm):
                pts.append([round(float(wx[bm].mean()), 1), round(float(wy[bm].mean()), 1)])
        if len(pts) >= 2:
            out.append({
                "class": int(cls_id),
                "class_name": cls_name,
                "width_m": round(wm, 1) if math.isfinite(wm) and wm > 0 else None,
                "points": pts,
            })
    return out


def _cluster_points(pts: List[Tuple[float, float, int]], radius_m: float = 28.0) -> List[Tuple[float, float, int]]:
    if not pts:
        return []
    clusters: List[List[float]] = []  # [sum_wx, sum_wy, total_w]
    for x, y, w in pts:
        placed = False
        for c in clusters:
            cx, cy = c[0] / c[2], c[1] / c[2]
            if math.hypot(x - cx, y - cy) <= radius_m:
                c[0] += x * w
                c[1] += y * w
                c[2] += w
                placed = True
                break
        if not placed:
            clusters.append([x * w, y * w, float(w)])
    clusters.sort(key=lambda c: -c[2])
    return [(c[0] / c[2], c[1] / c[2], int(round(c[2]))) for c in clusters[:24]]


def _build_road_and_history_assets(
    site_id: str,
    enu_to_wgs: Transformer,
    wgs_to_enu: Transformer,
    ux: Tuple[float, float],
    uy: Tuple[float, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    z_mj: np.ndarray,
    pad_a_xy: Tuple[float, float],
    pad_b_xy: Tuple[float, float],
    extra_hist_yards: Optional[List[Tuple[float, float, int]]] = None,
    extra_hist_loading: Optional[List[Tuple[float, float, int]]] = None,
) -> Dict[str, Any]:
    """Sample 2025 z17 road raster + road width + historical lifting endpoints into ai_pad_road_hist."""
    ROAD_HIST_DIR.mkdir(parents=True, exist_ok=True)
    # Sample road raster at fine 2.5m resolution for crisp EDT & polylines
    step_r = 2.5
    nx_r = max(nx, int(round((x_max - x_min) / step_r)) + 1)
    ny_r = max(ny, int(round((y_max - y_min) / step_r)) + 1)
    xs_r = np.linspace(x_min, x_max, nx_r)
    ys_r = np.linspace(y_min, y_max, ny_r)
    XXr, YYr = np.meshgrid(xs_r, ys_r)
    lons_r, lats_r = _local_to_lonlat(enu_to_wgs, ux, uy, XXr, YYr)

    road_cls = np.zeros((ny_r, nx_r), dtype=np.uint8)
    road_w_m = np.zeros((ny_r, nx_r), dtype=np.float32)
    road_source = "none"

    if NP_ROAD_TYPE_TIF.is_file():
        with rasterio.open(NP_ROAD_TYPE_TIF) as rds:
            vals, ok = _bilinear_sample_raster(rds, lons_r, lats_r, order=0)
            if np.any(ok):
                cls_i = np.where(ok & np.isfinite(vals), np.round(vals).astype(np.int32), 0)
                road_cls = np.where((cls_i == 1) | (cls_i == 2), cls_i, 0).astype(np.uint8)
                road_source = "nanping_2025_roads_type_z17_v3.tif (~1.19m 卫星分割硬化路/土路+路宽)"
        if NP_ROAD_WIDTH_TIF.is_file() and np.any(road_cls > 0):
            with rasterio.open(NP_ROAD_WIDTH_TIF) as wds:
                wvals, wok = _bilinear_sample_raster(wds, lons_r, lats_r, order=0)
                road_w_m = np.where(wok & np.isfinite(wvals) & (wvals > 0) & (wvals < 250), wvals / 10.0, 0.0).astype(np.float32)

    any_mask = road_cls > 0
    hard_mask = road_cls == 2
    unp_mask = road_cls == 1

    # Compute exact EDT on fine grid, then sample onto z_grid (ny, nx)
    xs_g = np.linspace(x_min, x_max, nx)
    ys_g = np.linspace(y_min, y_max, ny)
    step_x_r = (x_max - x_min) / (nx_r - 1)
    step_y_r = (y_max - y_min) / (ny_r - 1)

    if np.any(any_mask):
        d_any_r, inds = distance_transform_edt(~any_mask, sampling=(step_y_r, step_x_r), return_indices=True)
        near_ry_r = ys_r[inds[0]]
        near_rx_r = xs_r[inds[1]]
    else:
        d_any_r = np.full((ny_r, nx_r), 999.0, dtype=np.float32)
        near_rx_r = XXr.astype(np.float32)
        near_ry_r = YYr.astype(np.float32)

    if np.any(hard_mask):
        d_hard_r = distance_transform_edt(~hard_mask, sampling=(step_y_r, step_x_r))
    else:
        d_hard_r = np.full((ny_r, nx_r), 999.0, dtype=np.float32)

    # Resample to (ny, nx)
    iy_g = np.clip(np.round((ys_g - y_min) / step_y_r).astype(int), 0, ny_r - 1)
    ix_g = np.clip(np.round((xs_g - x_min) / step_x_r).astype(int), 0, nx_r - 1)
    d_any_grid = np.clip(d_any_r[np.ix_(iy_g, ix_g)], 0.0, 999.0).astype(np.float32)
    d_hard_grid = np.clip(d_hard_r[np.ix_(iy_g, ix_g)], 0.0, 999.0).astype(np.float32)
    near_rx_grid = near_rx_r[np.ix_(iy_g, ix_g)].astype(np.float32)
    near_ry_grid = near_ry_r[np.ix_(iy_g, ix_g)].astype(np.float32)

    np.savez_compressed(
        ROAD_HIST_DIR / f"{site_id}.npz",
        d_any_grid=d_any_grid,
        d_hard_grid=d_hard_grid,
        near_rx_grid=near_rx_grid,
        near_ry_grid=near_ry_grid,
    )

    roads_local = (
        _extract_road_polylines(hard_mask, xs_r, ys_r, road_w_m, 2, "硬化路", max_segs=70)
        + _extract_road_polylines(unp_mask, xs_r, ys_r, road_w_m, 1, "土路/机耕道", max_segs=110)
    )

    # Historical endpoints in scene bbox
    lon_min, lon_max = float(lons_r.min()), float(lons_r.max())
    lat_min, lat_max = float(lats_r.min()), float(lats_r.max())
    lift_ep, all_ep = _load_endpoints()

    raw_base_pts: List[Tuple[float, float, int]] = list(extra_hist_yards or [])
    raw_far_pts: List[Tuple[float, float, int]] = list(extra_hist_loading or [])
    n_ep_lift_box = 0
    n_ep_all_box = 0

    for df_ep, is_lift in ((lift_ep, True), (all_ep, False)):
        if len(df_ep) == 0:
            continue
        sub = df_ep[df_ep["lon"].between(lon_min, lon_max) & df_ep["lat"].between(lat_min, lat_max)]
        if len(sub) == 0:
            continue
        if is_lift:
            n_ep_lift_box = len(sub)
        else:
            n_ep_all_box = len(sub)
        lx, ly = _lonlat_to_local(wgs_to_enu, ux, uy, sub["lon"].to_numpy(), sub["lat"].to_numpy())
        ends = sub["end"].astype(str).to_numpy()
        in_box = (lx >= x_min) & (lx <= x_max) & (ly >= y_min) & (ly <= y_max)
        for px, py, en in zip(lx[in_box], ly[in_box], ends[in_box]):
            if en.lower() in ("base", "start", "takeoff", "a", "0"):
                raw_base_pts.append((float(px), float(py), 2 if is_lift else 1))
            else:
                raw_far_pts.append((float(px), float(py), 2 if is_lift else 1))

    # Build enriched yard entries
    dz_dy, dz_dx = np.gradient(z_mj.astype(np.float64), dy, dx)
    slope_grid = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    def _enrich(clusters: List[Tuple[float, float, int]]) -> List[Dict[str, Any]]:
        res = []
        for cx, cy, cnt in clusters:
            zl = float(bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, cx, cy))
            sl = float(bilinear_sample_grid(slope_grid, x_min, y_min, dx, dy, cx, cy))
            da = float(bilinear_sample_grid(d_any_grid, x_min, y_min, dx, dy, cx, cy))
            dh = float(bilinear_sample_grid(d_hard_grid, x_min, y_min, dx, dy, cx, cy))
            res.append({
                "x": round(cx, 2),
                "y": round(cy, 2),
                "z_local": round(zl, 2),
                "n": int(cnt),
                "slope_deg": round(sl, 1),
                "flatness_m": round(max(0.5, sl * 0.12), 1),
                "d_any_road_m": round(da, 1),
                "d_hard_road_m": round(dh, 1),
            })
        return res

    hist_yards = _enrich(_cluster_points(raw_base_pts, radius_m=28.0))
    hist_loading = _enrich(_cluster_points(raw_far_pts, radius_m=28.0))
    da_padA = float(bilinear_sample_grid(d_any_grid, x_min, y_min, dx, dy, pad_a_xy[0], pad_a_xy[1]))
    da_padB = float(bilinear_sample_grid(d_any_grid, x_min, y_min, dx, dy, pad_b_xy[0], pad_b_xy[1]))

    # Local road width summary
    unp_w = road_w_m[unp_mask & (road_w_m > 0)]
    hrd_w = road_w_m[hard_mask & (road_w_m > 0)]

    meta = {
        "site_id": site_id,
        "x_min": float(x_min),
        "x_max": float(x_max),
        "y_min": float(y_min),
        "y_max": float(y_max),
        "nx": int(nx),
        "ny": int(ny),
        "grid_matches_zgrid": True,
        "grid_origin_offset": 0.0,
        "roads_local": roads_local,
        "hist_yards": hist_yards,
        "endpoint_yards": hist_yards,
        "hist_loading_spots": hist_loading,
        "default_padA_road_dist_m": round(da_padA, 1),
        "default_padB_road_dist_m": round(da_padB, 1),
        "n_hist_base_points": len(raw_base_pts),
        "n_hist_far_points": len(raw_far_pts),
        "n_ground_takeoff_points": len(extra_hist_yards or []),
        "road_coverage_summary": {
            "hard_px": int(hard_mask.sum()),
            "unpaved_px": int(unp_mask.sum()),
            "hard_median_width_m": round(float(np.median(hrd_w)), 1) if len(hrd_w) else None,
            "unpaved_median_width_m": round(float(np.median(unp_w)), 1) if len(unp_w) else None,
            "n_polylines": len(roads_local),
        },
        "flight_endpoints_in_box": {"lifting_db": n_ep_lift_box, "all_db": n_ep_all_box},
        "road_source": road_source,
        "history_source": "南平历史吊运端点库 + 全库飞行端点 + 迪口岗溪实飞记录融合",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp_j = ROAD_HIST_DIR / f"{site_id}.tmp.json"
    tmp_j.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_j, ROAD_HIST_DIR / f"{site_id}.json")
    return meta


def build_radar_surface_elev_v24(
    scene_dir: Path,
    site_id: str,
    wgs_to_enu: Transformer,
    ux: Tuple[float, float],
    uy: Tuple[float, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    z_grid: np.ndarray,
    cop30_z_grid: np.ndarray,
    chm_1m: np.ndarray,
    pad_a_xy: Tuple[float, float],
    pad_b_xy: Tuple[float, float],
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    max_flights: int = 80,
) -> Dict[str, Any]:
    """Exact elev_v24_20261226 3m empirical radar terrain update using flown 10Hz flights in region."""
    nx3 = int(round((x_max - x_min) / 3.0)) + 1
    ny3 = int(round((y_max - y_min) / 3.0)) + 1
    xs3 = np.linspace(x_min, x_max, nx3)
    ys3 = np.linspace(y_min, y_max, ny3)
    XX3, YY3 = np.meshgrid(xs3, ys3)
    dx3 = (x_max - x_min) / (nx3 - 1)
    dy3 = (y_max - y_min) / (ny3 - 1)

    ny1, nx1 = chm_1m.shape
    dx1 = (x_max - x_min) / max(1, nx1 - 1)
    dy1 = (y_max - y_min) / max(1, ny1 - 1)

    def _samp(arr: np.ndarray, x0: float, y0: float, ddx: float, ddy: float, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
        rc = np.clip((yq - y0) / ddy, 0.0, arr.shape[0] - 1.0)
        cc = np.clip((xq - x0) / ddx, 0.0, arr.shape[1] - 1.0)
        return map_coordinates(arr.astype(np.float64), [rc, cc], order=1, mode="nearest")

    d_cop30_3m = _samp(cop30_z_grid, x_min, y_min, dx, dy, XX3, YY3) - _samp(z_grid, x_min, y_min, dx, dy, XX3, YY3)
    chm_3m = _samp(chm_1m, x_min, y_min, dx1, dy1, XX3, YY3)

    # Locate matching 10Hz radar flights in lift_radar_agl_index.parquet
    ridx = _load_radar_index()
    pad_deg = 0.012
    cand = ridx[
        ridx["takeoff_lon"].between(lon_bounds[0] - pad_deg, lon_bounds[1] + pad_deg)
        & ridx["takeoff_lat"].between(lat_bounds[0] - pad_deg, lat_bounds[1] + pad_deg)
    ]
    if len(cand) > max_flights:
        cand = cand.sort_values("n_frames", ascending=False).head(max_flights)
    cand_rids = set(cand["rid"].astype(str).tolist()) if len(cand) > 0 else set()
    takeoff_map = {
        str(r.rid): (float(r.takeoff_lon), float(r.takeoff_lat))
        for r in cand.itertuples(index=False)
    } if len(cand) > 0 else {}

    xs_pts: List[np.ndarray] = []
    ys_pts: List[np.ndarray] = []
    obs_pts: List[np.ndarray] = []
    chm_pts: List[np.ndarray] = []
    rid_pts: List[np.ndarray] = []

    if cand_rids and TRAJ_LIFT_DIR.is_dir():
        parts = sorted(TRAJ_LIFT_DIR.glob("part_*.parquet"))
        # Read filtered rows via pyarrow dataset filter (fast!)
        try:
            import pyarrow.dataset as ds_pa
            dset = ds_pa.dataset(parts, format="parquet")
            tbl = dset.to_table(
                columns=["rid", "lat", "lon", "rel_h_m", "radar_alt_m"],
                filter=ds_pa.field("rid").isin(list(cand_rids)),
            )
            if tbl.num_rows > 0:
                df_f = tbl.to_pandas()
                # Exact DJI mmWave radar cleaning: finite, radar_alt_m in (0.5, 45.0), valid lat/lon
                m = (
                    np.isfinite(df_f["lat"]) & np.isfinite(df_f["lon"])
                    & np.isfinite(df_f["rel_h_m"]) & np.isfinite(df_f["radar_alt_m"])
                    & (df_f["radar_alt_m"] > 0.5) & (df_f["radar_alt_m"] < 45.0)
                )
                df_f = df_f[m]
                if len(df_f) > 0:
                    lx, ly = _lonlat_to_local(wgs_to_enu, ux, uy, df_f["lon"].to_numpy(np.float64), df_f["lat"].to_numpy(np.float64))
                    in_b = (lx >= x_min) & (lx <= x_max) & (ly >= y_min) & (ly <= y_max)
                    if np.any(in_b):
                        df_f = df_f.iloc[np.where(in_b)[0]].copy()
                        lx = lx[in_b]
                        ly = ly[in_b]
                        # Compute takeoff ground z_grid per rid
                        to_lons = np.array([takeoff_map[str(r)][0] for r in df_f["rid"]], dtype=np.float64)
                        to_lats = np.array([takeoff_map[str(r)][1] for r in df_f["rid"]], dtype=np.float64)
                        tx_l, ty_l = _lonlat_to_local(wgs_to_enu, ux, uy, to_lons, to_lats)
                        z_to = _samp(z_grid, x_min, y_min, dx, dy, tx_l, ty_l)
                        z_loc = _samp(z_grid, x_min, y_min, dx, dy, lx, ly)
                        # Observed surface elevation relative to z_grid (exact elev_v24 definition)
                        obs_wrt = (z_to + df_f["rel_h_m"].to_numpy(np.float64) - df_f["radar_alt_m"].to_numpy(np.float64)) - z_loc
                        chm_pt = _samp(chm_1m, x_min, y_min, dx1, dy1, lx, ly)
                        ok_o = np.isfinite(obs_wrt) & (np.abs(obs_wrt) <= 45.0)
                        if np.any(ok_o):
                            xs_pts.append(lx[ok_o])
                            ys_pts.append(ly[ok_o])
                            obs_pts.append(obs_wrt[ok_o])
                            chm_pts.append(chm_pt[ok_o])
                            rid_pts.append(df_f["rid"].astype(str).to_numpy()[ok_o])
        except Exception as exc:
            print(f"[UNIVERSAL_RADAR] warn scanning trajectories_lift: {exc}", flush=True)

    N_map = np.zeros((ny3, nx3), dtype=np.float64)
    S_map = np.zeros((ny3, nx3), dtype=np.float64)
    n_flights_used = 0
    n_frames_used = 0
    alpha, beta = ELEV_V24_ALPHA, ELEV_V24_BETA
    prior_source = "global_fallback"

    if xs_pts:
        x_all = np.concatenate(xs_pts)
        y_all = np.concatenate(ys_pts)
        obs_all = np.concatenate(obs_pts)
        chm_all = np.concatenate(chm_pts)
        rid_all = np.concatenate(rid_pts)
        u_rids, rcode = np.unique(rid_all, return_inverse=True)
        n_flights_used = int(len(u_rids))
        n_frames_used = int(len(x_all))

        if n_flights_used >= 5 and len(chm_all) >= 50:
            # Local Huber/OLS CHM prior fit matching elev_v24
            c_ok = np.isfinite(chm_all) & np.isfinite(obs_all) & (obs_all >= -5.0) & (obs_all <= 25.0)
            if c_ok.sum() >= 30 and float(np.std(chm_all[c_ok])) > 0.5:
                A = np.vstack([chm_all[c_ok], np.ones(int(c_ok.sum()))]).T
                coef, _, _, _ = np.linalg.lstsq(A, obs_all[c_ok], rcond=None)
                alpha = float(np.clip(coef[0], 0.0, 1.0))
                beta = float(np.clip(coef[1], 0.0, 10.0))
                prior_source = "local_flight_fit"

        s_chm_3m = np.clip(alpha * chm_3m + beta, 0.0, 20.0)
        s_prior_3m = d_cop30_3m + s_chm_3m
        s_prior_pts = _samp(s_prior_3m, x_min, y_min, dx3, dy3, x_all, y_all)
        rr = obs_all - s_prior_pts
        ix = np.clip(np.round((x_all - x_min) / dx3).astype(np.int64), 0, nx3 - 1)
        iy = np.clip(np.round((y_all - y_min) / dy3).astype(np.int64), 0, ny3 - 1)
        cell_flat = iy * nx3 + ix
        n_r = int(len(u_rids))
        comb = cell_flat * n_r + rcode.astype(np.int64)
        u_c, inv = np.unique(comb, return_inverse=True)
        sums = np.bincount(inv, weights=rr, minlength=len(u_c))
        cnts = np.bincount(inv, minlength=len(u_c))
        cell_means = sums / cnts
        cell_of_u = u_c // n_r
        N_map = np.bincount(cell_of_u, minlength=ny3 * nx3).reshape(ny3, nx3).astype(np.float64)
        S_map = np.bincount(cell_of_u, weights=cell_means, minlength=ny3 * nx3).reshape(ny3, nx3).astype(np.float64)
    else:
        s_chm_3m = np.clip(alpha * chm_3m + beta, 0.0, 20.0)
        s_prior_3m = d_cop30_3m + s_chm_3m

    N_sm = gaussian_filter(N_map, sigma=ELEV_V24_SIGMA_CELLS, mode="nearest")
    S_sm = gaussian_filter(S_map, sigma=ELEV_V24_SIGMA_CELLS, mode="nearest")
    delta_z = S_sm / (N_sm + ELEV_V24_KAPPA_FLIGHTS)
    offset_3m = np.clip(s_prior_3m + delta_z, -35.0, 40.0).astype(np.float32)
    weight_3m = (N_sm / (N_sm + ELEV_V24_KAPPA_FLIGHTS)).astype(np.float32)

    np.save(scene_dir / "cop30_z_grid.npy", cop30_z_grid.astype(np.float32))
    np.save(scene_dir / "radar_offset_3m.npy", offset_3m)
    np.save(scene_dir / "radar_weight_3m.npy", weight_3m)

    cov_ge_05 = float(100.0 * np.mean(weight_3m >= 0.5))
    cov_ge_02 = float(100.0 * np.mean(weight_3m >= 0.2))
    pad_a_off = float(_samp(offset_3m, x_min, y_min, dx3, dy3, np.array([pad_a_xy[0]]), np.array([pad_a_xy[1]]))[0])
    pad_b_off = float(_samp(offset_3m, x_min, y_min, dx3, dy3, np.array([pad_b_xy[0]]), np.array([pad_b_xy[1]]))[0])

    radar_meta = {
        "version": ELEV_V24_VERSION,
        "site_id": site_id,
        "grid_3m": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max),
            "dx": float(dx3), "dy": float(dy3),
            "nx": int(nx3), "ny": int(ny3),
        },
        "data_coverage": {
            "n_flights_total_used": n_flights_used,
            "n_frames_flag0_in_box": n_frames_used,
            "grid_covered_pct_w_ge_05": round(cov_ge_05, 2),
            "grid_covered_pct_w_ge_02": round(cov_ge_02, 2),
            "pad_a_offset_m": round(pad_a_off, 3),
            "pad_b_offset_m": round(pad_b_off, 3),
        },
        "prior_params": {
            "prior_source": prior_source,
            "alpha": alpha, "beta": beta,
            "sigma_cells": ELEV_V24_SIGMA_CELLS,
            "kappa_flights": ELEV_V24_KAPPA_FLIGHTS,
        },
    }
    (scene_dir / "radar_surface_meta.json").write_text(json.dumps(radar_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return radar_meta


def _sample_plants_from_chm(
    chm_grid: np.ndarray,
    z_grid: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    dx: float,
    dy: float,
    pad_a_xy: Tuple[float, float],
    pad_b_xy: Tuple[float, float],
    seed: int = 42,
    max_plants: int = 380,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ny, nx = chm_grid.shape
    ys = np.linspace(y_min, y_max, ny)
    xs = np.linspace(x_min, x_max, nx)
    XX, YY = np.meshgrid(xs, ys)
    dA = np.hypot(XX - pad_a_xy[0], YY - pad_a_xy[1])
    dB = np.hypot(XX - pad_b_xy[0], YY - pad_b_xy[1])
    cand = (chm_grid >= 3.0) & (dA >= 16.0) & (dB >= 14.0)
    ry, rx = np.where(cand)
    if len(ry) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    n_pick = min(max_plants, len(ry))
    idx = rng.choice(len(ry), size=n_pick, replace=False)
    pts = []
    for i in idx:
        px = float(xs[rx[i]] + rng.uniform(-0.4 * dx, 0.4 * dx))
        py = float(ys[ry[i]] + rng.uniform(-0.4 * dy, 0.4 * dy))
        pz = float(bilinear_sample_grid(z_grid, x_min, y_min, dx, dy, px, py))
        ph = float(np.clip(chm_grid[ry[i], rx[i]], 4.0, 22.0))
        pr = float(np.clip(1.6 + 0.14 * ph, 1.8, 4.5))
        az = float(rng.uniform(0.0, 360.0))
        pts.append([px, py, pz, ph, pr, az])
    return np.array(pts, dtype=np.float32)


def analyze_corridor_los_and_relay(
    scene_dir: Path,
    pad_a_xy: Sequence[float],
    pad_b_xy: Sequence[float],
    pilot_h_m: float = 2.0,
    drone_agl_m: float = 12.0,
    payload_kg: float = 75.0,
    road_hist_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute exact dense terrain + 100% full-canopy Radio LOS profile, occlusion ridge,
    strictly-qualified Pilot Standing Highpoint / Relay location (with <=1m dense sampling &
    5m endpoint clearing assumption), and conservative floor-based T100S battery model."""
    meta = json.loads((scene_dir / "scene_meta.json").read_text(encoding="utf-8"))
    z_grid = np.load(scene_dir / "z_grid.npy").astype(np.float64)
    chm_p = scene_dir / "chm_grid.npy"
    chm_1m_p = scene_dir / "chm_grid_1m.npy"
    chm_grid = np.load(chm_p).astype(np.float64) if chm_p.is_file() else np.full_like(z_grid, 10.0)
    # Prefer true 1m Meta CHM grid for dense LOS/relay verification when available!
    chm_dense_grid = np.load(chm_1m_p).astype(np.float64) if chm_1m_p.is_file() else chm_grid
    chm_eval_res_m = 1.0 if chm_1m_p.is_file() else float(meta.get("dx", 5.0))
    z0 = float(meta.get("z_origin", 0.0))
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    dx, dy = float(meta["dx"]), float(meta["dy"])
    lon_a_0, lat_a_0 = float(meta["lon_lat_A"][0]), float(meta["lon_lat_A"][1])
    az_deg = float(meta.get("azimuth_deg", 0.0))
    _, enu_to_wgs, ux, uy = _make_local_transforms(lon_a_0, lat_a_0, az_deg)

    # Also incorporate empirical 3m radar offset where weight >= 0.2!
    radar_off_p = scene_dir / "radar_offset_3m.npy"
    radar_w_p = scene_dir / "radar_weight_3m.npy"
    radar_off = np.load(radar_off_p).astype(np.float64) if radar_off_p.is_file() else None
    radar_w = np.load(radar_w_p).astype(np.float64) if radar_w_p.is_file() else None

    ax, ay = float(pad_a_xy[0]), float(pad_a_xy[1])
    bx, by = float(pad_b_xy[0]), float(pad_b_xy[1])
    dist_m = float(math.hypot(bx - ax, by - ay))

    endpoint_clear_m = 5.0
    relay_pole_h = 2.2
    los_margin_m = 2.0
    max_relay_local_chm_m = 3.0

    def _samp_g(arr: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
        ny_a, nx_a = arr.shape
        ddx = (x_max - x_min) / max(1, nx_a - 1)
        ddy = (y_max - y_min) / max(1, ny_a - 1)
        rc = np.clip((yq - y_min) / ddy, 0.0, ny_a - 1.0)
        cc = np.clip((xq - x_min) / ddx, 0.0, nx_a - 1.0)
        return map_coordinates(arr, [rc, cc], order=1, mode="nearest")

    def _samp_top(xq: np.ndarray, yq: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        zg_s = _samp_g(z_grid, xq, yq)
        cg_s = np.clip(_samp_g(chm_dense_grid, xq, yq), 0.0, 40.0)
        if radar_off is not None and radar_w is not None:
            ro_s = _samp_g(radar_off, xq, yq)
            rw_s = _samp_g(radar_w, xq, yq)
            eff_c = np.where(rw_s >= 0.2, np.maximum(cg_s * (1.0 - rw_s) + np.maximum(0.0, ro_s) * rw_s, 0.0), cg_s)
        else:
            eff_c = cg_s
        return zg_s, eff_c, zg_s + eff_c

    def _dense_ray_clearances(x1: float, y1: float, z1: float, x2: float, y2: float, z2: float, step_m: float = 1.0) -> Tuple[float, float, float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seg_len = float(math.hypot(x2 - x1, y2 - y1))
        n_s = max(61, int(math.ceil(seg_len / max(0.5, step_m))) + 1)
        ts_s = np.linspace(0.0, 1.0, n_s)
        xs_s = x1 + ts_s * (x2 - x1)
        ys_s = y1 + ts_s * (y2 - y1)
        zg_s, cg_s, top_s = _samp_top(xs_s, ys_s)
        ray_s = z1 + ts_s * (z2 - z1)
        # Apply explicit 5m endpoint clearing assumption ONLY within 5m of either endpoint
        dist_s = ts_s * seg_len
        interior_mask = (dist_s >= endpoint_clear_m) & ((seg_len - dist_s) >= endpoint_clear_m)
        if not np.any(interior_mask):
            interior_mask = np.ones(n_s, dtype=bool)
            interior_mask[0] = False
            interior_mask[-1] = False
        idx_int = np.flatnonzero(interior_mask)
        bare_c = ray_s - zg_s
        can_c = ray_s - top_s
        wb_rel = int(np.argmin(bare_c[idx_int]))
        wc_rel = int(np.argmin(can_c[idx_int]))
        wb_idx = int(idx_int[wb_rel])
        wc_idx = int(idx_int[wc_rel])
        return float(bare_c[wb_idx]), float(can_c[wc_idx]), seg_len, wc_idx, ts_s, zg_s, top_s, ray_s

    zA_local = float(_samp_g(z_grid, np.array([ax]), np.array([ay]))[0])
    zB_local = float(_samp_g(z_grid, np.array([bx]), np.array([by]))[0])
    zA_abs = z0 + zA_local
    zB_abs = z0 + zB_local
    dz_m = zB_abs - zA_abs
    slant_m = float(math.hypot(dist_m, dz_m))
    a_lon, a_lat = _local_to_lonlat(enu_to_wgs, ux, uy, np.array([ax]), np.array([ay]))
    b_lon, b_lat = _local_to_lonlat(enu_to_wgs, ux, uy, np.array([bx]), np.array([by]))

    # Guard against coincident or ultra-short lines (< 20m, matching ABS_MIN_DIST_M): indeterminate LOS & infeasible ops
    if dist_m < 20.0:
        dist_floor2 = min(19.99, round(dist_m, 2))
        dist_str = f"{dist_floor2:.2f}"
        return {
            "site_id": str(meta.get("site_id", "")),
            "model_assumptions": {
                "pilot_h_m": pilot_h_m, "drone_agl_m": drone_agl_m, "relay_antenna_h_m": relay_pole_h,
                "endpoint_clear_m": endpoint_clear_m, "canopy_factor": 1.0, "los_margin_m": los_margin_m,
                "max_relay_local_chm_m": max_relay_local_chm_m, "sample_step_m": 1.0,
                "chm_eval_res_m": chm_eval_res_m, "usable_battery_wh": 1550.0, "min_valid_dist_m": 20.0,
            },
            "pad_a": {"x": round(ax, 1), "y": round(ay, 1), "lon": round(float(a_lon[0]), 6), "lat": round(float(a_lat[0]), 6), "elev_m": round(zA_abs, 1)},
            "pad_b": {"x": round(bx, 1), "y": round(by, 1), "lon": round(float(b_lon[0]), 6), "lat": round(float(b_lat[0]), 6), "elev_m": round(zB_abs, 1)},
            "dist_m": dist_floor2,
            "dz_m": round(dz_m, 1),
            "slant_m": round(slant_m, 2),
            "los_indeterminate": True,
            "occluded": None,
            "worst_bare_clearance_m": None,
            "worst_canopy_clearance_m": None,
            "worst_ridge": None,
            "recommended_relay": None,
            "relay_status": "none_qualified",
            "relay_note": f"两点重合或间距不足 20 m（实测 {dist_str} m），有效采样不足，无法判定通视与高点",
            "profile": {"s_m": [0.0, dist_floor2], "ground_m": [round(zA_abs, 1), round(zB_abs, 1)], "canopy_top_m": [round(zA_abs, 1), round(zB_abs, 1)], "los_ray_m": [round(zA_abs + pilot_h_m, 1), round(zB_abs + drone_agl_m, 1)]},
            "field_ops": {
                "feasible": False,
                "infeasible_reason": f"两点重合或航距不足 20 m（实测 {dist_str} m），不可估算续航与产能",
                "payload_kg": round(payload_kg, 1),
                "usable_wh": 1550.0,
                "est_wh_per_trip": None,
                "est_wh_per_sortie": None,
                "est_trip_s": None,
                "est_laps_per_bat": 0,
                "est_sortie_s": None,
                "wait_2bat_s": None,
                "wait_3bat_s": None,
                "tons_per_hour_2bat": None,
                "tons_per_hour_3bat": None,
                "gain_3bat_pct": None,
                "disclaimer": "航距低于20m最低门槛，不提供产能估算",
            },
        }

    worst_bare_clr, worst_canopy_clr, _, wc_idx, ts_d, zg_d, top_d, ray_d = _dense_ray_clearances(
        ax, ay, zA_local + pilot_h_m, bx, by, zB_local + drone_agl_m, step_m=1.0
    )
    occluded = bool(worst_canopy_clr < los_margin_m)
    px_wc = ax + float(ts_d[wc_idx]) * (bx - ax)
    py_wc = ay + float(ts_d[wc_idx]) * (by - ay)

    w_lon, w_lat = _local_to_lonlat(enu_to_wgs, ux, uy, np.array([px_wc]), np.array([py_wc]))

    # Downsample profile cleanly to ~101 plotting points (always preserving worst ridge spike!)
    n_plot = min(101, len(ts_d))
    plot_idx = np.unique(np.concatenate([np.round(np.linspace(0, len(ts_d) - 1, n_plot)).astype(int), np.array([wc_idx])]))

    # Search for STRICTLY QUALIFIED open Pilot Standing Highpoint / DJI Relay Point
    rh_dir = road_hist_dir or ROAD_HIST_DIR
    sid = str(meta.get("site_id", ""))
    d_any_grid = None
    npz_p = rh_dir / f"{sid}.npz"
    if npz_p.is_file():
        try:
            d_any_grid = np.load(npz_p)["d_any_grid"].astype(np.float64)
        except Exception:
            d_any_grid = None

    ny_g, nx_g = z_grid.shape
    stride = max(1, int(round(10.0 / dx)))
    gy_i, gx_i = np.meshgrid(np.arange(2, ny_g - 2, stride), np.arange(2, nx_g - 2, stride), indexing="ij")
    cand_x = x_min + gx_i.ravel() * dx
    cand_y = y_min + gy_i.ravel() * dy
    mid_x, mid_y = 0.5 * (ax + bx), 0.5 * (ay + by)
    d_mid = np.hypot(cand_x - mid_x, cand_y - mid_y)
    d_a_arr = np.hypot(cand_x - ax, cand_y - ay)
    d_b_arr = np.hypot(cand_x - bx, cand_y - by)
    # Candidate must be within search corridor and >= 15m from both A and B
    keep = (d_mid <= max(320.0, 0.72 * dist_m)) & (d_a_arr >= 15.0) & (d_b_arr >= 15.0)
    cand_x, cand_y = cand_x[keep], cand_y[keep]
    cand_z, cand_chm, _ = _samp_top(cand_x, cand_y)
    # Hard pre-filter: relay standing spot itself must be open (local canopy < 3.0m)
    open_mask = cand_chm < max_relay_local_chm_m
    cand_x, cand_y, cand_z, cand_chm = cand_x[open_mask], cand_y[open_mask], cand_z[open_mask], cand_chm[open_mask]

    # Stage 1 fast coarse screen (25 interior samples with 5m endpoint margin)
    screened: List[Tuple[float, float, float, float, float]] = []
    if len(cand_x) > 0:
        d_rd_arr = _samp_g(d_any_grid, cand_x, cand_y) if d_any_grid is not None else np.full_like(cand_x, 50.0)
        for cx, cy, cz, cchm, drd in zip(cand_x, cand_y, cand_z, cand_chm, d_rd_arr):
            seg_a = float(math.hypot(ax - cx, ay - cy))
            seg_b = float(math.hypot(bx - cx, by - cy))
            fa0 = min(0.45, endpoint_clear_m / max(1.0, seg_a))
            fb0 = min(0.45, endpoint_clear_m / max(1.0, seg_b))
            ta = np.linspace(fa0, 1.0 - fa0, 25)
            tb = np.linspace(fb0, 1.0 - fb0, 25)
            _, _, top_a = _samp_top(cx + ta * (ax - cx), cy + ta * (ay - cy))
            _, _, top_b = _samp_top(cx + tb * (bx - cx), cy + tb * (by - cy))
            ra = (cz + relay_pole_h) + ta * ((zA_local + drone_agl_m) - (cz + relay_pole_h))
            rb = (cz + relay_pole_h) + tb * ((zB_local + drone_agl_m) - (cz + relay_pole_h))
            ca_min = float(np.min(ra - top_a))
            cb_min = float(np.min(rb - top_b))
            if min(ca_min, cb_min) >= -1.0:
                sc0 = min(ca_min, cb_min) * 3.0 - min(float(drd), 200.0) * 0.22 - seg_a * 0.03
                screened.append((sc0, float(cx), float(cy), float(cz), float(cchm)))

    screened.sort(key=lambda t: t[0], reverse=True)

    # Stage 2 EXACT DENSE <=1.0m verification on Top-60 open candidates (+ fine 5m neighborhood around top 8)
    verify_pts: List[Tuple[float, float]] = [(t[1], t[2]) for t in screened[:60]]
    for _, vx0, vy0, _, _ in screened[:8]:
        for ox in (-5.0, 0.0, 5.0):
            for oy in (-5.0, 0.0, 5.0):
                if ox == 0.0 and oy == 0.0:
                    continue
                nxp, nyp = vx0 + ox, vy0 + oy
                if x_min + 6 <= nxp <= x_max - 6 and y_min + 6 <= nyp <= y_max - 6:
                    verify_pts.append((nxp, nyp))

    best_relay: Optional[Dict[str, Any]] = None
    best_score = -1e18
    seen_xy = set()
    for cx, cy in verify_pts:
        key_xy = (round(cx, 1), round(cy, 1))
        if key_xy in seen_xy:
            continue
        seen_xy.add(key_xy)
        cz_a, cchm_a, _ = _samp_top(np.array([cx]), np.array([cy]))
        cz, cchm = float(cz_a[0]), float(cchm_a[0])
        if cchm >= max_relay_local_chm_m:
            continue
        clr_a_bare, clr_a_can, seg_a_len, _, _, _, _, _ = _dense_ray_clearances(
            cx, cy, cz + relay_pole_h, ax, ay, zA_local + drone_agl_m, step_m=1.0
        )
        if min(clr_a_bare, clr_a_can) < los_margin_m:
            continue
        clr_b_bare, clr_b_can, seg_b_len, _, _, _, _, _ = _dense_ray_clearances(
            cx, cy, cz + relay_pole_h, bx, by, zB_local + drone_agl_m, step_m=1.0
        )
        if min(clr_b_bare, clr_b_can) < los_margin_m:
            continue

        # Strictly qualified! Rank by clearance safety margin + road accessibility + proximity to A
        min_bare = min(clr_a_bare, clr_b_bare)
        min_can = min(clr_a_can, clr_b_can)
        d_rd = float(_samp_g(d_any_grid, np.array([cx]), np.array([cy]))[0]) if d_any_grid is not None else 50.0
        sc = min(min_can, 20.0) * 3.0 + min(min_bare, 25.0) * 1.5 - min(d_rd, 200.0) * 0.25 - seg_a_len * 0.035 - cchm * 2.0
        if sc > best_score:
            best_score = sc
            rlon, rlat = _local_to_lonlat(enu_to_wgs, ux, uy, np.array([cx]), np.array([cy]))
            best_relay = {
                "qualified": True,
                "x": round(float(cx), 1),
                "y": round(float(cy), 1),
                "lon": round(float(rlon[0]), 6),
                "lat": round(float(rlat[0]), 6),
                "elev_m": round(z0 + cz, 1),
                "chm_at_relay_m": round(cchm, 1),
                "antenna_h_m": relay_pole_h,
                "endpoint_clear_m": endpoint_clear_m,
                "dist_from_a_m": round(seg_a_len, 1),
                "clr_to_a_m": round(clr_a_bare, 1),
                "clr_to_b_m": round(clr_b_bare, 1),
                "clr_to_a_canopy_m": round(clr_a_can, 1),
                "clr_to_b_canopy_m": round(clr_b_can, 1),
                "d_road_m": round(d_rd, 1) if (d_any_grid is not None and d_rd < 990.0) else None,
                "unobstructed": True,
                "canopy_unobstructed": True,
            }

    # Conservative floor-based T100S battery & model validity envelope check
    # Calibrated validity range: dist_m <= 1500m, |dz_m| <= 400m; usable DB2160 swing = 1550 Wh
    usable_wh = 1550.0
    v_cruise = 7.6
    t_leg = max(dist_m / v_cruise, abs(dz_m) / 3.2) + 0.18 * min(dist_m / v_cruise, abs(dz_m) / 3.2)
    trip_s = max(55.0, 2.0 * t_leg + 45.0)
    wh_trip = (0.32 * dist_m + (1.45 * max(0.0, dz_m) + 0.45 * max(0.0, -dz_m)) + 95.0) * (0.72 + 0.28 * payload_kg / 75.0)
    in_envelope = (dist_m <= 1500.0) and (abs(dz_m) <= 400.0)
    laps_per_bat = int(math.floor(usable_wh / max(1.0, wh_trip))) if in_envelope else 0
    laps_per_bat = min(6, max(0, laps_per_bat))
    feasible = bool(in_envelope and laps_per_bat >= 1)

    if feasible:
        sortie_s = laps_per_bat * trip_s
        wait_2bat_s = max(45.0, 720.0 - sortie_s)
        wait_3bat_s = max(45.0, 360.0 - sortie_s)
        tph_2bat = round((3600.0 / (sortie_s + wait_2bat_s)) * laps_per_bat * payload_kg / 1000.0, 2)
        tph_3bat = round((3600.0 / (sortie_s + wait_3bat_s)) * laps_per_bat * payload_kg / 1000.0, 2)
        gain_3bat = round((tph_3bat / max(0.01, tph_2bat) - 1.0) * 100.0, 1)
        infeasible_reason = None
    else:
        sortie_s = None
        wait_2bat_s = None
        wait_3bat_s = None
        tph_2bat = None
        tph_3bat = None
        gain_3bat = None
        if not in_envelope:
            infeasible_reason = f"航距({dist_m:.0f}m)或高差({abs(dz_m):.0f}m)超出模型标定范围(≤1500m / ≤400m)，不可估算"
        else:
            infeasible_reason = f"单趟预估耗电 {wh_trip:.0f} Wh 超出单块电池可用预算({usable_wh:.0f} Wh)，不可单电直飞"

    return {
        "site_id": sid,
        "model_assumptions": {
            "pilot_h_m": pilot_h_m,
            "drone_agl_m": drone_agl_m,
            "relay_antenna_h_m": relay_pole_h,
            "endpoint_clear_m": endpoint_clear_m,
            "canopy_factor": 1.0,
            "los_margin_m": los_margin_m,
            "max_relay_local_chm_m": max_relay_local_chm_m,
            "sample_step_m": 1.0,
            "chm_eval_res_m": chm_eval_res_m,
            "usable_battery_wh": usable_wh,
        },
        "pad_a": {"x": round(ax, 1), "y": round(ay, 1), "lon": round(float(a_lon[0]), 6), "lat": round(float(a_lat[0]), 6), "elev_m": round(zA_abs, 1)},
        "pad_b": {"x": round(bx, 1), "y": round(by, 1), "lon": round(float(b_lon[0]), 6), "lat": round(float(b_lat[0]), 6), "elev_m": round(zB_abs, 1)},
        "dist_m": round(dist_m, 1),
        "dz_m": round(dz_m, 1),
        "slant_m": round(slant_m, 1),
        "occluded": occluded,
        "worst_bare_clearance_m": round(worst_bare_clr, 1),
        "worst_canopy_clearance_m": round(worst_canopy_clr, 1),
        "worst_ridge": {
            "x": round(px_wc, 1),
            "y": round(py_wc, 1),
            "dist_from_a_m": round(float(ts_d[wc_idx] * dist_m), 1),
            "elev_m": round(z0 + float(zg_d[wc_idx]), 1),
            "canopy_m": round(float(top_d[wc_idx] - zg_d[wc_idx]), 1),
            "lon": round(float(w_lon[0]), 6),
            "lat": round(float(w_lat[0]), 6),
        },
        "recommended_relay": best_relay,
        "relay_status": "qualified" if best_relay is not None else "none_qualified",
        "relay_note": (
            f"杆高{relay_pole_h}m、端点{endpoint_clear_m:.0f}m清障、100%林冠≤1m加密校验通过，仍需现场核实开阔度"
            if best_relay is not None
            else f"未找到满足全林冠≥{los_margin_m:.0f}m双通视且站位开阔(林冠<{max_relay_local_chm_m:.0f}m)的合格高点（杆高{relay_pole_h}m/端点{endpoint_clear_m:.0f}m清障），请现场实勘或改用高杆/空中中继"
        ),
        "profile": {
            "s_m": [round(float(ts_d[i] * dist_m), 1) for i in plot_idx],
            "ground_m": [round(z0 + float(zg_d[i]), 1) for i in plot_idx],
            "canopy_top_m": [round(z0 + float(top_d[i]), 1) for i in plot_idx],
            "los_ray_m": [round(z0 + float(ray_d[i]), 1) for i in plot_idx],
        },
        "field_ops": {
            "feasible": feasible,
            "infeasible_reason": infeasible_reason,
            "payload_kg": round(payload_kg, 1),
            "usable_wh": usable_wh,
            "est_wh_per_trip": round(wh_trip, 1),
            "est_wh_per_sortie": round(laps_per_bat * wh_trip, 1) if feasible else None,
            "est_trip_s": round(trip_s, 0) if feasible else None,
            "est_laps_per_bat": laps_per_bat,
            "est_sortie_s": round(sortie_s, 0) if feasible else None,
            "wait_2bat_s": round(wait_2bat_s, 0) if feasible else None,
            "wait_3bat_s": round(wait_3bat_s, 0) if feasible else None,
            "tons_per_hour_2bat": tph_2bat,
            "tons_per_hour_3bat": tph_3bat,
            "gain_3bat_pct": gain_3bat,
            "disclaimer": "保守模型估算(1550Wh向下取整)，未经现场换电实测验证",
        },
    }


def build_universal_region_scene(
    lon_a: float,
    lat_a: float,
    lon_b: Optional[float] = None,
    lat_b: Optional[float] = None,
    site_id: Optional[str] = None,
    name: Optional[str] = None,
    county_name: Optional[str] = None,
    pad_margin_m: float = 220.0,
    dx: float = 5.0,
    fetch_remote: bool = True,
    fuse_radar: bool = True,
    fuse_local_dsm: bool = True,
    force_rebuild: bool = False,
    extra_hist_yards: Optional[List[Tuple[float, float, int]]] = None,
    extra_hist_loading: Optional[List[Tuple[float, float, int]]] = None,
    empirical_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a complete universal regional 3D MuJoCo + AI Pad Planning scene anywhere our DEM covers."""
    t_start = time.perf_counter()
    lon_a, lat_a = float(lon_a), float(lat_a)
    if not (115.8 <= lon_a <= 120.2 and 25.8 <= lat_a <= 29.2):
        raise ValueError(f"坐标 ({lon_a:.5f}, {lat_a:.5f}) 超出当前福建/南平高程数据覆盖范围 [115.8..120.2, 25.8..29.2]")

    # If B not supplied, pick a default 260m uphill target along local DEM slope gradient
    if lon_b is None or lat_b is None:
        with rasterio.open(NP_DEM_VRT) as dds:
            ang_grid = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
            d_deg = 260.0 / 111320.0
            c_lons = lon_a + d_deg * np.sin(ang_grid) / max(0.3, math.cos(math.radians(lat_a)))
            c_lats = lat_a + d_deg * np.cos(ang_grid)
            zs, ok = _bilinear_sample_raster(dds, c_lons, c_lats, order=1)
            z_center, _ = _bilinear_sample_raster(dds, np.array([lon_a]), np.array([lat_a]), order=1)
            if np.any(ok):
                best_i = int(np.nanargmax(zs - float(z_center[0])))
                lon_b, lat_b = float(c_lons[best_i]), float(c_lats[best_i])
            else:
                lon_b = lon_a + 260.0 / (111320.0 * math.cos(math.radians(lat_a)))
                lat_b = lat_a
    else:
        lon_b, lat_b = float(lon_b), float(lat_b)

    # Compute exact distance and azimuth A -> B
    w2e0, _, _, _ = _make_local_transforms(lon_a, lat_a, 0.0)
    eb, nb = w2e0.transform(lon_b, lat_b)
    dist_ab = float(math.hypot(eb, nb))
    if dist_ab < 25.0:
        raise ValueError(f"装货点 A 与卸货点 B 距离过近 ({dist_ab:.1f}m < 25m)")
    if dist_ab > 1800.0:
        raise ValueError(f"装货点 A 与卸货点 B 距离过远 ({dist_ab:.1f}m > 1800m)，请控制在 1.8km 内以保证高清网格精度")
    azimuth_deg = float((math.degrees(math.atan2(eb, nb)) + 360.0) % 360.0)

    if site_id is None:
        key_str = f"{lon_a:.5f}|{lat_a:.5f}|{lon_b:.5f}|{lat_b:.5f}|{int(round(pad_margin_m))}"
        site_id = "REG_" + hashlib.sha1(key_str.encode()).hexdigest()[:10].upper()

    UNIVERSAL_SCENES_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = (UNIVERSAL_SCENES_DIR / site_id).resolve()

    with _get_build_lock(site_id):
        if not force_rebuild and (out_dir / ".done").is_file() and (out_dir / "scene_meta.json").is_file() and (ROAD_HIST_DIR / f"{site_id}.json").is_file():
            meta = json.loads((out_dir / "scene_meta.json").read_text(encoding="utf-8"))
            los = analyze_corridor_los_and_relay(out_dir, meta["pad_A"][:2], meta["pad_B"][:2])
            return {"ok": True, "cached": True, "site_id": site_id, "scene_dir": str(out_dir), "scene_meta": meta, "los": los}

        wgs_to_enu, enu_to_wgs, ux, uy = _make_local_transforms(lon_a, lat_a, azimuth_deg)
        margin_x = float(max(180.0, min(280.0, pad_margin_m)))
        margin_y = float(max(220.0, min(340.0, pad_margin_m + (80.0 if dist_ab > 500.0 else 0.0))))
        x_min = -math.ceil(margin_x / dx) * dx
        x_max = math.ceil((dist_ab + margin_x) / dx) * dx
        y_min = -math.ceil(margin_y / dx) * dx
        y_max = math.ceil(margin_y / dx) * dx
        nx = int(round((x_max - x_min) / dx)) + 1
        ny = int(round((y_max - y_min) / dx)) + 1

        xs = np.linspace(x_min, x_max, nx)
        ys = np.linspace(y_min, y_max, ny)
        XX, YY = np.meshgrid(xs, ys)
        lons_g, lats_g = _local_to_lonlat(enu_to_wgs, ux, uy, XX, YY)

        # 1) Copernicus 30m DEM base
        if not NP_DEM_VRT.is_file():
            raise FileNotFoundError(f"Missing DEM VRT: {NP_DEM_VRT}")
        with rasterio.open(NP_DEM_VRT) as dds:
            cop_abs, in_dem = _bilinear_sample_raster(dds, lons_g, lats_g, order=3)
        if float(np.mean(in_dem)) < 0.90:
            raise ValueError(f"该区域仅 {100.0*np.mean(in_dem):.1f}% 落在当前高程 DEM 内")
        med_z = float(np.nanmedian(cop_abs))
        cop_abs = np.where(np.isfinite(cop_abs), cop_abs, med_z)

        z_abs = cop_abs.copy()
        terrain_source = "Copernicus_30m_DEM"
        hd_dsm_used: Optional[Dict[str, Any]] = None

        # 2) Auto-fuse local higher-res UAV DSM wherever overlapping
        if fuse_local_dsm:
            for dsm_name, dsm_path, dsm_res in LOCAL_HD_DSMS:
                if not dsm_path.is_file():
                    continue
                try:
                    with rasterio.open(dsm_path) as hds:
                        hd_vals, hd_ok = _bilinear_sample_raster(hds, lons_g, lats_g, order=1)
                    frac = float(np.mean(hd_ok))
                    if frac >= 0.05:
                        # Smoothly align DSM datum to Copernicus at overlap median to prevent step seams
                        diff_med = float(np.median(hd_vals[hd_ok] - cop_abs[hd_ok]))
                        z_abs = np.where(hd_ok, hd_vals - (diff_med if abs(diff_med) > 25.0 else 0.0), z_abs)
                        terrain_source = f"{dsm_name}+Copernicus_30m"
                        hd_dsm_used = {"name": dsm_name, "res_m": dsm_res, "overlap_pct": round(100.0 * frac, 1)}
                        break
                except Exception as exc:
                    print(f"[UNIVERSAL_DSM] warn {dsm_name}: {exc}", flush=True)

        z_origin = float(np.min(z_abs))
        z_mj = (z_abs - z_origin).astype(np.float32)
        cop30_z_grid = (cop_abs - z_origin).astype(np.float32)
        z_span = float(max(1.0, np.max(z_mj)))

        tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{site_id}_", dir=str(UNIVERSAL_SCENES_DIR))).resolve()
        try:
            write_hfield_files(z_mj, z_span, tmp_dir)

            # 3) Meta WRI 1m Canopy Height Model
            # Use 1m grid up to 1400px, else 2m resampled to 1m for memory safety
            nx1 = int(round(x_max - x_min)) + 1
            ny1 = int(round(y_max - y_min)) + 1
            step_c = 1.0 if max(nx1, ny1) <= 1300 else 2.0
            nxc = int(round((x_max - x_min) / step_c)) + 1
            nyc = int(round((y_max - y_min) / step_c)) + 1
            xc = np.linspace(x_min, x_max, nxc)
            yc = np.linspace(y_min, y_max, nyc)
            XXc, YYc = np.meshgrid(xc, yc)
            lons_c, lats_c = _local_to_lonlat(enu_to_wgs, ux, uy, XXc, YYc)
            chm_c, chm_source = _fetch_meta_chm_1m(lons_c, lats_c, fetch_remote=fetch_remote)
            if step_c > 1.0:
                chm_1m = nd_zoom(chm_c, (ny1 / nyc, nx1 / nxc), order=1).astype(np.float32)
            else:
                chm_1m = chm_c.astype(np.float32)
            chm_5m = nd_zoom(chm_1m, (ny / ny1, nx / nx1), order=1).astype(np.float32)
            chm_1m = np.clip(chm_1m, 0.0, 40.0)
            chm_5m = np.clip(chm_5m, 0.0, 40.0)
            np.save(tmp_dir / "chm_grid_1m.npy", chm_1m)
            np.save(tmp_dir / "chm_grid.npy", chm_5m)
            bamboo_mask_1m = (chm_1m >= 2.0).astype(np.uint8)
            np.save(tmp_dir / "bamboo_mask_1m.npy", bamboo_mask_1m)

            # 4) Pad A / B & bamboo clumps & MuJoCo terrain.xml
            pad_a_xy = (0.0, 0.0)
            pad_b_xy = (float(dist_ab), 0.0)
            zA = float(bilinear_sample_grid(z_mj, x_min, y_min, dx, dx, pad_a_xy[0], pad_a_xy[1]))
            zB = float(bilinear_sample_grid(z_mj, x_min, y_min, dx, dx, pad_b_xy[0], pad_b_xy[1]))
            pad_A = (pad_a_xy[0], pad_a_xy[1], zA)
            pad_B = (pad_b_xy[0], pad_b_xy[1], zB)

            # Clear canopy right on default Pad A / B in chm_5m for safe pad scoring
            dA_5 = np.hypot(XX - pad_a_xy[0], YY - pad_a_xy[1])
            dB_5 = np.hypot(XX - pad_b_xy[0], YY - pad_b_xy[1])
            chm_5m_clean = np.where((dA_5 < 10.0) | (dB_5 < 10.0), 0.0, chm_5m).astype(np.float32)
            np.save(tmp_dir / "chm_grid.npy", chm_5m_clean)

            seed = abs(hash(site_id)) % (2**31 - 1)
            plants = _sample_plants_from_chm(chm_5m_clean, z_mj, x_min, x_max, y_min, y_max, dx, dx, pad_a_xy, pad_b_xy, seed=seed)
            np.save(tmp_dir / "bamboo_plants.npy", plants)
            np.save(tmp_dir / "bamboo_chm_plants.npy", plants)

            # 5) Esri z17 true-color satellite texture
            tex_img, tex_src = _build_esri_texture(enu_to_wgs, ux, uy, x_min, x_max, y_min, y_max, z_mj, dx, dx, fetch_remote=fetch_remote)
            tex_img.save(tmp_dir / "texture_esri_z17.png")
            tex_img.save(tmp_dir / "texture.png")
            try:
                (tmp_dir / "s2_texture.png").symlink_to("texture.png")
            except OSError:
                shutil.copy2(tmp_dir / "texture.png", tmp_dir / "s2_texture.png")

            # 6) MuJoCo terrain.xml
            xml_info = _write_v5_terrain_xml(
                scene_id=site_id,
                out_dir=tmp_dir,
                z_mj=z_mj,
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                dx=dx,
                dy=dx,
                z_span=z_span,
                pad_A=pad_A,
                pad_B=pad_B,
                plants=plants,
                max_clumps=200,
            )

            # 7) Flown-area 3m Empirical Radar Surface Update (exact elev_v24_20261226)
            radar_meta = {}
            if fuse_radar:
                radar_meta = build_radar_surface_elev_v24(
                    scene_dir=tmp_dir,
                    site_id=site_id,
                    wgs_to_enu=wgs_to_enu,
                    ux=ux,
                    uy=uy,
                    x_min=x_min,
                    x_max=x_max,
                    y_min=y_min,
                    y_max=y_max,
                    nx=nx,
                    ny=ny,
                    dx=dx,
                    dy=dx,
                    z_grid=z_mj,
                    cop30_z_grid=cop30_z_grid,
                    chm_1m=chm_1m,
                    pad_a_xy=pad_a_xy,
                    pad_b_xy=pad_b_xy,
                    lon_bounds=(float(lons_g.min()), float(lons_g.max())),
                    lat_bounds=(float(lats_g.min()), float(lats_g.max())),
                )
            else:
                np.save(tmp_dir / "cop30_z_grid.npy", cop30_z_grid)

            # 8) Road & historical yards assets
            road_meta = _build_road_and_history_assets(
                site_id=site_id,
                enu_to_wgs=enu_to_wgs,
                wgs_to_enu=wgs_to_enu,
                ux=ux,
                uy=uy,
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dx,
                z_mj=z_mj,
                pad_a_xy=pad_a_xy,
                pad_b_xy=pad_b_xy,
                extra_hist_yards=extra_hist_yards,
                extra_hist_loading=extra_hist_loading,
            )

            # 9) Scene metadata
            slope_mean, slope_max = compute_slope_stats(z_mj, dx, dx)
            dz_m = float(zB - zA)
            nz_c = chm_5m_clean[chm_5m_clean > 0.5]
            chm_stats = {
                "site_id": site_id,
                "chm_source": chm_source,
                "texture_source": tex_src,
                "distance_m": round(dist_ab, 1),
                "slope_deg_mean": round(float(slope_mean), 1),
                "scene_canopy_cover_pct": round(float(100.0 * np.mean(chm_5m_clean >= 2.0)), 1),
                "scene_chm_mean_m": round(float(np.mean(chm_5m_clean)), 2),
                "scene_chm_p50_nz_m": round(float(np.median(nz_c)), 2) if len(nz_c) else 0.0,
                "scene_chm_p90_nz_m": round(float(np.percentile(nz_c, 90)), 2) if len(nz_c) else 0.0,
                "corridor_max_m": round(float(np.percentile(nz_c, 95)), 1) if len(nz_c) else 12.0,
            }

            rcov = radar_meta.get("data_coverage", {})
            radar_n = int(rcov.get("n_flights_total_used", 0))
            terrain_tiers = [terrain_source]
            if radar_n > 0:
                terrain_tiers.append(f"3m雷达地形更新({radar_n}架次/{rcov.get('grid_covered_pct_w_ge_02', 0)}%)")

            scene_meta: Dict[str, Any] = {
                "scene_id": site_id,
                "site_id": site_id,
                "display_name": name or f"自选区域 ({lat_a:.4f}, {lon_a:.4f})",
                "county_name": county_name or "南平通用区域",
                "is_regional": True,
                "source": terrain_source,
                "terrain_tiers": terrain_tiers,
                "hd_dsm_used": hd_dsm_used,
                "radar_update": rcov,
                "road_summary": road_meta.get("road_coverage_summary", {}),
                "texture_source": tex_src,
                "z_origin": round(z_origin, 4),
                "x_min": float(x_min),
                "x_max": float(x_max),
                "y_min": float(y_min),
                "y_max": float(y_max),
                "nx": int(nx),
                "ny": int(ny),
                "dx": float(dx),
                "dy": float(dx),
                "z_span": round(z_span, 4),
                "pad_A": [float(pad_A[0]), float(pad_A[1]), float(pad_A[2])],
                "pad_B": [float(pad_B[0]), float(pad_B[1]), float(pad_B[2])],
                "distance_m": round(dist_ab, 2),
                "dz_m": round(dz_m, 2),
                "slope_deg_mean": round(float(slope_mean), 2),
                "slope_deg_max": round(float(slope_max), 2),
                "lon_lat_A": [round(lon_a, 6), round(lat_a, 6)],
                "lon_lat_B": [round(lon_b, 6), round(lat_b, 6)],
                "azimuth_deg": round(azimuth_deg, 3),
                "track_xy": [[0.0, 0.0], [round(dist_ab, 2), 0.0]],
                "z_grid_path": str(out_dir / "z_grid.npy"),
                "hfield_png_path": str(out_dir / "hfield.png"),
                "hfield_bin_path": str(out_dir / "hfield.bin"),
                "texture_path": str(out_dir / "texture.png"),
                "bamboo_plants_path": str(out_dir / "bamboo_plants.npy"),
                "terrain_xml_path": str(out_dir / "terrain.xml"),
                "chm_source": chm_source,
                "chm_grid_path": str(out_dir / "chm_grid.npy"),
                "chm_grid_1m_path": str(out_dir / "chm_grid_1m.npy"),
                "bamboo_mask_1m_path": str(out_dir / "bamboo_mask_1m.npy"),
                "bamboo_chm_plants_path": str(out_dir / "bamboo_chm_plants.npy"),
                "chm_1m_shape": [int(ny1), int(nx1)],
                "chm_1m_dx": 1.0,
                "chm_1m_dy": 1.0,
                "chm_stats": chm_stats,
                "vegetation_clump_count": int(xml_info.get("clump_count", len(plants))),
                "build_seconds": round(time.perf_counter() - t_start, 2),
            }
            if empirical_override:
                scene_meta["empirical_field_data"] = empirical_override

            # Rewrite temp paths in terrain.xml if any
            xml_p = tmp_dir / "terrain.xml"
            if xml_p.is_file():
                xt = xml_p.read_text(encoding="utf-8")
                if str(tmp_dir) in xt:
                    xml_p.write_text(xt.replace(str(tmp_dir), str(out_dir)), encoding="utf-8")

            (tmp_dir / "scene_meta.json").write_text(json.dumps(scene_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            (tmp_dir / ".done").write_text(site_id + "\n", encoding="utf-8")

            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)
            os.replace(tmp_dir, out_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        # Update universal registry manifest
        entry = {
            "site_id": site_id,
            "display_name": scene_meta["display_name"],
            "county_name": scene_meta["county_name"],
            "is_regional": True,
            "scene_dir": str(out_dir),
            "terrain_xml": str(out_dir / "terrain.xml"),
            "scene_meta_path": str(out_dir / "scene_meta.json"),
            "d_m": round(dist_ab, 1),
            "dh_m": round(dz_m, 1),
            "slope_far_deg": round(float(slope_mean), 1),
            "dem_slope_mean_deg": round(float(slope_mean), 1),
            "dem_slope_max_deg": round(float(slope_max), 1),
            "slope_bin": "山地大落差" if abs(dz_m) >= 120 else ("陡坡>25°" if slope_mean >= 25 else "中坡15-25°"),
            "elev_base_m": round(z_origin + zA, 1),
            "elev_far_m": round(z_origin + zB, 1),
            "pad_a_xy": [0.0, 0.0],
            "pad_b_xy": [round(dist_ab, 2), 0.0],
            "base_lon": round(lon_a, 6),
            "base_lat": round(lat_a, 6),
            "far_lon": round(lon_b, 6),
            "far_lat": round(lat_b, 6),
            "azimuth_deg": round(azimuth_deg, 2),
            "terrain_tiers": terrain_tiers,
            "chm_source": chm_source,
            "radar_flights_used": radar_n,
            "hd_dsm": hd_dsm_used["name"] if hd_dsm_used else None,
            "n_real_flights": int((empirical_override or {}).get("n_sorties", road_meta.get("flight_endpoints_in_box", {}).get("lifting_db", 0))),
        }
        _upsert_universal_manifest(entry)

        los = analyze_corridor_los_and_relay(out_dir, pad_a_xy, pad_b_xy)
        return {
            "ok": True,
            "cached": False,
            "site_id": site_id,
            "scene_dir": str(out_dir),
            "scene_meta": scene_meta,
            "road_hist_summary": road_meta.get("road_coverage_summary", {}),
            "radar_update": rcov,
            "los": los,
            "build_seconds": round(time.perf_counter() - t_start, 2),
        }


def get_dikou_township_overview() -> Dict[str, Any]:
    """Return official Dikou Township boundary, villages, historical lifting hotspots, and Gangxi real stats."""
    global _DIKOU_OVERVIEW_CACHE
    with _CACHE_LOCK:
        if _DIKOU_OVERVIEW_CACHE is not None:
            return _DIKOU_OVERVIEW_CACHE

        dikou_geom = None
        dikou_shape = None
        area_km2 = 372.54
        bounds = [118.3125, 26.6486, 118.6146, 26.8458]
        if JIANOU_TOWNSHIPS_GJ.is_file():
            gj = json.loads(JIANOU_TOWNSHIPS_GJ.read_text(encoding="utf-8"))
            for feat in gj.get("features", []):
                if "迪口" in json.dumps(feat.get("properties", {}), ensure_ascii=False):
                    dikou_geom = feat["geometry"]
                    from shapely.geometry import shape
                    from pyproj import Geod
                    dikou_shape = shape(dikou_geom)
                    bounds = [round(v, 6) for v in dikou_shape.bounds]
                    area_m2, _ = Geod(ellps="WGS84").geometry_area_perimeter(dikou_shape)
                    area_km2 = round(abs(area_m2) / 1e6, 2)
                    break

        lift_ep, all_ep = _load_endpoints()
        sub_lift = lift_ep[lift_ep["lon"].between(bounds[0], bounds[2]) & lift_ep["lat"].between(bounds[1], bounds[3])]
        sub_all = all_ep[all_ep["lon"].between(bounds[0], bounds[2]) & all_ep["lat"].between(bounds[1], bounds[3])]
        sub_bbox = pd.concat([sub_lift[["lon", "lat"]], sub_all[["lon", "lat"]]], ignore_index=True) if (len(sub_lift) or len(sub_all)) else pd.DataFrame(columns=["lon", "lat"])
        # Classify strictly inside official township polygon vs outer bbox buffer!
        n_inner_endpoints = 0
        n_bbox_endpoints = int(len(sub_bbox))
        hotspots = []
        if len(sub_bbox) > 0:
            if dikou_shape is not None:
                from shapely.geometry import Point
                from shapely.prepared import prep
                p_dk = prep(dikou_shape)
                in_poly = [bool(p_dk.contains(Point(float(lo), float(la)))) for lo, la in zip(sub_bbox["lon"], sub_bbox["lat"])]
                sub_inner = sub_bbox[in_poly]
            else:
                sub_inner = sub_bbox
            n_inner_endpoints = int(len(sub_inner))
            if len(sub_inner) > 0:
                grid_k = sub_inner["lon"].round(3).astype(str) + "," + sub_inner["lat"].round(3).astype(str)
                vc = grid_k.value_counts().head(40)
                for k, cnt in vc.items():
                    lo, la = map(float, k.split(","))
                    hotspots.append({"lon": lo, "lat": la, "count": int(cnt), "source": "hist_lifting_db", "scope": "township_inner"})
        # Always include Wu Quanbei real Gangxi lifting hotspot (45 sorties) & Dikou 10Hz radar site
        hotspots.insert(0, {"lon": 118.602247, "lat": 26.768644, "count": 45, "source": "wuquanbei_202612", "scope": "township_inner", "label": "岗溪·蟹龙岗(45趟)"})
        hotspots.append({"lon": 118.445778, "lat": 26.676754, "count": 2, "source": "radar_10hz_db", "scope": "township_inner", "label": "迪口10Hz雷达点"})

        presets = [
            {
                "site_id": "DIKOU_XIELONGGANG",
                "name": "★ 迪口镇·岗溪蟹龙岗（明日现场）",
                "desc": "吴泉备 T100S 实飞45架次 · 806m跨距/+230m落差 · COP30+Meta 1m CHM+2025 z17土路",
                "lon_a": 118.602247, "lat_a": 26.768644,
                "lon_b": 118.610132, "lat_b": 26.770337,
                "county": "建瓯市迪口镇",
            },
            {
                "site_id": "DIKOU_RADAR_WEST",
                "name": "迪口镇·实飞10Hz雷达点位（飞过区3m地形更新）",
                "desc": "库内真实10Hz雷达实测(2架次/2018帧入模) · 自动融合elev_v24 3m雷达曲面+2025土路",
                "lon_a": 118.445778, "lat_a": 26.676754,
                "lon_b": None, "lat_b": None,
                "county": "建瓯市迪口镇",
            },
            {
                "site_id": "DONGYOU_FEIMA_HD",
                "name": "建瓯·东游高清2.1m飞马DSM示范区",
                "desc": "自动融合2.1m无人机高清DSM + 2025 z17土路硬化路",
                "lon_a": 118.6250, "lat_a": 27.1620,
                "lon_b": 118.6285, "lat_b": 27.1640,
                "county": "建瓯市东游镇",
            },
            {
                "site_id": "NANPING_RADAR_1037",
                "name": "南平·高频飞过区3m雷达地形更新示范(入模33趟)",
                "desc": "区域10Hz雷达库991趟/本场入模33趟(17.3万帧) · elev_v24贝叶斯3m表面更新",
                "lon_a": 117.556458, "lat_a": 27.464191,
                "lon_b": None, "lat_b": None,
                "county": "南平市实飞高密区",
            },
        ]

        res = {
            "township": "建瓯市迪口镇",
            "code": "350783104000",
            "bounds": bounds,
            "area_km2": area_km2,
            "geometry": dikou_geom,
            "n_hist_lifting_endpoints": n_inner_endpoints,
            "n_hist_lifting_endpoints_bbox": n_bbox_endpoints,
            "lifting_hotspots": hotspots,
            "presets": presets,
            "coverage_bounds": {"lon_min": 116.0, "lon_max": 120.0, "lat_min": 26.0, "lat_max": 29.0, "label": "南平10县市全境(30m COP30 DEM + 2025 z17 硬化路/土路+路宽 + Meta 1m CHM + 2.6万趟10Hz雷达库)"},
        }
        _DIKOU_OVERVIEW_CACHE = res
        return res
