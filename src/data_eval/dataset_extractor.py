"""Empirical trajectory extractor and 100-route benchmark dataset builder.

Extracts valid T100/T100S bamboo lifting routes inside the Pingshan FABDEM
bounding box from joined_unique_r.parquet, tracks.sqlite, and FABDEM_pingshan.tif,
and produces a stratified 100-route benchmark dataset always including the
7 cases.json reference routes and case80505 (R8445866782).
"""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import map_coordinates

PARQUET_PATH = "/data/sc_diaoyun_23acct_20261102/trajectory/joined_unique_r.parquet"
MODEL_MAP_PATH = "/data/sc_diaoyun_23acct_20261102/trajectory/table_机型对照_52机身码.csv"
SQLITE_PATH = "/data/bamboo_econ_20261103/haotian_site/tracks.sqlite"
CASES_PATH = "/data/bamboo_econ_20261103/haotian_site/public/data/cases.json"
DEM_PATH = "/data/bamboo_econ_20261103/haotian_site/rasters/FABDEM_pingshan.tif"
CASE80505_R = "R8445866782"

PINGSHAN_BBOX = (103.80, 28.32, 104.58, 28.97)  # (lon_min, lat_min, lon_max, lat_max)
SLOPE_BINS = ("0-10", "10-25", ">25")
DIST_BINS = ("<150", "150-350", ">350")

R_EARTH_M = 6371000.0
WB_INTERCEPT_S = 74.6
WB_CRUISE_MS = 11.98
BATTERY_USABLE_KWH = 1.9188
EMPIRICAL_P_EFF_KW = 11.0
MEDIAN_KG_PER_LAP = 70.4


def haversine_m(
    lon1: np.ndarray | float,
    lat1: np.ndarray | float,
    lon2: np.ndarray | float,
    lat2: np.ndarray | float,
) -> np.ndarray | float:
    """Compute geodesic surface distance in meters between WGS84 lon/lat pairs."""
    scalar = np.ndim(lon1) == 0 and np.ndim(lat1) == 0 and np.ndim(lon2) == 0 and np.ndim(lat2) == 0
    lo1 = np.radians(np.asarray(lon1, dtype=np.float64))
    la1 = np.radians(np.asarray(lat1, dtype=np.float64))
    lo2 = np.radians(np.asarray(lon2, dtype=np.float64))
    la2 = np.radians(np.asarray(lat2, dtype=np.float64))
    dlat = la2 - la1
    dlon = lo2 - lo1
    a = np.sin(dlat * 0.5) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon * 0.5) ** 2
    d = 2.0 * R_EARTH_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(d) if scalar else d


def _parse_main_polyline(blob: bytes) -> Optional[np.ndarray]:
    """Decompress tracks.sqlite geometry blob and return the longest (N, 2) polyline."""
    parts = json.loads(zlib.decompress(blob))
    best: Optional[np.ndarray] = None
    for part in parts:
        try:
            arr = np.asarray(part, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                if best is None or len(arr) > len(best):
                    best = arr[:, :2]
                continue
        except (ValueError, TypeError):
            pass
        if isinstance(part, list):
            for sub in part:
                try:
                    arr = np.asarray(sub, dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                        if best is None or len(arr) > len(best):
                            best = arr[:, :2]
                except (ValueError, TypeError):
                    continue
    return best


def verify_tracks_from_sqlite(
    df: pd.DataFrame,
    sqlite_path: str = SQLITE_PATH,
) -> pd.DataFrame:
    """Verify sampled routes against tracks.sqlite geometry blobs.

    Extracts polyline point count, track start-to-farthest anchor pair, and
    endpoint consistency distance against Alon/Alat/Blon/Blat.
    """
    out = df.copy()
    r_list = [str(r) for r in out["R"].tolist() if str(r).startswith("R")]
    geom_info: Dict[str, Tuple[int, float, float, float, float]] = {}

    if r_list and Path(sqlite_path).exists():
        conn = sqlite3.connect(sqlite_path)
        try:
            chunk = 500
            for i in range(0, len(r_list), chunk):
                sub_rs = r_list[i : i + chunk]
                placeholders = ",".join(["?"] * len(sub_rs))
                sql = (
                    "SELECT records.r, geometry.data "
                    "FROM records JOIN geometry USING(hash) "
                    f"WHERE records.r IN ({placeholders})"
                )
                for r_id, blob in conn.execute(sql, sub_rs):
                    pts = _parse_main_polyline(blob)
                    if pts is None or len(pts) < 2:
                        continue
                    p0 = pts[0]
                    d_far = haversine_m(pts[:, 0], pts[:, 1], p0[0], p0[1])
                    p1 = pts[int(np.argmax(d_far))]
                    geom_info[str(r_id)] = (
                        int(len(pts)),
                        float(p0[0]),
                        float(p0[1]),
                        float(p1[0]),
                        float(p1[1]),
                    )
        finally:
            conn.close()

    n_pts_col: List[int] = []
    err_col: List[float] = []
    ver_col: List[bool] = []
    for row in out.itertuples(index=False):
        r_id = str(row.R)
        info = geom_info.get(r_id)
        if info is None:
            n_pts_col.append(0)
            err_col.append(0.0)
            ver_col.append(False)
            continue
        n_pts, p0_lo, p0_la, p1_lo, p1_la = info
        e_fwd = max(
            haversine_m(row.lonA, row.latA, p0_lo, p0_la),
            haversine_m(row.lonB, row.latB, p1_lo, p1_la),
        )
        e_rev = max(
            haversine_m(row.lonA, row.latA, p1_lo, p1_la),
            haversine_m(row.lonB, row.latB, p0_lo, p0_la),
        )
        err_m = float(min(e_fwd, e_rev))
        n_pts_col.append(n_pts)
        err_col.append(round(err_m, 2))
        ver_col.append(True)

    out["track_n_points"] = n_pts_col
    out["track_endpoint_err_m"] = err_col
    out["track_verified"] = ver_col
    return out


def sample_dem_profiles(
    dem_path: str,
    lonA: np.ndarray,
    latA: np.ndarray,
    lonB: np.ndarray,
    latB: np.ndarray,
    n_samples: int = 41,
) -> Dict[str, np.ndarray]:
    """Sample FABDEM elevations and terrain slope profiles along A-B lines.

    Uses bilinear interpolation on FABDEM_pingshan.tif and evaluates profile
    slopes at ~30 m DEM-native spacing to avoid nearest-pixel stair-stepping.
    """
    lonA = np.asarray(lonA, dtype=np.float64)
    latA = np.asarray(latA, dtype=np.float64)
    lonB = np.asarray(lonB, dtype=np.float64)
    latB = np.asarray(latB, dtype=np.float64)
    n = len(lonA)

    d_m = haversine_m(lonA, latA, lonB, latB)

    with rasterio.open(dem_path) as ds:
        Z = ds.read(1).astype(np.float64)
        if ds.nodata is not None:
            Z = np.where(Z == ds.nodata, np.nan, Z)
        T = ds.transform
        H, W = Z.shape

        ts = np.linspace(0.0, 1.0, n_samples)[None, :]
        lons = lonA[:, None] * (1.0 - ts) + lonB[:, None] * ts
        lats = latA[:, None] * (1.0 - ts) + latB[:, None] * ts

        cols_f = np.clip((lons - T.c) / T.a - 0.5, 0.0, W - 1.0001)
        rows_f = np.clip((lats - T.f) / T.e - 0.5, 0.0, H - 1.0001)
        z_prof = map_coordinates(
            Z, [rows_f.ravel(), cols_f.ravel()], order=1, mode="nearest"
        ).reshape(n, n_samples)

    zA = z_prof[:, 0]
    zB = z_prof[:, -1]
    dz_m = zA - zB
    line_slope_deg = np.degrees(np.arctan2(np.abs(dz_m), np.maximum(d_m, 1e-6)))

    slope_mean = np.empty(n, dtype=np.float64)
    slope_max = np.empty(n, dtype=np.float64)
    base_idx = np.arange(n_samples, dtype=np.float64)

    for i in range(n):
        dm = float(d_m[i])
        n_steps = max(2, int(round(dm / 30.0)))
        sample_idx = np.linspace(0.0, float(n_samples - 1), n_steps + 1)
        zi = np.interp(sample_idx, base_idx, z_prof[i])
        ds_step = max(dm / n_steps, 1.0)
        seg_slopes = np.degrees(np.arctan2(np.abs(np.diff(zi)), ds_step))
        slope_mean[i] = float(np.mean(seg_slopes))
        slope_max[i] = float(np.max(seg_slopes))

    return {
        "d_m": d_m,
        "zA": zA,
        "zB": zB,
        "dz_m": dz_m,
        "line_slope_deg": line_slope_deg,
        "slope_deg_mean": slope_mean,
        "slope_deg_max": slope_max,
    }


def assign_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Assign slope_bin (0-10, 10-25, >25) and dist_bin (<150, 150-350, >350)."""
    out = df.copy()
    out["slope_bin"] = pd.cut(
        out["slope_deg_mean"],
        bins=[-1e-6, 10.0, 25.0, 90.0],
        labels=list(SLOPE_BINS),
        right=True,
    ).astype(str)
    out["dist_bin"] = pd.cut(
        out["d_m"],
        bins=[0.0, 150.0, 350.0, 1e9],
        labels=list(DIST_BINS),
        right=False,
    ).astype(str)
    return out


def _is_t100_series(df: pd.DataFrame) -> pd.Series:
    """Identify T100/T100S records using the 52-SN mapping table and serial prefixes."""
    sn = df["机身码"].astype(str)
    by_map = (
        df["机型"].isin(["T100", "T100S"])
        if "机型" in df.columns
        else pd.Series(False, index=df.index)
    )
    by_prefix = sn.str.startswith(("8SHCN", "AABXN", "AABXP"))
    by_name = df["植保机名称"].astype(str).str.upper().str.contains("T100", na=False)
    return by_map | by_prefix | by_name


def extract_pingshan_routes(
    parquet_path: str = PARQUET_PATH,
    model_map_path: str = MODEL_MAP_PATH,
    sqlite_path: str = SQLITE_PATH,
    dem_path: str = DEM_PATH,
    bbox: Tuple[float, float, float, float] = PINGSHAN_BBOX,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Filter valid T100/T100S bamboo lifting routes inside FABDEM_pingshan.tif."""
    stats: Dict[str, Any] = {}
    df = pd.read_parquet(parquet_path)
    stats["total_parquet_rows"] = int(len(df))

    if Path(model_map_path).exists():
        mp = pd.read_csv(model_map_path)[["机身码", "机型"]].drop_duplicates("机身码")
        df = df.merge(mp, on="机身码", how="left")
    else:
        df["机型"] = ""

    # 1. Lifting mode and T100/T100S filter
    df = df[df["mode"] == "吊运"].copy()
    stats["lifting_mode_rows"] = int(len(df))

    df = df[_is_t100_series(df)].copy()
    df["aircraft_model"] = np.where(
        df["机型"].isin(["T100", "T100S"]),
        df["机型"],
        np.where(df["机身码"].astype(str).str.startswith("8SHCN"), "T100", "T100S"),
    )
    stats["t100_t100s_rows"] = int(len(df))

    # 2. Bounding box & DEM extent filter
    with rasterio.open(dem_path) as ds:
        b = ds.bounds
    lon_lo = max(bbox[0], float(b.left))
    lon_hi = min(bbox[2], float(b.right))
    lat_lo = max(bbox[1], float(b.bottom))
    lat_hi = min(bbox[3], float(b.top))

    coord_ok = (
        df["coordinate_valid"].astype(bool)
        & np.isfinite(df["Alon"]) & np.isfinite(df["Alat"])
        & np.isfinite(df["Blon"]) & np.isfinite(df["Blat"])
        & df["Alon"].between(lon_lo, lon_hi) & df["Alat"].between(lat_lo, lat_hi)
        & df["Blon"].between(lon_lo, lon_hi) & df["Blat"].between(lat_lo, lat_hi)
    )
    df = df[coord_ok].copy()
    stats["in_pingshan_bbox_rows"] = int(len(df))

    # 3. Per-lap duration and payload handling (per-R ledger totals / api_delivery_work_lap)
    laps = pd.to_numeric(df["api_delivery_work_lap"], errors="coerce").fillna(0).astype(int)
    dur_s = pd.to_numeric(df["dur_s"], errors="coerce").fillna(0.0)
    kg_tot = pd.to_numeric(df["kg"], errors="coerce").fillna(0.0)

    df = df[(laps > 0) & (dur_s > 0.0) & (kg_tot > 0.0)].copy()
    df["laps"] = laps.loc[df.index].values
    df["dur_s_total"] = dur_s.loc[df.index].values.astype(np.float64)
    df["kg_total"] = kg_tot.loc[df.index].values.astype(np.float64)
    df["t_obs_s"] = df["dur_s_total"] / df["laps"]
    df["kg_obs"] = df["kg_total"] / df["laps"]
    stats["positive_laps_rows"] = int(len(df))

    # 4. Duration, distance, and realistic per-lap payload filter
    df["d_m_geo"] = haversine_m(
        df["Alon"].values, df["Alat"].values, df["Blon"].values, df["Blat"].values
    )
    valid_ops = (
        df["t_obs_s"].between(40.0, 600.0)
        & df["d_m_geo"].between(50.0, 800.0)
        & df["kg_obs"].between(20.0, 120.0)
    )
    df = df[valid_ops].copy()
    stats["valid_duration_dist_kg_rows"] = int(len(df))

    # 5. Cross-check presence in tracks.sqlite
    conn = sqlite3.connect(sqlite_path)
    try:
        sqlite_rs = {r[0] for r in conn.execute("SELECT r FROM records").fetchall()}
    finally:
        conn.close()
    df = df[df["R"].astype(str).isin(sqlite_rs)].copy()
    stats["tracks_sqlite_matched_rows"] = int(len(df))

    # 6. Elevation & slope profiles from FABDEM_pingshan.tif
    prof = sample_dem_profiles(
        dem_path,
        df["Alon"].values,
        df["Alat"].values,
        df["Blon"].values,
        df["Blat"].values,
    )
    out = pd.DataFrame(
        {
            "scene_id": "route_" + df["R"].astype(str),
            "R": df["R"].astype(str).values,
            "source_tag": np.where(df["R"].astype(str) == CASE80505_R, "case80505", "empirical"),
            "is_empirical": True,
            "aircraft_model": df["aircraft_model"].astype(str).values,
            "lonA": df["Alon"].astype(np.float64).values,
            "latA": df["Alat"].astype(np.float64).values,
            "lonB": df["Blon"].astype(np.float64).values,
            "latB": df["Blat"].astype(np.float64).values,
            "zA": prof["zA"],
            "zB": prof["zB"],
            "dz_m": prof["dz_m"],
            "d_m": prof["d_m"],
            "slope_deg_mean": prof["slope_deg_mean"],
            "slope_deg_max": prof["slope_deg_max"],
            "line_slope_deg": prof["line_slope_deg"],
            "t_obs_s": df["t_obs_s"].astype(np.float64).values,
            "kg_obs": df["kg_obs"].astype(np.float64).values,
            "dur_s_total": df["dur_s_total"].astype(np.float64).values,
            "kg_total": df["kg_total"].astype(np.float64).values,
            "laps": df["laps"].astype(int).values,
            "site": df["site"].fillna("Pingshan").astype(str).values,
            "account": df["account"].astype(str).values,
            "dem_path": dem_path,
        }
    )
    out["t_whitebox_v2_s"] = WB_INTERCEPT_S + 2.0 * out["d_m"] / WB_CRUISE_MS
    out["laps_per_battery_whitebox_v2"] = (
        BATTERY_USABLE_KWH / (EMPIRICAL_P_EFF_KW * out["t_whitebox_v2_s"] / 3600.0)
    )
    out = assign_bins(out)

    ct = pd.crosstab(out["slope_bin"], out["dist_bin"]).reindex(
        index=list(SLOPE_BINS), columns=list(DIST_BINS), fill_value=0
    )
    stats["full_bin_counts"] = {
        str(sb): {str(db): int(ct.loc[sb, db]) for db in DIST_BINS}
        for sb in SLOPE_BINS
    }
    stats["dem_bounds"] = [lon_lo, lat_lo, lon_hi, lat_hi]
    return out.reset_index(drop=True), stats


def _load_anchor_cases(
    cases_path: str,
    dem_path: str,
    filtered_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build standardized route records for the 7 cases.json routes + case80505."""
    rows: List[Dict[str, Any]] = []

    c805 = filtered_df[filtered_df["R"] == CASE80505_R]
    if len(c805) == 0:
        raise RuntimeError(f"Expected anchor {CASE80505_R} (case80505) not found in filtered routes")
    c805_row = c805.iloc[0].to_dict()
    c805_row["scene_id"] = "case80505"
    c805_row["source_tag"] = "case80505"
    rows.append(c805_row)

    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    lonA = np.array([c["start"][0] for c in cases], dtype=np.float64)
    latA = np.array([c["start"][1] for c in cases], dtype=np.float64)
    lonB = np.array([c["end"][0] for c in cases], dtype=np.float64)
    latB = np.array([c["end"][1] for c in cases], dtype=np.float64)
    prof = sample_dem_profiles(dem_path, lonA, latA, lonB, latB)

    for i, c in enumerate(cases):
        dm = float(prof["d_m"][i])
        t_wb = WB_INTERCEPT_S + 2.0 * dm / WB_CRUISE_MS
        laps_wb = BATTERY_USABLE_KWH / (EMPIRICAL_P_EFF_KW * t_wb / 3600.0)
        cid = c["id"]
        rows.append(
            {
                "scene_id": f"case_{cid}",
                "R": f"cases_{cid}",
                "source_tag": "cases_json",
                "is_empirical": False,
                "aircraft_model": "T100S",
                "lonA": float(lonA[i]),
                "latA": float(latA[i]),
                "lonB": float(lonB[i]),
                "latB": float(latB[i]),
                "zA": float(prof["zA"][i]),
                "zB": float(prof["zB"][i]),
                "dz_m": float(prof["dz_m"][i]),
                "d_m": dm,
                "slope_deg_mean": float(prof["slope_deg_mean"][i]),
                "slope_deg_max": float(prof["slope_deg_max"][i]),
                "line_slope_deg": float(prof["line_slope_deg"][i]),
                "t_obs_s": float(t_wb),
                "kg_obs": MEDIAN_KG_PER_LAP,
                "dur_s_total": float(t_wb),
                "kg_total": MEDIAN_KG_PER_LAP,
                "laps": 1,
                "site": str(cid),
                "account": "reference_case",
                "dem_path": dem_path,
                "t_whitebox_v2_s": float(t_wb),
                "laps_per_battery_whitebox_v2": float(laps_wb),
            }
        )

    return assign_bins(pd.DataFrame(rows))


def _allocate_stratified_quotas(
    anchor_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    n_total: int = 100,
) -> Dict[Tuple[str, str], int]:
    """Compute per-stratum empirical sample counts to reach balanced total n_total."""
    strata = [(sb, db) for sb in SLOPE_BINS for db in DIST_BINS]
    anchor_counts = {
        k: int(((anchor_df["slope_bin"] == k[0]) & (anchor_df["dist_bin"] == k[1])).sum())
        for k in strata
    }
    avail_counts = {
        k: int(((pool_df["slope_bin"] == k[0]) & (pool_df["dist_bin"] == k[1])).sum())
        for k in strata
    }

    target_total = {k: anchor_counts[k] for k in strata}
    remaining = n_total - len(anchor_df)
    if remaining < 0:
        raise ValueError(f"Anchors ({len(anchor_df)}) exceed requested total ({n_total})")

    while remaining > 0:
        candidates = [
            k for k in strata
            if (target_total[k] - anchor_counts[k]) < avail_counts[k]
        ]
        if not candidates:
            raise RuntimeError("Insufficient routes across strata to reach n_total")
        best_k = min(candidates, key=lambda k: (target_total[k], -avail_counts[k]))
        target_total[best_k] += 1
        remaining -= 1

    return {k: target_total[k] - anchor_counts[k] for k in strata}


def build_benchmark_100_routes(
    filtered_df: Optional[pd.DataFrame] = None,
    extraction_stats: Optional[Dict[str, Any]] = None,
    cases_path: str = CASES_PATH,
    sqlite_path: str = SQLITE_PATH,
    dem_path: str = DEM_PATH,
    n_total: int = 100,
    seed: int = 42,
    output_dir: str = "/data/bamboo_mujoco_sim/outputs",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build stratified 100-route benchmark dataset and write parquet/json outputs."""
    if filtered_df is None:
        filtered_df, extraction_stats = extract_pingshan_routes(
            sqlite_path=sqlite_path,
            dem_path=dem_path,
        )
    elif extraction_stats is None:
        extraction_stats = {"full_routes_count": int(len(filtered_df))}

    anchor_df = _load_anchor_cases(cases_path, dem_path, filtered_df)
    pool_df = filtered_df[filtered_df["R"] != CASE80505_R].copy()

    quotas = _allocate_stratified_quotas(anchor_df, pool_df, n_total=n_total)
    rng = np.random.default_rng(seed)

    sampled_parts = [anchor_df]
    for (sb, db), q in quotas.items():
        if q <= 0:
            continue
        cell_df = pool_df[(pool_df["slope_bin"] == sb) & (pool_df["dist_bin"] == db)]
        idx = rng.choice(cell_df.index.values, size=q, replace=False)
        sampled_parts.append(cell_df.loc[idx])

    bench = pd.concat(sampled_parts, ignore_index=True)
    bench = verify_tracks_from_sqlite(bench, sqlite_path=sqlite_path)

    if len(bench) != n_total:
        raise AssertionError(f"Expected {n_total} benchmark routes, got {len(bench)}")
    if bench.isna().any().any():
        bad_cols = bench.columns[bench.isna().any()].tolist()
        raise AssertionError(f"NaN values detected in benchmark columns: {bad_cols}")

    with rasterio.open(dem_path) as ds:
        b = ds.bounds
    in_dem = (
        bench["lonA"].between(b.left, b.right)
        & bench["lonB"].between(b.left, b.right)
        & bench["latA"].between(b.bottom, b.top)
        & bench["latB"].between(b.bottom, b.top)
    )
    if not bool(in_dem.all()):
        raise AssertionError("Benchmark coordinates exceed FABDEM_pingshan.tif bounds")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_file = out_dir / "benchmark_100_routes.parquet"
    json_file = out_dir / "benchmark_100_routes.json"
    stats_file = out_dir / "benchmark_extraction_stats.json"

    bench.to_parquet(pq_file, index=False)
    bench.to_json(json_file, orient="records", indent=2, force_ascii=False)

    bench_ct = pd.crosstab(bench["slope_bin"], bench["dist_bin"]).reindex(
        index=list(SLOPE_BINS), columns=list(DIST_BINS), fill_value=0
    )
    summary = {
        **extraction_stats,
        "benchmark_n_routes": int(len(bench)),
        "benchmark_empirical_routes": int(bench["is_empirical"].sum()),
        "benchmark_cases_json_routes": int((bench["source_tag"] == "cases_json").sum()),
        "benchmark_case80505_included": bool((bench["source_tag"] == "case80505").any()),
        "benchmark_tracks_verified_empirical": int(bench.loc[bench["is_empirical"], "track_verified"].sum()),
        "benchmark_bin_counts": {
            str(sb): {str(db): int(bench_ct.loc[sb, db]) for db in DIST_BINS}
            for sb in SLOPE_BINS
        },
        "columns": list(bench.columns),
        "parquet_path": str(pq_file),
        "json_path": str(json_file),
    }
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return bench, summary


if __name__ == "__main__":
    routes_all, ext_stats = extract_pingshan_routes()
    bench_df, bench_summary = build_benchmark_100_routes(routes_all, ext_stats)
    print(json.dumps(bench_summary, ensure_ascii=False, indent=2))
