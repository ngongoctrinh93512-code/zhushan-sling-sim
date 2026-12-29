#!/usr/bin/env python3
"""Build Cop30-anchored ground and 3m empirical radar surface assets for all 20 scenes.

Purely additive: writes only 4 new files per scene directory plus the summary JSON.
Uses CPU only, atomic .tmp -> os.replace writes, exact DJI mmWave radar cleaning rules,
and zero-leakage per-scene chronological 70/30 holdout CV.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import hashlib
import json
import math
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from pyproj import CRS, Transformer
from scipy.ndimage import gaussian_filter, map_coordinates

VERSION = "elev_v24_20261226"
SIGMA_CELLS = 1.0
KAPPA_FLIGHTS = 2.0
COP30_PATHS = [
    "/data/bamboo_econ_20261103/dem/Cop30_N28_00_E103_00.tif",
    "/data/bamboo_econ_20261103/dem/Cop30_N28_00_E104_00.tif",
    "/data/bamboo_econ_20261103/dem/Cop30_N29_00_E103_00.tif",
    "/data/bamboo_econ_20261103/dem/Cop30_N29_00_E104_00.tif",
]
FABDEM_PATH = "/data/bamboo_econ_20261103/dem/FABDEM_pingshan.tif"
SC20_PARQUET = "/data/dji_agras_db_20261219/downward_radar_agl/scenes20_10hz_radar_agl.parquet"
LIFT_INDEX_PARQUET = "/data/dji_agras_db_20261219/downward_radar_agl/lift_radar_agl_index.parquet"
FLIGHTS_INDEX_PARQUET = "/data/dji_agras_db_20261219/tables/flights_index.parquet"
LIFT_TRAJ_GLOB = "/data/dji_agras_db_20261219/tables/trajectories_lift/part_*.parquet"

PROTECTED_NAMES = [
    "z_grid.npy",
    "hfield.bin",
    "chm_grid_1m.npy",
    "chm_grid.npy",
    "terrain.xml",
    "scene_meta.json",
]
OUT_NAMES = [
    "cop30_z_grid.npy",
    "radar_offset_3m.npy",
    "radar_weight_3m.npy",
    "radar_surface_meta.json",
]

_T0 = time.time()


def log(msg: str):
    print(f"[{time.time() - _T0:6.1f}s] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected(scenes_root: Path) -> dict:
    out = {}
    sids = sorted(p.name for p in scenes_root.iterdir() if p.is_dir() and (p / "scene_meta.json").exists())
    for sid in sids:
        for name in PROTECTED_NAMES:
            p = scenes_root / sid / name
            st = p.stat()
            out[f"{sid}/{name}"] = {"size": st.st_size, "sha256": sha256_file(p)}
    mp = scenes_root / "manifest_20sites.json"
    st = mp.stat()
    out["manifest_20sites.json"] = {"size": st.st_size, "sha256": sha256_file(mp)}
    return out


def atomic_write_npy(path: Path, arr: np.ndarray, expected_shape: tuple, lo=None, hi=None):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr.astype(np.float32, copy=False))
    check = np.load(tmp)
    if check.shape != expected_shape or check.dtype != np.float32 or not np.isfinite(check).all():
        raise RuntimeError(f"Validation failed for {tmp}: shape={check.shape}, dtype={check.dtype}")
    if lo is not None and float(check.min()) < lo:
        raise RuntimeError(f"Range low failed for {tmp}: {check.min()} < {lo}")
    if hi is not None and float(check.max()) > hi:
        raise RuntimeError(f"Range high failed for {tmp}: {check.max()} > {hi}")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: dict):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    with open(tmp, "r", encoding="utf-8") as f:
        json.load(f)
    os.replace(tmp, path)


def bilinear_grid(grid: np.ndarray, x_min: float, y_min: float, dx: float, dy: float, x, y):
    ny, nx = grid.shape
    return map_coordinates(
        np.asarray(grid, dtype=np.float64),
        [(np.asarray(y, dtype=np.float64) - y_min) / dy, (np.asarray(x, dtype=np.float64) - x_min) / dx],
        order=1,
        mode="nearest",
        prefilter=False,
    )


# ---------------------------------------------------------------------------
# DEM loading and pixel-center (-0.5) bilinear sampling (matches official DB build)
# ---------------------------------------------------------------------------
_DEM_ARRAYS = None  # list of (name, left, bottom, right, top, x0, dx, y0, dy, arr)


def load_dem_arrays():
    specs = [("FABDEM_pingshan", FABDEM_PATH)] + [(f"Cop30_{i}", p) for i, p in enumerate(COP30_PATHS)]
    out = []
    for name, path in specs:
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            b = src.bounds
            tf = src.transform
            out.append((name, b.left, b.bottom, b.right, b.top, tf.c, tf.a, tf.f, tf.e, arr))
    return out


def sample_dem_list(dems, lons, lats, names_filter=None):
    out = np.full(len(lons), np.nan, dtype=np.float32)
    valid = np.isfinite(lons) & np.isfinite(lats) & (lats > 10.0) & (lons > 70.0)
    if not valid.any():
        return out
    for item in dems:
        name, left, bottom, right, top, x0, dx, y0, dy, arr = item
        if names_filter is not None and name not in names_filter:
            continue
        need = valid & np.isnan(out) & (lons >= left - 0.001) & (lons <= right + 0.001) & (lats >= bottom - 0.001) & (lats <= top + 0.001)
        if not need.any():
            continue
        col = (lons[need] - x0) / dx - 0.5
        row = (lats[need] - y0) / dy - 0.5
        H, W = arr.shape
        c0 = np.floor(col).astype(np.int64)
        r0 = np.floor(row).astype(np.int64)
        c0c = np.clip(c0, 0, W - 2)
        r0c = np.clip(r0, 0, H - 2)
        fc = col - c0c
        fr = row - r0c
        inside = (c0 >= 0) & (c0 < W - 1) & (r0 >= 0) & (r0 < H - 1)
        fc = np.where(inside, fc, np.clip(fc, 0.0, 1.0))
        fr = np.where(inside, fr, np.clip(fr, 0.0, 1.0))
        val = (1 - fr) * ((1 - fc) * arr[r0c, c0c] + fc * arr[r0c, c0c + 1]) + fr * (
            (1 - fc) * arr[r0c + 1, c0c] + fc * arr[r0c + 1, c0c + 1]
        )
        idx = np.where(need)[0]
        out[idx] = val.astype(np.float32)
    return out


def sample_dem_bilinear_exact(lons, lats):
    """Exact port of official classify DEM sampler (FABDEM priority, then Cop30)."""
    return sample_dem_list(_DEM_ARRAYS, lons, lats)


# ---------------------------------------------------------------------------
# Exact radar cleaning logic ported from /tmp/build_downward_radar_agl_16.py
# ---------------------------------------------------------------------------
def classify_and_clean_flight_arrays(lat, lon, rh, ra, vxy, vup):
    n = len(rh)
    dem_gnd = sample_dem_bilinear_exact(lon, lat)
    gnd_valid = np.isfinite(dem_gnd) & np.isfinite(rh)
    t0_mask = gnd_valid & (np.abs(rh) < 5.0)
    if t0_mask.any():
        k0 = int(np.where(t0_mask)[0][0])
        dem_t0 = float(dem_gnd[k0])
        rh_t0 = float(rh[k0])
        true_agl = (dem_t0 + (rh - rh_t0)) - dem_gnd
        clean_takeoff = True
    elif gnd_valid.any():
        k0 = int(np.where(gnd_valid)[0][0])
        rh_t0 = float(rh[k0])
        true_agl = np.full(n, np.nan, dtype=np.float32)
        clean_takeoff = False
    else:
        k0 = 0
        rh_t0 = float(rh[0]) if len(rh) else np.nan
        true_agl = np.full(n, np.nan, dtype=np.float32)
        clean_takeoff = False

    flag = np.zeros(n, dtype=np.int8)
    invalid = (~np.isfinite(ra)) | (~np.isfinite(rh)) | (ra < -5.0)
    flag[invalid] = 6

    valid = ~invalid
    diff_rh = np.abs(ra - rh)
    eq_rh_all = float(np.mean(diff_rh[valid] < 0.25)) if valid.any() else 0.0
    rh_max = float(np.nanmax(rh)) if np.isfinite(rh).any() else np.nan

    sent99 = valid & (np.abs(ra - 99.2) < 0.25) & ((~np.isfinite(true_agl)) | (np.abs(true_agl - 99.2) > 15.0))
    flag[sent99] = 5

    if eq_rh_all > 0.85 and np.isfinite(rh_max) and rh_max > 65.0:
        rel_fb = valid & (diff_rh < 0.25) & (flag == 0)
    else:
        rel_fb = valid & (ra > 59.35) & (diff_rh < 0.25) & (flag == 0)
    flag[rel_fb] = 4

    asl_fb = valid & (flag == 0) & (ra > 125.0) & ((ra - rh) > 80.0)
    flag[asl_fb] = 2

    dem30 = valid & (flag == 0) & (ra > 59.35)
    flag[dem30] = 3

    frozen = valid & (flag == 0) & (ra >= 55.5) & (ra <= 59.35) & np.isfinite(true_agl) & (true_agl > 63.0)
    if not clean_takeoff:
        same_ra = np.zeros(n, dtype=bool)
        if n > 10:
            eq_prev = (np.abs(np.diff(ra, prepend=np.nan)) < 0.05) & (ra >= 56.5) & (ra <= 59.35) & (vxy > 2.0)
            cs = np.cumsum(eq_prev.astype(np.int32))
            run10 = np.zeros(n, dtype=bool)
            run10[10:] = (cs[10:] - cs[:-10]) >= 9
            same_ra = run10
        frozen = frozen | (valid & (flag == 0) & same_ra)
    flag[frozen] = 1

    ra_clean = np.where(flag == 0, ra, np.nan).astype(np.float32)
    return flag, ra_clean, true_agl, k0, rh_t0, clean_takeoff


# ---------------------------------------------------------------------------
# Scene geometry helpers
# ---------------------------------------------------------------------------
def scene_transforms(meta):
    lon_a, lat_a = float(meta["lon_lat_A"][0]), float(meta["lon_lat_A"][1])
    lon_b, lat_b = float(meta["lon_lat_B"][0]), float(meta["lon_lat_B"][1])
    crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat_a} +lon_0={lon_a} +datum=WGS84 +units=m +no_defs")
    wgs_to_enu = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    enu_to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    eb, nb = wgs_to_enu.transform(lon_b, lat_b)
    d = math.hypot(eb, nb)
    return wgs_to_enu, enu_to_wgs, eb / d, nb / d


def local_to_lonlat(enu_to_wgs, ux, uy, x, y):
    ee = ux * x - uy * y
    nn = uy * x + ux * y
    return enu_to_wgs.transform(ee, nn)


def lonlat_to_local(wgs_to_enu, ux, uy, lon, lat):
    ee, nn = wgs_to_enu.transform(lon, lat)
    return ux * ee + uy * nn, -uy * ee + ux * nn


# ---------------------------------------------------------------------------
# Phase 1: full-DB scan of 153 lift trajectory shards
# ---------------------------------------------------------------------------
_SCAN_CTX = None


def _scan_init(scene_specs, lift_rids):
    global _DEM_ARRAYS, _SCAN_CTX
    _DEM_ARRAYS = load_dem_arrays()
    geoms = []
    for sp in scene_specs:
        meta = sp["meta"]
        w2e, e2w, ux, uy = scene_transforms(meta)
        geoms.append({
            "sid": sp["sid"],
            "x_min": float(meta["x_min"]), "x_max": float(meta["x_max"]),
            "y_min": float(meta["y_min"]), "y_max": float(meta["y_max"]),
            "ux": ux, "uy": uy, "w2e": w2e,
            "clon_min": sp["clon_min"], "clon_max": sp["clon_max"],
            "clat_min": sp["clat_min"], "clat_max": sp["clat_max"],
        })
    _SCAN_CTX = (geoms, set(lift_rids))


def _process_shard_scan(shard_path):
    cols = ["rid", "t_s", "lat", "lon", "rel_h_m", "radar_alt_m", "vxy", "vup"]
    df = pq.read_table(shard_path, columns=cols).to_pandas()
    geoms, lift_set = _SCAN_CTX
    df = df[df["rid"].isin(lift_set)]
    frame_chunks = {g["sid"]: [] for g in geoms}
    meta_rows = []

    for rid, g in df.groupby("rid", sort=False):
        lon = g["lon"].to_numpy(dtype=np.float64)
        lat = g["lat"].to_numpy(dtype=np.float64)
        lo0, lo1 = np.nanmin(lon), np.nanmax(lon)
        la0, la1 = np.nanmin(lat), np.nanmax(lat)
        cand = [
            gdef for gdef in geoms
            if not (lo1 < gdef["clon_min"] or lo0 > gdef["clon_max"] or la1 < gdef["clat_min"] or la0 > gdef["clat_max"])
        ]
        if not cand:
            continue

        rh = g["rel_h_m"].to_numpy(dtype=np.float32)
        ra = g["radar_alt_m"].to_numpy(dtype=np.float32)
        vxy = g["vxy"].to_numpy(dtype=np.float32)
        vup = g["vup"].to_numpy(dtype=np.float32)
        flag, ra_clean, true_agl, k0, rh_t0, clean_tk = classify_and_clean_flight_arrays(lat, lon, rh, ra, vxy, vup)
        cop_gnd = sample_dem_list(_DEM_ARRAYS, lon, lat, names_filter={f"Cop30_{i}" for i in range(4)})
        cop_t0 = float(cop_gnd[k0])
        t_s = g["t_s"].to_numpy(dtype=np.float32)
        f0_total = int(np.sum(flag == 0))

        for gdef in cand:
            x, y = lonlat_to_local(gdef["w2e"], gdef["ux"], gdef["uy"], lon, lat)
            inb = (x >= gdef["x_min"]) & (x <= gdef["x_max"]) & (y >= gdef["y_min"]) & (y <= gdef["y_max"])
            sel = inb & (flag == 0) & np.isfinite(ra_clean)
            n_sel = int(sel.sum())
            inb_any = int(np.sum(inb))
            if n_sel > 0 or inb_any > 0:
                meta_rows.append((
                    gdef["sid"], str(rid), int(inb_any), n_sel, f0_total,
                    float(rh_t0), cop_t0, float(x[k0]), float(y[k0]), bool(clean_tk),
                ))
            if n_sel >= 1:
                idx = np.where(sel)[0]
                frame_chunks[gdef["sid"]].append({
                    "rid": np.full(n_sel, str(rid), dtype=object),
                    "t_s": t_s[idx],
                    "x": x[idx].astype(np.float32),
                    "y": y[idx].astype(np.float32),
                    "rel_h_m": rh[idx],
                    "radar_alt_clean_m": ra_clean[idx],
                    "true_agl_dem_m": true_agl[idx],
                    "cop30_gnd_m": cop_gnd[idx],
                })

    out_frames = {}
    for sid, chunks in frame_chunks.items():
        if chunks:
            out_frames[sid] = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0].keys()}
    return out_frames, meta_rows


# ---------------------------------------------------------------------------
# Surface building & CV helpers
# ---------------------------------------------------------------------------
def fit_chm_prior(chm_vals, y_obs):
    m = np.isfinite(chm_vals) & np.isfinite(y_obs)
    c = chm_vals[m].astype(np.float64)
    y = y_obs[m].astype(np.float64)
    if len(c) < 100 or np.std(c) < 1e-6:
        med = float(np.median(y)) if len(y) else 2.0
        return 0.0, float(np.clip(med, 0.0, 8.0)), "const_median_low_var"
    # subsample deterministically for regression speed when huge
    if len(c) > 1_500_000:
        step = int(math.ceil(len(c) / 1_500_000))
        c = c[::step]
        y = y[::step]
    cm = float(np.mean(c))
    ym = float(np.mean(y))
    sxx = float(np.sum((c - cm) ** 2))
    sxy = float(np.sum((c - cm) * (y - ym)))
    alpha_ols = sxy / max(sxx, 1e-9)
    if alpha_ols >= 0.0:
        beta_ols = ym - alpha_ols * cm
        return float(alpha_ols), float(beta_ols), "scene_chm_fit"
    beta_med = float(np.clip(np.median(y), 0.0, 8.0))
    return 0.0, beta_med, "scene_median_const"


def build_empirical_grid(
    df_valid, x_min, x_max, y_min, y_max, nx3, ny3,
    s_prior_3m, alpha, beta, chm_1m, nx1, ny1, z_grid, nx, ny, dx, dy,
):
    """Build 3m empirical offset and weight from provided frame rows only."""
    x = df_valid["x"].to_numpy(np.float64)
    y = df_valid["y"].to_numpy(np.float64)
    s_prior_pts = bilinear_grid(s_prior_3m, x_min, y_min, (x_max - x_min) / (nx3 - 1), (y_max - y_min) / (ny3 - 1), x, y)
    obs = df_valid["obs_wrt_zgrid"].to_numpy(np.float64)
    m = np.isfinite(obs) & (np.abs(obs) <= 45.0) & np.isfinite(s_prior_pts) & np.isfinite(x) & np.isfinite(y)
    n_used = int(m.sum())

    N_map = np.zeros((ny3, nx3), dtype=np.float64)
    S_map = np.zeros((ny3, nx3), dtype=np.float64)
    if n_used > 0:
        xs = x[m]
        ys = y[m]
        rr = (obs[m] - s_prior_pts[m]).astype(np.float64)
        rids = df_valid["rid"].to_numpy()[m]
        _, rcode = np.unique(rids, return_inverse=True)
        rcode = rcode.astype(np.int64)
        n_r = int(rcode.max()) + 1
        ix = np.clip(np.round((xs - x_min) / 3.0).astype(np.int64), 0, nx3 - 1)
        iy = np.clip(np.round((ys - y_min) / 3.0).astype(np.int64), 0, ny3 - 1)
        cell_flat = iy * nx3 + ix
        comb = cell_flat * n_r + rcode
        u, inv = np.unique(comb, return_inverse=True)
        sums = np.bincount(inv, weights=rr, minlength=len(u))
        cnts = np.bincount(inv, minlength=len(u))
        cell_means = sums / cnts
        cell_of_u = u // n_r
        N_map = np.bincount(cell_of_u, minlength=ny3 * nx3).reshape(ny3, nx3).astype(np.float64)
        S_map = np.bincount(cell_of_u, weights=cell_means, minlength=ny3 * nx3).reshape(ny3, nx3).astype(np.float64)

    N_sm = gaussian_filter(N_map, sigma=SIGMA_CELLS, mode="nearest")
    S_sm = gaussian_filter(S_map, sigma=SIGMA_CELLS, mode="nearest")
    delta_z = S_sm / (N_sm + KAPPA_FLIGHTS)
    offset = np.clip(s_prior_3m + delta_z, -35.0, 40.0).astype(np.float32)
    weight = (N_sm / (N_sm + KAPPA_FLIGHTS)).astype(np.float32)
    return offset, weight, n_used, N_sm


def pred_metrics(pred_agl, radar_agl):
    m = np.isfinite(pred_agl) & np.isfinite(radar_agl)
    p = pred_agl[m]
    r = radar_agl[m]
    if len(p) == 0:
        return None
    err = p - r
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "fp_pct": float(100.0 * np.mean((p < 0.0) & (r >= 1.0))),
        "n": int(len(p)),
    }


def process_one_scene(task):
    global _DEM_ARRAYS_FOR_SITE
    sid, scene_dir_s, cache_pq, prior_global = task
    scene_dir = Path(scene_dir_s)
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    z_grid = np.load(scene_dir / "z_grid.npy")
    chm_1m = np.load(scene_dir / "chm_grid_1m.npy")
    ny, nx = z_grid.shape
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    dx = (x_max - x_min) / (nx - 1)
    dy = (y_max - y_min) / (ny - 1)
    nx1 = int(round(x_max - x_min)) + 1
    ny1 = int(round(y_max - y_min)) + 1

    w2e, e2w, ux, uy = scene_transforms(meta)
    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    xx, yy = np.meshgrid(xs, ys)
    lons_g, lats_g = local_to_lonlat(e2w, ux, uy, xx, yy)
    cop30_abs = sample_dem_list(_DEM_ARRAYS_FOR_SITE, lons_g.ravel(), lats_g.ravel(), names_filter={"Cop30_0", "Cop30_1", "Cop30_2", "Cop30_3"}).reshape(ny, nx).astype(np.float64)

    pad_a_xy = (float(meta["pad_A"][0]), float(meta["pad_A"][1]))
    pad_b_xy = (float(meta["pad_B"][0]), float(meta["pad_B"][1]))
    zg_pad_a = float(bilinear_grid(z_grid, x_min, y_min, dx, dy, [pad_a_xy[0]], [pad_a_xy[1]])[0])
    # exact Cop30 abs at pad_A via pixel-center bilinear on Cop30 rasters
    plons, plats = local_to_lonlat(e2w, ux, uy, np.array([pad_a_xy[0], pad_b_xy[0]]), np.array([pad_a_xy[1], pad_b_xy[1]]))
    cop_pad_vals = sample_dem_list(_DEM_ARRAYS_FOR_SITE, plons, plats, names_filter={"Cop30_0", "Cop30_1", "Cop30_2", "Cop30_3"})
    cop30_abs_at_pad_a = float(cop_pad_vals[0])
    cop30_z_origin_equiv = float(cop30_abs_at_pad_a - zg_pad_a)
    cop30_z_grid = (cop30_abs - cop30_z_origin_equiv).astype(np.float32)
    cop30_minus_fabdem_median_m = float(np.median(cop30_z_grid.astype(np.float64) - z_grid.astype(np.float64)))

    nx3 = int(round((x_max - x_min) / 3.0)) + 1
    ny3 = int(round((y_max - y_min) / 3.0)) + 1
    xs3 = np.linspace(x_min, x_max, nx3)
    ys3 = np.linspace(y_min, y_max, ny3)
    XX3, YY3 = np.meshgrid(xs3, ys3)
    dx3 = (x_max - x_min) / (nx3 - 1)
    dy3 = (y_max - y_min) / (ny3 - 1)
    d_cop30_3m = (bilinear_grid(cop30_z_grid, x_min, y_min, dx, dy, XX3, YY3) - bilinear_grid(z_grid, x_min, y_min, dx, dy, XX3, YY3))
    chm_3m = bilinear_grid(chm_1m, x_min, y_min, (x_max - x_min) / (nx1 - 1), (y_max - y_min) / (ny1 - 1), XX3, YY3)

    df = pd.read_parquet(cache_pq)
    n_flights_total = int(df["rid"].nunique())
    n_frames_flag0 = int(len(df))

    # full-data prior & empirical surface
    if n_flights_total >= 5:
        alpha, beta, prior_source = fit_chm_prior(df["chm_1m_pt"].to_numpy(), df["y_obs"].to_numpy())
    else:
        alpha, beta = prior_global["alpha"], prior_global["beta"]
        prior_source = "global_fallback"
    s_chm_3m = np.clip(alpha * chm_3m + beta, 0.0, 20.0)
    s_prior_3m = d_cop30_3m + s_chm_3m
    offset_3m, weight_3m, n_frames_resid_used, N_sm = build_empirical_grid(
        df, x_min, x_max, y_min, y_max, nx3, ny3, s_prior_3m, alpha, beta,
        chm_1m, nx1, ny1, z_grid, nx, ny, dx, dy,
    )

    # pad offsets: mean of 3m nodes within 1.5 m of pad center (fallback bilinear at center)
    def pad_offset(px, py):
        d2 = (XX3 - px) ** 2 + (YY3 - py) ** 2
        m = d2 <= 1.5 ** 2 + 1e-9
        if m.any():
            return float(np.mean(offset_3m[m])), float(np.mean(weight_3m[m])), int(m.sum())
        v = float(bilinear_grid(offset_3m, x_min, y_min, dx3, dy3, [px], [py])[0])
        return v, float(bilinear_grid(weight_3m, x_min, y_min, dx3, dy3, [px], [py])[0]), 0

    pad_a_off, pad_a_w, pad_a_nnodes = pad_offset(*pad_a_xy)
    pad_b_off, pad_b_w, pad_b_nnodes = pad_offset(*pad_b_xy)

    # 70/30 chronological CV (strictly disjoint rids, train-only surface)
    cv = None
    cv_extra = {}
    if n_flights_total >= 5:
        fmeta = df.groupby("rid")["start_ts_ms"].first()
        fmeta = fmeta.sort_values(kind="mergesort")
        rids_sorted = fmeta.index.to_numpy()
        n_tr = int(np.floor(0.7 * n_flights_total))
        n_tr = min(max(n_tr, 1), n_flights_total - 1)
        tr_rids = set(rids_sorted[:n_tr].tolist())
        te_rids = set(rids_sorted[n_tr:].tolist())
        overlap_n = len(tr_rids & te_rids)
        max_tr_ts = float(fmeta.loc[sorted(tr_rids)].max())
        min_te_ts = float(fmeta.loc[sorted(te_rids)].min())

        df_tr = df[df["rid"].isin(tr_rids)]
        df_te = df[df["rid"].isin(te_rids)]

        if len(tr_rids) >= 5:
            a_tr, b_tr, ps_tr = fit_chm_prior(df_tr["chm_1m_pt"].to_numpy(), df_tr["y_obs"].to_numpy())
        else:
            a_tr, b_tr = prior_global["cv_alpha"], prior_global["cv_beta"]
            ps_tr = "global_fallback_cv_train"
        s_prior_tr_3m = d_cop30_3m + np.clip(a_tr * chm_3m + b_tr, 0.0, 20.0)
        off_tr_3m, w_tr_3m, _, _ = build_empirical_grid(
            df_tr, x_min, x_max, y_min, y_max, nx3, ny3, s_prior_tr_3m, a_tr, b_tr,
            chm_1m, nx1, ny1, z_grid, nx, ny, dx, dy,
        )

        xte = df_te["x"].to_numpy(np.float64)
        yte = df_te["y"].to_numpy(np.float64)
        ra_te = df_te["radar_alt_clean_m"].to_numpy(np.float64)
        obs_te = df_te["obs_wrt_zgrid"].to_numpy(np.float64)
        ta_zg_te = df_te["true_agl_zgrid_m"].to_numpy(np.float64)
        valid_te = np.isfinite(obs_te) & (np.abs(obs_te) <= 45.0) & np.isfinite(ra_te) & np.isfinite(ta_zg_te)
        xte, yte, ra_te, ta_zg_te, obs_te = xte[valid_te], yte[valid_te], ra_te[valid_te], ta_zg_te[valid_te], obs_te[valid_te]

        chm_te = bilinear_grid(chm_1m, x_min, y_min, (x_max - x_min) / (nx1 - 1), (y_max - y_min) / (ny1 - 1), xte, yte)
        dcop_te = bilinear_grid(cop30_z_grid, x_min, y_min, dx, dy, xte, yte) - bilinear_grid(z_grid, x_min, y_min, dx, dy, xte, yte)
        emp_s_te = bilinear_grid(off_tr_3m, x_min, y_min, dx3, dy3, xte, yte)
        emp_w_te = bilinear_grid(w_tr_3m, x_min, y_min, dx3, dy3, xte, yte)

        # pred_agl = uav height above bare ground - surface offset; true agl = radar_alt_clean_m
        m_bare = pred_metrics(ta_zg_te, ra_te)
        m_chm = pred_metrics(ta_zg_te - chm_te, ra_te)
        m_cop = pred_metrics(ta_zg_te - dcop_te, ra_te)
        m_emp = pred_metrics(ta_zg_te - emp_s_te, ra_te)
        cov_mask = emp_w_te >= 0.2
        cov_mask05 = emp_w_te >= 0.5
        emp_cov_mae = pred_metrics((ta_zg_te - emp_s_te)[cov_mask], ra_te[cov_mask])["mae"] if cov_mask.any() else None
        emp_cov05_mae = pred_metrics((ta_zg_te - emp_s_te)[cov_mask05], ra_te[cov_mask05])["mae"] if cov_mask05.any() else None

        cv = {
            "n_train_flights": int(n_tr),
            "n_test_flights": int(n_flights_total - n_tr),
            "n_test_frames": int(len(xte)),
            "fabdem_bare_mae": m_bare["mae"], "fabdem_bare_rmse": m_bare["rmse"], "fabdem_bare_fp_pct": m_bare["fp_pct"],
            "fabdem_chm_mae": m_chm["mae"], "fabdem_chm_rmse": m_chm["rmse"], "fabdem_chm_fp_pct": m_chm["fp_pct"],
            "cop30_bare_mae": m_cop["mae"], "cop30_bare_rmse": m_cop["rmse"],
            "empirical_3m_mae": m_emp["mae"], "empirical_3m_rmse": m_emp["rmse"], "empirical_3m_fp_pct": m_emp["fp_pct"],
            "empirical_3m_covered_mae": emp_cov_mae,
        }
        cv_extra = {
            "train_prior_source": ps_tr,
            "train_alpha": float(a_tr), "train_beta": float(b_tr),
            "train_test_rid_overlap": int(overlap_n),
            "chronological_strict_order_ok": bool(max_tr_ts <= min_te_ts),
            "cop30_bare_fp_pct": m_cop["fp_pct"],
            "empirical_3m_covered_w05_mae": emp_cov05_mae,
            "empirical_3m_test_covered_w02_frac_pct": float(100.0 * np.mean(cov_mask)),
            "bias_pred_minus_true": {
                "fabdem_bare": m_bare["bias"], "fabdem_chm": m_chm["bias"],
                "cop30_bare": m_cop["bias"], "empirical_3m": m_emp["bias"],
            },
        }

    sidecar = Path(str(cache_pq) + ".stats.json")
    st = json.loads(sidecar.read_text()) if sidecar.exists() else {"n_flights_parquet": 0, "n_flights_full_db": 0, "min_frames_per_flight": 10, "source_stats_detail": {}}
    meta_out = {
        "version": VERSION,
        "site_id": sid,
        "grid_3m": {
            "x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max,
            "dx": 3.0, "dy": 3.0, "nx": int(nx3), "ny": int(ny3),
        },
        "cop30_meta": {
            "cop30_abs_at_pad_a": cop30_abs_at_pad_a,
            "z_grid_at_pad_a": zg_pad_a,
            "cop30_minus_fabdem_median_m": cop30_minus_fabdem_median_m,
            "cop30_z_origin_equiv": cop30_z_origin_equiv,
        },
        "data_coverage": {
            "n_flights_scenes20_parquet": int(st["n_flights_parquet"]),
            "n_flights_full_db_recovered": int(st["n_flights_full_db"]),
            "n_flights_total_used": n_flights_total,
            "n_frames_flag0_in_box": n_frames_flag0,
            "grid_covered_pct_w_ge_05": float(100.0 * np.mean(weight_3m >= 0.5)),
            "grid_covered_pct_w_ge_02": float(100.0 * np.mean(weight_3m >= 0.2)),
            "pad_a_offset_m": pad_a_off,
            "pad_b_offset_m": pad_b_off,
        },
        "prior_params": {
            "prior_source": prior_source,
            "alpha": float(alpha),
            "beta": float(beta),
            "sigma_cells": 1.0,
            "kappa_flights": 2.0,
        },
        "holdout_cv_70_30": cv,
        "extra_diagnostics": {
            "n_frames_resid_used_after_45m_filter": int(n_frames_resid_used),
            "pad_a_bilinear_offset_m": float(bilinear_grid(offset_3m, x_min, y_min, dx3, dy3, [pad_a_xy[0]], [pad_a_xy[1]])[0]),
            "pad_b_bilinear_offset_m": float(bilinear_grid(offset_3m, x_min, y_min, dx3, dy3, [pad_b_xy[0]], [pad_b_xy[1]])[0]),
            "pad_a_nodes_within_1p5m": pad_a_nnodes,
            "pad_b_nodes_within_1p5m": pad_b_nnodes,
            "pad_a_weight_mean": pad_a_w,
            "pad_b_weight_mean": pad_b_w,
            "offset_min_m": float(offset_3m.min()),
            "offset_max_m": float(offset_3m.max()),
            "offset_mean_m": float(offset_3m.mean()),
            "mean_n_smooth_flights": float(N_sm.mean()),
            "min_frames_per_flight_filter": int(df.attrs.get("min_frames_per_flight", 10)),
            "cv_extra": cv_extra,
            "source_stats_detail": df.attrs.get("source_stats_detail", {}),
        },
    }
    # attrs are not preserved by parquet roundtrip; restore from sidecar json if present
    sidecar = Path(str(cache_pq) + ".stats.json")
    if sidecar.exists():
        st = json.loads(sidecar.read_text())
        dc = meta_out["data_coverage"]
        dc["n_flights_scenes20_parquet"] = st["n_flights_parquet"]
        dc["n_flights_full_db_recovered"] = st["n_flights_full_db"]
        meta_out["extra_diagnostics"]["min_frames_per_flight_filter"] = st["min_frames_per_flight"]
        meta_out["extra_diagnostics"]["source_stats_detail"] = st["source_stats_detail"]

    for a, name in [(cop30_z_grid, "cop30_z_grid"), (offset_3m, "radar_offset_3m"), (weight_3m, "radar_weight_3m")]:
        assert a.dtype == np.float32 and np.isfinite(a).all(), (sid, name)
    assert cop30_z_grid.shape == z_grid.shape
    assert offset_3m.shape == (ny3, nx3) and weight_3m.shape == (ny3, nx3)
    assert float(weight_3m.min()) >= 0.0 and float(weight_3m.max()) <= 1.0

    atomic_write_npy(scene_dir / "cop30_z_grid.npy", cop30_z_grid, (ny, nx))
    atomic_write_npy(scene_dir / "radar_offset_3m.npy", offset_3m, (ny3, nx3), lo=-35.0, hi=40.0)
    atomic_write_npy(scene_dir / "radar_weight_3m.npy", weight_3m, (ny3, nx3), lo=0.0, hi=1.0)
    atomic_write_json(scene_dir / "radar_surface_meta.json", meta_out)
    log(f"scene {sid} done: flights={n_flights_total} (pq={meta_out['data_coverage']['n_flights_scenes20_parquet']}, recovered={meta_out['data_coverage']['n_flights_full_db_recovered']}), cv_mae emp={cv['empirical_3m_mae'] if cv else None} vs chm={cv['fabdem_chm_mae'] if cv else None}")
    return meta_out


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Build scenes_20 Cop30 + 3m empirical radar surface v2.4 assets")
    ap.add_argument("--zhushan-dir", default="/data/bamboo_mujoco_sim/zhushan_env")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache-dir", default="/tmp/e1_cache")
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--min-frames-per-flight", type=int, default=10)
    ap.add_argument("--merge-extra-on-covered", action="store_true", help="Also merge non-parquet full-DB rids into the 10 sites already in scenes20 parquet (default off: keep official site sortie assignment)")
    ap.add_argument("--bundle", default="/tmp/scenes20_elev_v24_bundle.tar.gz")
    ap.add_argument("--sha256-file", default="/tmp/scenes20_elev_v24_SHA256SUMS.txt")
    args = ap.parse_args()

    workers = max(1, min(16, int(args.workers)))
    zhushan_dir = Path(args.zhushan_dir)
    scenes_root = zhushan_dir / "scenes_20"
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sids = sorted(p.name for p in scenes_root.iterdir() if p.is_dir() and (p / "scene_meta.json").exists())
    assert len(sids) == 20, f"Expected 20 scenes, got {len(sids)}"

    log("snapshot protected files before build...")
    prot_before = snapshot_protected(scenes_root)
    (cache_dir / "protected_before.json").write_text(json.dumps(prot_before, indent=2))

    # Build scene specs and coarse geographic bboxes (+0.005 deg)
    scene_specs = []
    for sid in sids:
        meta = json.loads((scenes_root / sid / "scene_meta.json").read_text())
        w2e, e2w, ux, uy = scene_transforms(meta)
        corners_x = np.array([meta["x_min"], meta["x_max"], meta["x_min"], meta["x_max"]], dtype=np.float64)
        corners_y = np.array([meta["y_min"], meta["y_min"], meta["y_max"], meta["y_max"]], dtype=np.float64)
        clon, clat = local_to_lonlat(e2w, ux, uy, corners_x, corners_y)
        scene_specs.append({
            "sid": sid, "meta": meta,
            "lon_min": float(clon.min()), "lon_max": float(clon.max()),
            "lat_min": float(clat.min()), "lat_max": float(clat.max()),
            "clon_min": float(clon.min()) - 0.005, "clon_max": float(clon.max()) + 0.005,
            "clat_min": float(clat.min()) - 0.005, "clat_max": float(clat.max()) + 0.005,
        })

    # Phase 1: full DB scan of trajectories_lift (83,128 lift rids)
    lift_idx = pd.read_parquet(LIFT_INDEX_PARQUET, columns=["rid", "start_ts_ms"])
    fi = pd.read_parquet(FLIGHTS_INDEX_PARQUET, columns=["rid", "start_ts_ms", "op_type"])
    lift_rids = lift_idx["rid"].tolist()
    ts_map = pd.Series(lift_idx["start_ts_ms"].to_numpy(), index=lift_idx["rid"].to_numpy())

    shards = sorted(glob.glob(LIFT_TRAJ_GLOB))
    log(f"found {len(shards)} trajectory shards; lift rids={len(lift_rids)}")

    rec_by_scene = {sid: [] for sid in sids}
    mrows_all = []
    if args.reuse_cache and all((cache_dir / f"rec_{sid}.parquet").exists() for sid in sids) and (cache_dir / "scan_meta_rows.parquet").exists():
        log("reusing cached full-DB scan results...")
        for sid in sids:
            rec_by_scene[sid] = [pd.read_parquet(cache_dir / f"rec_{sid}.parquet")]
        mrows_all = pd.read_parquet(cache_dir / "scan_meta_rows.parquet").to_dict("records")
    else:
        t_scan = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=_scan_init, initargs=([{k: v for k, v in sp.items() if k != "meta"} | {"meta": sp["meta"]} for sp in scene_specs], lift_rids)) as pool:
            futs = {pool.submit(_process_shard_scan, p): p for p in shards}
            done = 0
            for fut in as_completed(futs):
                out_frames, meta_rows = fut.result()
                for sid, d in out_frames.items():
                    rec_by_scene[sid].append(pd.DataFrame(d))
                mrows_all.extend(meta_rows)
                done += 1
                if done % 20 == 0 or done == len(shards):
                    log(f"scan progress {done}/{len(shards)} shards ({time.time() - t_scan:.1f}s)")
        for sid in sids:
            rec_df = pd.concat(rec_by_scene[sid], ignore_index=True) if rec_by_scene[sid] else pd.DataFrame()
            rec_df.to_parquet(cache_dir / f"rec_{sid}.parquet", index=False)
        mdf = pd.DataFrame(mrows_all, columns=["sid", "rid", "n_inbox_any_flag", "n_flag0_inbox", "n_flag0_total", "rh_t0", "cop30_t0", "tk_x", "tk_y", "clean_takeoff"])
        mdf.to_parquet(cache_dir / "scan_meta_rows.parquet", index=False)
        mrows_all = mdf.to_dict("records")

    mdf_all = pd.DataFrame(mrows_all, columns=["sid", "rid", "n_inbox_any_flag", "n_flag0_inbox", "n_flag0_total", "rh_t0", "cop30_t0", "tk_x", "tk_y", "clean_takeoff"])
    # aggregate scan meta across shards (a flight lives in one shard, so 1 row per (sid, rid))
    scan_meta = mdf_all.groupby(["sid", "rid"], as_index=False).agg({
        "n_inbox_any_flag": "sum", "n_flag0_inbox": "sum", "n_flag0_total": "max",
        "rh_t0": "first", "cop30_t0": "first", "tk_x": "first", "tk_y": "first", "clean_takeoff": "first",
    })

    # Load scenes20 parquet for the 10 covered sites and compute parquet-side per-flight anchor
    log("loading scenes20_10hz_radar_agl.parquet for 10 covered sites & consistency check...")
    sc_pq = pd.read_parquet(SC20_PARQUET, columns=[
        "rid", "site_id", "t_s", "lat", "lon", "rel_h_m", "dem_ground_m",
        "radar_alt_clean_m", "radar_source_flag", "true_agl_dem_m",
    ])
    parquet_sids = sorted(sc_pq["site_id"].unique().tolist())
    missing_pq_sids = [s for s in sids if s not in parquet_sids]

    # Consistency check per scene between parquet and self-cleaned full-DB scan
    consistency = {"checked_scenes": {}, "max_abs_radar_diff_m_overall": 0.0, "n_flag0_inbox_mismatch_flights": 0}
    parquet_frames_by_sid = {}

    for sid in sids:
        w2e, e2w, ux, uy = scene_transforms(json.loads((scenes_root / sid / "scene_meta.json").read_text()))
        meta = json.loads((scenes_root / sid / "scene_meta.json").read_text())
        x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
        y_min, y_max = float(meta["y_min"]), float(meta["y_max"])

        # self-cleaned full DB in-box flag0 rows
        rec_files = cache_dir / f"rec_{sid}.parquet"
        rec_df = pd.read_parquet(rec_files) if rec_files.exists() and rec_files.stat().st_size > 0 else pd.DataFrame()
        sm_s = scan_meta[scan_meta["sid"] == sid].set_index("rid")

        # n flights with in-box frames from full DB (regardless of flag) for reporting
        n_full_db_inbox_any = int((sm_s["n_inbox_any_flag"] > 0).sum()) if len(sm_s) else 0
        n_full_db_flag0_inbox = int((sm_s["n_flag0_inbox"] >= 1).sum()) if len(sm_s) else 0

        if sid in parquet_sids:
            sub = sc_pq[sc_pq["site_id"] == sid]
            # per-flight anchor from full flight frames in parquet
            anchor_rows = []
            for rid, g in sub.groupby("rid", sort=False):
                rh = g["rel_h_m"].to_numpy(np.float64)
                dg = g["dem_ground_m"].to_numpy(np.float64)
                gv = np.isfinite(dg) & np.isfinite(rh)
                t0m = gv & (np.abs(rh) < 5.0)
                clean_tk = bool(t0m.any())
                k0 = int(np.where(t0m)[0][0]) if clean_tk else (int(np.where(gv)[0][0]) if gv.any() else 0)
                tklon = float(g["lon"].iloc[k0]); tklat = float(g["lat"].iloc[k0])
                tx_arr, ty_arr = lonlat_to_local(w2e, ux, uy, np.array([tklon]), np.array([tklat]))
                cop_t0_v = sample_dem_list(load_dem_once_global(), np.array([tklon]), np.array([tklat]), names_filter={"Cop30_0", "Cop30_1", "Cop30_2", "Cop30_3"})
                anchor_rows.append((str(rid), float(rh[k0]), float(cop_t0_v[0]), float(tx_arr[0]), float(ty_arr[0]), clean_tk))
            anc_df = pd.DataFrame(anchor_rows, columns=["rid", "rh_t0", "cop30_t0", "takeoff_x", "takeoff_y", "clean_tk"])

            lon = sub["lon"].to_numpy(np.float64); lat = sub["lat"].to_numpy(np.float64)
            x, y = lonlat_to_local(w2e, ux, uy, lon, lat)
            inb = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
            f0 = (sub["radar_source_flag"].to_numpy() == 0)
            sel = inb & f0 & np.isfinite(sub["radar_alt_clean_m"].to_numpy(np.float64))
            idx = np.where(sel)[0]
            pq_inb = pd.DataFrame({
                "rid": sub["rid"].to_numpy()[idx],
                "t_s": sub["t_s"].to_numpy(np.float32)[idx],
                "x": x[idx].astype(np.float32),
                "y": y[idx].astype(np.float32),
                "rel_h_m": sub["rel_h_m"].to_numpy(np.float32)[idx],
                "radar_alt_clean_m": sub["radar_alt_clean_m"].to_numpy(np.float32)[idx],
                "true_agl_dem_m": sub["true_agl_dem_m"].to_numpy(np.float32)[idx],
            })
            cop_g = sample_dem_list(load_dem_once_global(), sub["lon"].to_numpy(np.float64)[idx], sub["lat"].to_numpy(np.float64)[idx], names_filter={"Cop30_0", "Cop30_1", "Cop30_2", "Cop30_3"})
            pq_inb["cop30_gnd_m"] = cop_g
            pq_inb = pq_inb.merge(anc_df, on="rid", how="left")
            pq_inb["source"] = "parquet"

            # consistency check vs self-cleaned full DB on shared rids in-box
            if len(rec_df):
                r_inb = rec_df[["rid", "t_s", "radar_alt_clean_m"]].rename(columns={"radar_alt_clean_m": "ra_self"})
                mchk = pq_inb.merge(r_inb, on=["rid", "t_s"], how="inner")
                diff = np.abs(mchk["radar_alt_clean_m"] - mchk["ra_self"])
                max_d = float(diff.max()) if len(diff) else 0.0
                pq_cnt = pq_inb.groupby("rid").size()
                rec_cnt = rec_df.groupby("rid").size()
                common_r = pq_cnt.index.intersection(rec_cnt.index)
                cnt_mism = int((pq_cnt.loc[common_r] != rec_cnt.loc[common_r]).sum())
                consistency["checked_scenes"][sid] = {
                    "n_parquet_rids": int(pq_inb["rid"].nunique()),
                    "n_shared_rids": int(len(common_r)),
                    "n_matched_inbox_frames": int(len(mchk)),
                    "max_abs_radar_diff_m": max_d,
                    "n_flights_inbox_flag0_count_mismatch": cnt_mism,
                }
                consistency["max_abs_radar_diff_m_overall"] = max(consistency["max_abs_radar_diff_m_overall"], max_d)
                consistency["n_flag0_inbox_mismatch_flights"] += cnt_mism

            # Merge: parquet frames first, then non-duplicate rids from full DB
            pq_rids = set(pq_inb["rid"].unique().tolist())
            if args.merge_extra_on_covered:
                rec_new = rec_df[~rec_df["rid"].isin(pq_rids)].copy() if len(rec_df) else pd.DataFrame()
            else:
                rec_new = pd.DataFrame()
            if len(rec_new):
                rec_new = rec_new.merge(
                    sm_s[["rh_t0", "cop30_t0", "tk_x", "tk_y", "clean_takeoff"]].reset_index().rename(
                        columns={"tk_x": "takeoff_x", "tk_y": "takeoff_y", "clean_takeoff": "clean_tk"}
                    ),
                    on="rid", how="left",
                )
                rec_new["source"] = "full_db"
                merged = pd.concat([pq_inb, rec_new[pq_inb.columns]], ignore_index=True)
            else:
                merged = pq_inb.copy()
            # fill per-frame anchor columns for parquet rows and recovered rows uniformly
            n_pq_rids_final_pre = int(pq_inb["rid"].nunique())
        else:
            if len(rec_df):
                merged = rec_df.merge(
                    sm_s[["rh_t0", "cop30_t0", "tk_x", "tk_y", "clean_takeoff"]].reset_index().rename(
                        columns={"tk_x": "takeoff_x", "tk_y": "takeoff_y", "clean_takeoff": "clean_tk"}
                    ),
                    on="rid", how="left",
                )
                merged["source"] = "full_db"
            else:
                merged = pd.DataFrame()
            n_pq_rids_final_pre = 0

        if len(merged):
            merged = merged.drop_duplicates(subset=["rid", "t_s"], keep="first")
            cnt_per_rid = merged.groupby("rid")["t_s"].transform("size")
            # keep rids meeting minimum in-box flag0 frame count
            keep_rids = set(merged.loc[cnt_per_rid >= args.min_frames_per_flight, "rid"].unique().tolist())
            n_kept = len(keep_rids)
            merged = merged[merged["rid"].isin(keep_rids)].copy()
            n_pq_used = int(merged.loc[merged["source"] == "parquet", "rid"].nunique())
            n_db_used = int(merged.loc[merged["source"] == "full_db", "rid"].nunique())

            # compute derived heights on merged frames
            z_grid = np.load(scenes_root / sid / "z_grid.npy")
            dxz = (x_max - x_min) / (z_grid.shape[1] - 1)
            dyz = (y_max - y_min) / (z_grid.shape[0] - 1)
            zg_xy = bilinear_grid(z_grid, x_min, y_min, dxz, dyz, merged["x"].to_numpy(np.float64), merged["y"].to_numpy(np.float64))
            zg_tk = bilinear_grid(z_grid, x_min, y_min, dxz, dyz, merged["takeoff_x"].to_numpy(np.float64), merged["takeoff_y"].to_numpy(np.float64))
            rh_dh = merged["rel_h_m"].to_numpy(np.float64) - merged["rh_t0"].to_numpy(np.float64)
            tk_in_box = (
                (merged["takeoff_x"].to_numpy(np.float64) >= x_min) & (merged["takeoff_x"].to_numpy(np.float64) <= x_max)
                & (merged["takeoff_y"].to_numpy(np.float64) >= y_min) & (merged["takeoff_y"].to_numpy(np.float64) <= y_max)
                & merged["clean_tk"].to_numpy(bool)
            )
            ta_zg = np.where(tk_in_box, zg_tk + rh_dh - zg_xy, merged["true_agl_dem_m"].to_numpy(np.float64))
            merged["true_agl_zgrid_m"] = ta_zg.astype(np.float32)
            merged["true_agl_cop30_m"] = (
                merged["cop30_t0"].to_numpy(np.float64) + rh_dh - merged["cop30_gnd_m"].to_numpy(np.float64)
            ).astype(np.float32)
            merged["obs_wrt_zgrid"] = (ta_zg - merged["radar_alt_clean_m"].to_numpy(np.float64)).astype(np.float32)
            merged["y_obs"] = (merged["true_agl_cop30_m"].to_numpy(np.float32) - merged["radar_alt_clean_m"].to_numpy(np.float32)).astype(np.float32)
            merged["chm_1m_pt"] = bilinear_grid(
                np.load(scenes_root / sid / "chm_grid_1m.npy"), x_min, y_min,
                (x_max - x_min) / (int(round(x_max - x_min))), (y_max - y_min) / (int(round(y_max - y_min))),
                merged["x"].to_numpy(np.float64), merged["y"].to_numpy(np.float64),
            ).astype(np.float32)
            merged["start_ts_ms"] = merged["rid"].map(ts_map).astype(np.float64)
            merged = merged.dropna(subset=["start_ts_ms"]).copy()

            stats_detail = {
                "n_flights_full_db_in_box_any_flag": n_full_db_inbox_any,
                "n_flights_full_db_in_box_flag0_ge1_before_min_frame_filter": n_full_db_flag0_inbox,
                "merge_extra_on_covered_enabled": bool(args.merge_extra_on_covered),
                "n_extra_full_db_rids_not_in_parquet_site_available": int(len(set(sm_s.index) - pq_rids)) if sid in parquet_sids else 0,
                "n_flights_parquet_assigned_before_inbox_filter": int(sc_pq[sc_pq["site_id"] == sid]["rid"].nunique()),
                "n_frames_parquet_source": int((merged["source"] == "parquet").sum()),
                "n_frames_full_db_source": int((merged["source"] == "full_db").sum()),
                "frac_flights_takeoff_in_box": float(tk_in_box.mean()),
                "takeoff_anchor_vs_true_agl_dem_abs_diff_median_m": float(np.median(np.abs(ta_zg[tk_in_box] - merged["true_agl_dem_m"].to_numpy(np.float64)[tk_in_box]))) if tk_in_box.any() else None,
            }
            mpath = cache_dir / f"merged_{sid}.parquet"
            merged.to_parquet(mpath, index=False)
            st_payload = {
                "n_flights_parquet": n_pq_used,
                "n_flights_full_db": n_db_used,
                "min_frames_per_flight": args.min_frames_per_flight,
                "source_stats_detail": stats_detail,
            }
            Path(str(mpath) + ".stats.json").write_text(json.dumps(st_payload, indent=2))
            log(f"merged {sid}: pq={n_pq_used}, recovered={n_db_used}, total={n_pq_used + n_db_used}, frames={len(merged)}")
        else:
            mpath = cache_dir / f"merged_{sid}.parquet"
            pd.DataFrame(columns=["rid", "x", "y", "radar_alt_clean_m", "obs_wrt_zgrid", "y_obs", "chm_1m_pt", "start_ts_ms", "source"]).to_parquet(mpath, index=False)
            Path(str(mpath) + ".stats.json").write_text(json.dumps({
                "n_flights_parquet": 0, "n_flights_full_db": 0,
                "min_frames_per_flight": args.min_frames_per_flight,
                "source_stats_detail": {},
            }))

    (cache_dir / "consistency_check.json").write_text(json.dumps(consistency, indent=2))
    log(f"consistency check: max radar diff={consistency['max_abs_radar_diff_m_overall']:.6f} m, mismatches={consistency['n_flag0_inbox_mismatch_flights']}")

    # Global fallback prior from scenes with >=5 flights (and CV-train-only global fallback)
    global_pairs = []
    cv_global_pairs = []
    for sid in sids:
        df = pd.read_parquet(cache_dir / f"merged_{sid}.parquet", columns=["y_obs", "chm_1m_pt", "start_ts_ms", "rid"])
        if df["rid"].nunique() < 5:
            continue
        sub = df.iloc[::max(1, len(df) // 200_000)]
        global_pairs.append(sub[["y_obs", "chm_1m_pt"]].to_numpy())
        fmeta = df.groupby("rid")["start_ts_ms"].first().sort_values(kind="mergesort")
        ntr = min(max(int(np.floor(0.7 * len(fmeta))), 1), len(fmeta) - 1)
        tr_set = set(fmeta.index[:ntr].tolist())
        dtr = df[df["rid"].isin(tr_set)]
        cv_global_pairs.append(dtr.iloc[::max(1, len(dtr) // 150_000)][["y_obs", "chm_1m_pt"]].to_numpy())
    gp = np.concatenate(global_pairs, axis=0)
    ga, gb, _ = fit_chm_prior(gp[:, 1], gp[:, 0])
    cgp = np.concatenate(cv_global_pairs, axis=0)
    cva, cvb, _ = fit_chm_prior(cgp[:, 1], cgp[:, 0])
    prior_global = {"alpha": ga, "beta": gb, "cv_alpha": cva, "cv_beta": cvb}
    log(f"global fallback prior: alpha={ga:.4f}, beta={gb:.4f}; cv-train global: alpha={cva:.4f}, beta={cvb:.4f}")

    # Parallel per-scene build (load DEM arrays in each worker via simple module global override)
    global _DEM_ARRAYS_FOR_SITE
    _DEM_ARRAYS_FOR_SITE = load_dem_arrays()

    tasks = [(sid, str(scenes_root / sid), str(cache_dir / f"merged_{sid}.parquet"), prior_global) for sid in sids]

    def _init_site_worker(prior_g):
        global _DEM_ARRAYS_FOR_SITE
        _DEM_ARRAYS_FOR_SITE = load_dem_arrays()

    results = {}
    with ProcessPoolExecutor(max_workers=min(workers, 20), initializer=_init_site_worker, initargs=(prior_global,)) as pool:
        futs = {pool.submit(process_one_scene, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            sid = futs[fut]
            results[sid] = fut.result()

    ordered_sites = [results[sid] for sid in sids]

    # Protected file integrity verification
    prot_after = snapshot_protected(scenes_root)
    changed_protected = [k for k in prot_before if prot_before[k] != prot_after.get(k)]
    log(f"protected files changed count: {len(changed_protected)}")
    assert not changed_protected, f"Protected files modified: {changed_protected}"

    # Summary JSON
    summary = {
        "version": VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - _T0, 1),
        "scenes_root": str(scenes_root),
        "n_scenes": len(ordered_sites),
        "global_fallback_prior": prior_global,
        "consistency_check": consistency,
        "protected_files_integrity": {
            "n_files_checked": len(prot_before),
            "n_changed": 0,
            "protected_names": PROTECTED_NAMES + ["manifest_20sites.json"],
        },
        "data_coverage_notes": {
            "merge_extra_on_covered": bool(args.merge_extra_on_covered),
            "data_source_policy": "10 parquet-covered sites use official scenes20_10hz_radar_agl.parquet flag==0 in-box frames; 10 previously zero-site_id sites recover cleaned flag==0 in-box sorties from full 83,128 lift DB trajectories_lift.",
            "parquet_10_sites": parquet_sids,
            "parquet_zero_flight_10_sites": missing_pq_sids,
            "min_frames_per_flight": args.min_frames_per_flight,
            "merge_extra_on_covered": bool(args.merge_extra_on_covered),
            "metric_conventions": {
                "pred_agl": "true_agl_zgrid_m - s(x,y); true_agl = radar_alt_clean_m (flag==0, in-box)",
                "fp_pct": "100 * P(pred_agl < 0 and radar_alt_clean_m >= 1.0) [percent]",
                "grid_covered_pct": "percent of 3m grid nodes with radar_weight_3m >= threshold",
                "empirical_3m_covered_mae": "MAE on test frames with bilinear radar_weight_3m >= 0.2 (N_smooth >= 0.5)",
            },
        },
        "sites": ordered_sites,
    }
    # Bundle (paths relative to zhushan_env so tar -xzf -C zhushan_env lands correctly on 14)
    bundle_path = Path(args.bundle)
    sha_path = Path(args.sha256_file)
    bundle_tmp = bundle_path.with_name(bundle_path.name + ".tmp")
    sha_tmp = sha_path.with_name(sha_path.name + ".tmp")
    rel_files = []
    for sid in sids:
        for fn in OUT_NAMES:
            rel_files.append(f"scenes_20/{sid}/{fn}")
    rel_files.append("scenes_20_elev_v24_summary.json")
    rel_files.append("build_scenes20_elev_v24.py")
    summary["bundle"] = {
        "bundle_path": str(bundle_path),
        "sha256_manifest_path": str(sha_path),
        "n_files_in_bundle": len(rel_files),
        "bundle_member_root": "zhushan_env/ (tar -xzf <bundle> -C /data/bamboo_mujoco_sim/zhushan_env)",
        "note": "bundle SHA256 and byte size are recorded in E1_scenes20_build_report.md and external SHA256 file",
    }
    summary_path = zhushan_dir / "scenes_20_elev_v24_summary.json"
    atomic_write_json(summary_path, summary)
    for rf in rel_files:
        assert (zhushan_dir / rf).exists(), f"missing bundle member {rf}"

    with tarfile.open(bundle_tmp, "w:gz") as tf:
        for rf in rel_files:
            tf.add(zhushan_dir / rf, arcname=rf)
    os.replace(bundle_tmp, bundle_path)
    sha_lines = [f"{sha256_file(zhushan_dir / rf)}  {rf}" for rf in rel_files]
    sha_tmp.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    os.replace(sha_tmp, sha_path)
    with tarfile.open(bundle_path, "r:gz") as tf:
        members = tf.getnames()
        assert sorted(members) == sorted(rel_files), (len(members), len(rel_files))

    diag = {
        "bundle_size_bytes": bundle_path.stat().st_size,
        "bundle_sha256": sha256_file(bundle_path),
        "sha256_file_sha256": sha256_file(sha_path),
        "consistency": consistency,
        "protected_changed": changed_protected,
        "elapsed_s": round(time.time() - _T0, 1),
    }
    (cache_dir / "final_diag.json").write_text(json.dumps(diag, indent=2))
    log(f"ALL DONE in {time.time() - _T0:.1f}s; bundle={bundle_path} ({bundle_path.stat().st_size} bytes)")


_GLOBAL_DEM_ONCE = None


def load_dem_once_global():
    global _GLOBAL_DEM_ONCE
    if _GLOBAL_DEM_ONCE is None:
        _GLOBAL_DEM_ONCE = load_dem_arrays()
    return _GLOBAL_DEM_ONCE


if __name__ == "__main__":
    main()
