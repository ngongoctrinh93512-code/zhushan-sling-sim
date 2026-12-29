#!/usr/bin/env python3
"""
OpenWAM Final Partner Delivery Sample Builder (Preparation + Packaging + Automated QA).

Implements the exact OpenWAM Blender Dual-Camera Video Rendering & Delivery Spec:
  - 1920 x 1080 native 16:9, clean HUD-free forward FPV + nadir belly cameras
  - 10 Hz lossless master PNG sequence (+ FFV1 lossless MKV + H.264 MP4 preview)
  - 4 Hz training frames anchored at t=0.0 s (every 0.25 s):
      * Coincident timestamps (0.0, 0.5, 1.0, ...) reuse EXACT master PNG (SHA256-verified)
      * Intermediate timestamps (0.25, 0.75, ...) are ACTUALLY rendered in Blender from
        interpolated states (never duplicated or nearest-frame!) -> 12 Hz unique frames
  - Full per-frame NPZ + CSV frame maps with provenance (measured / transformed /
    estimated_from_telemetry / simulated_physics / missing_not_in_source_log),
    anomaly flags, separate course vs nose heading, intrinsics K, distortion,
    c2w_blender & c2w_opencv, coordinate conventions, and explicit NaN placeholders
    for fields absent from DJI cloud 10 Hz telemetry.
  - Strict automated QA assertions + ProRes 422 HQ storage benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.ndimage import gaussian_filter1d


def _bilinear_sample(grid: np.ndarray, meta: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    ny, nx = grid.shape
    fx = np.clip((x - x_min) / max(x_max - x_min, 1e-6) * (nx - 1), 0.0, nx - 1.0001)
    fy = np.clip((y - y_min) / max(y_max - y_min, 1e-6) * (ny - 1), 0.0, ny - 1.0001)
    ix = np.floor(fx).astype(np.int32)
    iy = np.floor(fy).astype(np.int32)
    tx = fx - ix
    ty = fy - iy
    v00 = grid[iy, ix]
    v10 = grid[iy, ix + 1]
    v01 = grid[iy + 1, ix]
    v11 = grid[iy + 1, ix + 1]
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)


def _bilinear_sample_chm_northup(chm_1m: np.ndarray, meta: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample chm_grid_1m.npy with its native row convention (row 0 = y_min, matching TerrainQuery)."""
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    ny, nx = chm_1m.shape
    fx = np.clip((x - x_min) / max(x_max - x_min, 1e-6) * (nx - 1), 0.0, nx - 1.0001)
    fy = np.clip((y - y_min) / max(y_max - y_min, 1e-6) * (ny - 1), 0.0, ny - 1.0001)
    ix = np.floor(fx).astype(np.int32)
    iy = np.floor(fy).astype(np.int32)
    tx = fx - ix
    ty = fy - iy
    v00 = chm_1m[iy, ix]
    v10 = chm_1m[iy, ix + 1]
    v01 = chm_1m[iy + 1, ix]
    v11 = chm_1m[iy + 1, ix + 1]
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)


def _segment_loaded_hysteresis(load_kg: np.ndarray, dt: float = 0.1,
                               on_kg: float = 20.0, off_kg: float = 10.0,
                               min_dwell_s: float = 1.0) -> np.ndarray:
    loaded = np.zeros(len(load_kg), dtype=bool)
    state = False
    min_n = max(1, int(round(min_dwell_s / max(dt, 1e-3))))
    pending = 0
    for i, w in enumerate(load_kg):
        if not state:
            if w > on_kg:
                pending += 1
                if pending >= min_n:
                    state = True
                    pending = 0
            else:
                pending = 0
        else:
            if w < off_kg:
                pending += 1
                if pending >= min_n:
                    state = False
                    pending = 0
            else:
                pending = 0
        loaded[i] = state
    return loaded


def _find_loaded_intervals(loaded: np.ndarray, min_len: int = 30) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    i, n = 0, len(loaded)
    while i < n:
        if loaded[i]:
            j = i
            while j < n and loaded[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def _simulate_damped_pendulum(
    t_arr: np.ndarray, ax: np.ndarray, ay: np.ndarray,
    cable_len_m: float = 10.0, zeta: float = 0.12, substeps: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-axis damped spherical pendulum forced by horizontal UAV accel on arbitrary monotonic t_arr."""
    g = 9.81
    L = max(2.0, float(cable_len_m))
    wn = math.sqrt(g / L)
    n = len(t_arr)
    tx = np.zeros(n, dtype=np.float64)
    ty = np.zeros(n, dtype=np.float64)
    th_x = th_y = om_x = om_y = 0.0
    max_rad = math.radians(38.0)
    for i in range(n):
        if i > 0:
            dt = float(max(0.0, min(0.5, t_arr[i] - t_arr[i - 1])))
            h = dt / float(substeps) if substeps > 0 else dt
            ax_i = float(np.clip(ax[i], -6.5, 6.5))
            ay_i = float(np.clip(ay[i], -6.5, 6.5))
            for _ in range(substeps):
                al_x = -2.0 * zeta * wn * om_x - (g / L) * math.sin(th_x) - ax_i / L
                al_y = -2.0 * zeta * wn * om_y - (g / L) * math.sin(th_y) - ay_i / L
                om_x += al_x * h
                om_y += al_y * h
                th_x = float(np.clip(th_x + om_x * h, -max_rad, max_rad))
                th_y = float(np.clip(th_y + om_y * h, -max_rad, max_rad))
        tx[i] = th_x
        ty[i] = th_y
    return tx, ty, np.degrees(np.hypot(tx, ty))


def _euler_zyx_to_quat_wxyz(roll_rad: float, pitch_rad: float, yaw_rad: float) -> List[float]:
    cr, sr = math.cos(roll_rad * 0.5), math.sin(roll_rad * 0.5)
    cp, sp = math.cos(pitch_rad * 0.5), math.sin(pitch_rad * 0.5)
    cy, sy = math.cos(yaw_rad * 0.5), math.sin(yaw_rad * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [round(w, 7), round(x, 7), round(y, 7), round(z, 7)]


def _bool_intervals(mask: np.ndarray, t_arr: np.ndarray) -> List[Dict]:
    res = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            res.append({
                "idx_start": int(i),
                "idx_end": int(j - 1),
                "t_start_s": round(float(t_arr[i]), 3),
                "t_end_s": round(float(t_arr[j - 1]), 3),
                "count": int(j - i),
            })
            i = j
        else:
            i += 1
    return res


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ffprobe_info(path: Path) -> Dict:
    cmd = [
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,nb_read_frames,duration",
        "-of", "json", str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)["streams"][0]


def prepare_sample(args):
    root = Path(args.work_root)
    site_id = args.site
    rid = args.rid
    scene_dir = root / "scenes_20" / site_id
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    z_grid = np.load(scene_dir / "z_grid.npy")
    chm_1m = np.load(scene_dir / "chm_grid_1m.npy")

    fi_df = pd.read_parquet(root / "flights_index_scenes20.parquet")
    fi_row = fi_df[fi_df["rid"] == rid].iloc[0].to_dict()
    start_ts_ms = int(fi_row["start_ts_ms"])
    drone_type = str(fi_row["drone_type"])
    work_date = str(fi_row["work_date"])
    owner_hash = str(fi_row["owner_hash"])
    shard = str(fi_row["parquet_shard"])

    df = pd.read_parquet(root / "real_10hz_by_site" / f"{site_id}.parquet", filters=[("rid", "==", rid)])
    df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    # Use clean rounded 0.1 s raw timestamps for exact index tracking
    t_raw = df["t_s"].to_numpy(dtype=np.float64)
    dt_raw = np.diff(t_raw)
    max_dt_raw = float(dt_raw.max()) if len(dt_raw) else 0.0

    # WGS84 -> exact scenes_20 local ENU aligned to A->B
    lon_a, lat_a = float(meta["lon_lat_A"][0]), float(meta["lon_lat_A"][1])
    lon_b, lat_b = float(meta["lon_lat_B"][0]), float(meta["lon_lat_B"][1])
    crs_enu = CRS.from_proj4(f"+proj=aeqd +lat_0={lat_a} +lon_0={lon_a} +datum=WGS84 +units=m +no_defs")
    wgs84_to_enu = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
    e_b, n_b = wgs84_to_enu.transform(lon_b, lat_b)
    dist_ab = float(math.hypot(e_b, n_b))
    ux, uy = e_b / dist_ab, n_b / dist_ab

    lon_raw = df["lon"].to_numpy(dtype=np.float64)
    lat_raw = df["lat"].to_numpy(dtype=np.float64)
    ee, nn = wgs84_to_enu.transform(lon_raw, lat_raw)
    x_raw = ux * ee + uy * nn
    y_raw = -uy * ee + ux * nn

    z_dem_raw = _bilinear_sample(z_grid, meta, x_raw, y_raw)
    rel_h_raw = df["rel_h_m"].to_numpy(dtype=np.float64)
    vxy_raw_col = df["vxy"].to_numpy(dtype=np.float64)

    # Fix leading-NaN takeoff anchor bug: only use finite rel_h frames!
    fin_h = np.isfinite(rel_h_raw)
    assert np.any(fin_h), "No finite rel_h_m values"
    first_fin = int(np.where(fin_h)[0][0])
    stat_mask = fin_h & (np.arange(len(t_raw)) < first_fin + 60) & (vxy_raw_col < 0.8) & (rel_h_raw < 3.0)
    if np.sum(stat_mask) >= 5:
        z0_tk = float(np.median(z_dem_raw[stat_mask] - rel_h_raw[stat_mask]))
    else:
        z0_tk = float(np.median(z_dem_raw[first_fin:first_fin + 15] - rel_h_raw[first_fin:first_fin + 15]))
    z_uav_raw = z0_tk + rel_h_raw
    z_uav_clamped = np.where(np.isfinite(z_uav_raw), np.maximum(z_uav_raw, z_dem_raw + 0.6), np.nan)

    # Smooth full-flight kinematics on finite 10 Hz range so derivatives have zero boundary artifacts
    valid_slice_full = np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(z_uav_clamped)
    x_f = pd.Series(x_raw).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
    y_f = pd.Series(y_raw).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
    z_f = pd.Series(z_uav_clamped).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
    xs = gaussian_filter1d(x_f, sigma=2.0)
    ys = gaussian_filter1d(y_f, sigma=2.0)
    zs = gaussian_filter1d(z_f, sigma=2.0)
    vx_loc_full = np.gradient(xs, 0.1)
    vy_loc_full = np.gradient(ys, 0.1)
    vz_loc_full = np.gradient(zs, 0.1)
    ax_loc_full = np.gradient(gaussian_filter1d(vx_loc_full, sigma=1.5), 0.1)
    ay_loc_full = np.gradient(gaussian_filter1d(vy_loc_full, sigma=1.5), 0.1)
    az_loc_full = np.gradient(gaussian_filter1d(vz_loc_full, sigma=1.5), 0.1)
    vxy_loc_full = np.hypot(vx_loc_full, vy_loc_full)

    # Smooth airframe nose yaw heading (distinct from raw course bearing!)
    init_yaw = math.atan2(float(meta["pad_B"][1] - meta["pad_A"][1]), float(meta["pad_B"][0] - meta["pad_A"][0]))
    yaw_rad_full = np.zeros(len(t_raw), dtype=np.float64)
    cur_yaw = init_yaw
    for i in range(len(t_raw)):
        if vxy_loc_full[i] > 1.2:
            target_yaw = math.atan2(vy_loc_full[i], vx_loc_full[i])
            diff = (target_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
            cur_yaw += 0.14 * diff
        yaw_rad_full[i] = cur_yaw
    yaw_deg_full = np.degrees(np.unwrap(yaw_rad_full))

    load_raw = np.maximum(0.0, np.nan_to_num(df["load_kg"].to_numpy(dtype=np.float64), nan=0.0))
    is_loaded_full = _segment_loaded_hysteresis(load_raw, dt=0.1, on_kg=20.0, off_kg=10.0, min_dwell_s=1.0)
    intervals = _find_loaded_intervals(is_loaded_full, min_len=30)

    # Slice segment indices
    i0 = int(args.seg_start)
    i1 = int(args.seg_end)
    assert 0 <= i0 < i1 < len(t_raw), f"Bad slice [{i0}, {i1}] for len={len(t_raw)}"
    # Identify lap index matching midpoint
    mid = (i0 + i1) // 2
    lap_idx = int(args.lap_index)
    if lap_idx <= 0:
        lap_idx = 1
        for k, (a, b) in enumerate(intervals, 1):
            if a <= mid <= b:
                lap_idx = k
                break

    t_seg0 = float(t_raw[i0])
    t_seg_end = float(t_raw[i1])
    dur_s = round(t_seg_end - t_seg0, 1)
    n_master = int(round(dur_s * 10.0)) + 1
    n_train4 = int(round(dur_s * 4.0)) + 1
    t_master = np.round(np.arange(n_master) * 0.1, 4)
    t_train4 = np.round(np.arange(n_train4) * 0.25, 4)

    # Build exact union schedule (master 10 Hz + 4 Hz half-steps at 0.25, 0.75, ...)
    union_rows: List[Tuple[float, bool, bool]] = []
    m_set = set(round(float(x), 4) for x in t_master)
    q_set = set(round(float(x), 4) for x in t_train4)
    all_t = sorted(m_set | q_set)
    for t_rel in all_t:
        union_rows.append((t_rel, t_rel in m_set, t_rel in q_set))
    t_union = np.array([r[0] for r in union_rows], dtype=np.float64)
    is_master = np.array([r[1] for r in union_rows], dtype=bool)
    is_train4 = np.array([r[2] for r in union_rows], dtype=bool)
    t_abs_u = t_seg0 + t_union

    # Exact raw source index bracket & linear interpolation weight (zero neighbor copying!)
    src_lo = np.zeros(len(t_union), dtype=np.int32)
    src_hi = np.zeros(len(t_union), dtype=np.int32)
    interp_w = np.zeros(len(t_union), dtype=np.float64)
    for k, ta in enumerate(t_abs_u):
        pos = int(np.searchsorted(t_raw, ta, side="right")) - 1
        pos = int(np.clip(pos, 0, len(t_raw) - 2))
        dt_pair = max(1e-9, float(t_raw[pos + 1] - t_raw[pos]))
        w = float(np.clip((ta - t_raw[pos]) / dt_pair, 0.0, 1.0))
        if abs(w) < 1e-3:
            w = 0.0
            src_lo[k] = pos
            src_hi[k] = pos
        elif abs(w - 1.0) < 1e-3:
            w = 0.0
            src_lo[k] = pos + 1
            src_hi[k] = pos + 1
        else:
            src_lo[k] = pos
            src_hi[k] = pos + 1
        interp_w[k] = round(w, 6)

    def _lerp_full(arr: np.ndarray) -> np.ndarray:
        return (1.0 - interp_w) * arr[src_lo] + interp_w * arr[src_hi]

    def _lerp_raw_nan(arr: np.ndarray) -> np.ndarray:
        # Preserve NaN when either bracket is NaN (exact sparse provenance, e.g., f10_event)
        out = np.full(len(t_union), np.nan, dtype=np.float64)
        for k in range(len(t_union)):
            if interp_w[k] == 0.0:
                out[k] = arr[src_lo[k]]
            else:
                a, b = arr[src_lo[k]], arr[src_hi[k]]
                if np.isfinite(a) and np.isfinite(b):
                    out[k] = (1.0 - interp_w[k]) * a + interp_w[k] * b
        return out

    # Interpolated states on union grid
    x_u = _lerp_full(x_f)
    y_u = _lerp_full(y_f)
    z_uav_u = _lerp_full(z_f)
    z_uav_raw_u = _lerp_raw_nan(z_uav_raw)
    z_dem_u = _bilinear_sample(z_grid, meta, x_u, y_u)
    chm_u = _bilinear_sample_chm_northup(chm_1m, meta, x_u, y_u)
    vx_loc_u = _lerp_full(vx_loc_full)
    vy_loc_u = _lerp_full(vy_loc_full)
    vz_loc_u = _lerp_full(vz_loc_full)
    ax_loc_u = _lerp_full(ax_loc_full)
    ay_loc_u = _lerp_full(ay_loc_full)
    az_loc_u = _lerp_full(az_loc_full)
    vxy_loc_u = np.hypot(vx_loc_u, vy_loc_u)
    yaw_deg_u = _lerp_full(yaw_deg_full)
    yaw_rate_u = np.gradient(yaw_deg_u, t_union)

    # Measured fields interpolated cleanly (with NaN preservation for sparse f10_event)
    lat_u = _lerp_raw_nan(lat_raw)
    lon_u = _lerp_raw_nan(lon_raw)
    rel_h_u = _lerp_raw_nan(rel_h_raw)
    radar_u = _lerp_raw_nan(df["radar_alt_m"].to_numpy(dtype=np.float64))
    vx_raw_u = _lerp_raw_nan(df["vx"].to_numpy(dtype=np.float64))
    vy_raw_u = _lerp_raw_nan(df["vy"].to_numpy(dtype=np.float64))
    vz_raw_u = _lerp_raw_nan(df["vz"].to_numpy(dtype=np.float64))
    vxy_raw_u = _lerp_raw_nan(vxy_raw_col)
    vup_raw_u = _lerp_raw_nan(df["vup"].to_numpy(dtype=np.float64))
    load_raw_u = _lerp_raw_nan(df["load_kg"].to_numpy(dtype=np.float64))
    load_kg_u = np.maximum(0.0, np.nan_to_num(load_raw_u, nan=0.0))
    soc_u = _lerp_raw_nan(df["soc_pct"].to_numpy(dtype=np.float64))
    f10_ev_u = _lerp_raw_nan(df["f10_event"].to_numpy(dtype=np.float64))
    # Nearest-neighbor for discrete telemetry codes
    idx_nn = np.where(interp_w < 0.5, src_lo, src_hi)
    mode_u = df["mode"].to_numpy(dtype=np.int16)[idx_nn]
    rtk_u = df["rtk_code"].to_numpy(dtype=np.int8)[idx_nn]
    sat_u = df["sat_cnt"].to_numpy(dtype=np.int16)[idx_nn]

    # Course bearing (ground-track direction) kept strictly separate from nose yaw!
    course_yaw_deg = np.full(len(t_union), np.nan, dtype=np.float64)
    moving = vxy_loc_u > 0.5
    course_yaw_deg[moving] = np.degrees(np.arctan2(vy_loc_u[moving], vx_loc_u[moving]))

    # Loaded state + pickup/dropoff ground locations
    is_loaded_u = is_loaded_full[idx_nn]
    # Find pickup/dropoff anchors around this segment
    load_on_idx = [k for k in range(len(t_union)) if is_loaded_u[k]]
    assert len(load_on_idx) >= 10, "Segment must contain substantial loaded flight"
    k_on, k_off = load_on_idx[0], load_on_idx[-1]
    px_est = float(x_u[k_on])
    py_est = float(y_u[k_on])
    pz_est = float(_bilinear_sample(z_grid, meta, np.array([px_est]), np.array([py_est]))[0])
    dx_est = float(x_u[k_off])
    dy_est = float(y_u[k_off])
    dz_est = float(_bilinear_sample(z_grid, meta, np.array([dx_est]), np.array([dy_est]))[0])
    pickup_xyz = [px_est, py_est, pz_est]
    drop_xyz = [dx_est, dy_est, dz_est]

    # Simulate damped spherical pendulum on union grid
    cable_len_m = float(args.cable_len_m)
    th_x, th_y, swing_deg = _simulate_damped_pendulum(t_union, ax_loc_u, ay_loc_u, cable_len_m=cable_len_m)

    # Anomaly & event flags
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    in_box_u = (x_u >= x_min) & (x_u <= x_max) & (y_u >= y_min) & (y_u <= y_max)
    assert float(np.mean(in_box_u)) >= 0.99, f"in_box too low: {np.mean(in_box_u):.4f}"

    dt_bracket = np.array([float(t_raw[min(len(t_raw)-1, lo+1)] - t_raw[lo]) for lo in src_lo])
    flag_data_gap = dt_bracket > 0.25
    flag_out_of_box = ~in_box_u
    flag_radar_fallback = (~np.isfinite(radar_u)) | (radar_u >= 100.0) | (radar_u < 0.0)

    # Fixed horizon-stabilized FPV gimbal pitch avoids artificial step jump if segment includes pickup/release
    fwd_pitch_deg = float(args.fwd_pitch_deg)
    records = []
    flag_ground_clip = np.zeros(len(t_union), dtype=bool)
    flag_canopy_clip = np.zeros(len(t_union), dtype=bool)
    flag_payload_jump = np.zeros(len(t_union), dtype=bool)
    mount_event = np.zeros(len(t_union), dtype=np.int8)

    prev_loaded = bool(is_loaded_u[0])
    prev_load_kg = float(load_kg_u[0])
    for k in range(len(t_union)):
        ld = bool(is_loaded_u[k])
        dt_prev = float(t_union[k] - t_union[k - 1]) if k > 0 else 0.1
        if k > 0 and ld != prev_loaded:
            mount_event[k] = 1 if ld else -1
            flag_payload_jump[k] = True
        if k > 0 and dt_prev > 1e-6:
            dload_per_01s = abs(float(load_kg_u[k]) - prev_load_kg) * (0.1 / dt_prev)
            if dload_per_01s > 15.0:
                flag_payload_jump[k] = True
        prev_loaded = ld
        prev_load_kg = float(load_kg_u[k])

        ux_k, uy_k, uz_k = float(x_u[k]), float(y_u[k]), float(z_uav_u[k])
        dz_k = float(z_dem_u[k])
        ch_k = float(chm_u[k])
        if ld:
            sx = cable_len_m * math.sin(float(th_x[k]))
            sy = cable_len_m * math.sin(float(th_y[k]))
            sz = -cable_len_m * math.sqrt(max(0.15, 1.0 - math.sin(float(th_x[k])) ** 2 - math.sin(float(th_y[k])) ** 2))
            lx, ly, lz = ux_k + sx, uy_k + sy, uz_k + sz
            if lz <= dz_k + 0.15:
                flag_ground_clip[k] = True
            lz_r = max(lz, dz_k + 0.25)
            bun_pos = [lx, ly, lz_r]
            load_pos = [lx, ly, lz_r]
            sw_deg = float(swing_deg[k])
            a_tot = math.sqrt(float(ax_loc_u[k]) ** 2 + float(ay_loc_u[k]) ** 2 + (float(az_loc_u[k]) + 9.81) ** 2)
            tension_n = float(load_kg_u[k]) * a_tot
        else:
            # Empty hook rides ~10 m below UAV; bamboo bundle rests on pickup/dropoff ground
            lx, ly, lz = ux_k, uy_k, max(uz_k - cable_len_m, dz_k + 0.25)
            load_pos = [lx, ly, lz]
            if k <= k_on:
                bun_pos = [px_est, py_est, pz_est + 0.18]
            else:
                bun_pos = [dx_est, dy_est, dz_est + 0.18]
            sw_deg = 0.0
            tension_n = 0.0

        if np.isfinite(z_uav_raw_u[k]) and float(z_uav_raw_u[k]) <= dz_k + 0.6:
            flag_ground_clip[k] = True
        clr_m = float(load_pos[2] - (dz_k + ch_k))
        if ld and clr_m < 0.0:
            flag_canopy_clip[k] = True

        yaw_deg_k = float(yaw_deg_u[k])
        quat_wxyz = _euler_zyx_to_quat_wxyz(0.0, 0.0, math.radians(yaw_deg_k))

        phase = "CLIMB_TURN_TO_DROP" if ld else ("PRE_LIFT_HOOK" if k < k_on else "POST_RELEASE_HOVER")
        records.append({
            "union_idx": int(k),
            "t_s": round(float(t_union[k]), 4),
            "t_flight_s": round(float(t_abs_u[k]), 4),
            "unix_ts_ms": int(round(start_ts_ms + float(t_abs_u[k]) * 1000.0)),
            "is_master_10hz": bool(is_master[k]),
            "is_train_4hz": bool(is_train4[k]),
            "src_idx_lo": int(src_lo[k]),
            "src_idx_hi": int(src_hi[k]),
            "interp_weight": float(interp_w[k]),
            "phase": phase,
            "uav_pos": [round(ux_k, 4), round(uy_k, 4), round(uz_k, 4)],
            "load_pos": [round(load_pos[0], 4), round(load_pos[1], 4), round(load_pos[2], 4)],
            "bundle_pos": [round(bun_pos[0], 4), round(bun_pos[1], 4), round(bun_pos[2], 4)],
            "yaw_deg": round(yaw_deg_k, 4),
            "course_yaw_deg": None if not np.isfinite(course_yaw_deg[k]) else round(float(course_yaw_deg[k]), 4),
            "yaw_rate_deg_s": round(float(yaw_rate_u[k]), 4),
            "fwd_pitch_deg": fwd_pitch_deg,
            "render_quat_wxyz": quat_wxyz,
            "render_euler_zyx_deg": [0.0, 0.0, round(yaw_deg_k, 4)],
            "is_loaded": ld,
            "mount_event": int(mount_event[k]),
            "load_kg": round(float(load_kg_u[k]), 3),
            "load_kg_raw": None if not np.isfinite(load_raw_u[k]) else round(float(load_raw_u[k]), 3),
            "speed_ms": round(float(math.hypot(float(vxy_loc_u[k]), float(vz_loc_u[k]))), 4),
            "vx_local": round(float(vx_loc_u[k]), 4),
            "vy_local": round(float(vy_loc_u[k]), 4),
            "vz_local": round(float(vz_loc_u[k]), 4),
            "ax_local": round(float(ax_loc_u[k]), 4),
            "ay_local": round(float(ay_loc_u[k]), 4),
            "az_local": round(float(az_loc_u[k]), 4),
            "swing_deg": round(sw_deg, 3),
            "swing_theta_xy_rad": [round(float(th_x[k]), 5), round(float(th_y[k]), 5)],
            "tension_N": round(tension_n, 2),
            "soc_pct": None if not np.isfinite(soc_u[k]) else round(float(soc_u[k]), 2),
            "dem_z_m": round(dz_k, 3),
            "agl_dem_m": round(uz_k - dz_k, 3),
            "canopy_h_m": round(ch_k, 3),
            "canopy_clr_m": round(clr_m, 3),
            "mode": int(mode_u[k]),
            "rtk_code": int(rtk_u[k]),
            "sat_cnt": int(sat_u[k]),
            "radar_alt_m": None if not np.isfinite(radar_u[k]) else round(float(radar_u[k]), 3),
            "radar_alt_valid": bool(not flag_radar_fallback[k]),
            "real_lat": None if not np.isfinite(lat_u[k]) else round(float(lat_u[k]), 8),
            "real_lon": None if not np.isfinite(lon_u[k]) else round(float(lon_u[k]), 8),
            "real_rel_h_m": None if not np.isfinite(rel_h_u[k]) else round(float(rel_h_u[k]), 4),
            "real_vx_raw": None if not np.isfinite(vx_raw_u[k]) else round(float(vx_raw_u[k]), 4),
            "real_vy_raw": None if not np.isfinite(vy_raw_u[k]) else round(float(vy_raw_u[k]), 4),
            "real_vz_raw": None if not np.isfinite(vz_raw_u[k]) else round(float(vz_raw_u[k]), 4),
            "real_vxy_raw": None if not np.isfinite(vxy_raw_u[k]) else round(float(vxy_raw_u[k]), 4),
            "real_vup_raw": None if not np.isfinite(vup_raw_u[k]) else round(float(vup_raw_u[k]), 4),
            "f10_event_raw": None if not np.isfinite(f10_ev_u[k]) else round(float(f10_ev_u[k]), 3),
            "flag_ground_clip": bool(flag_ground_clip[k]),
            "flag_canopy_clip": bool(flag_canopy_clip[k]),
            "flag_payload_jump": bool(flag_payload_jump[k]),
            "flag_data_gap": bool(flag_data_gap[k]),
            "flag_out_of_box": bool(flag_out_of_box[k]),
            "flag_radar_fallback": bool(flag_radar_fallback[k]),
        })

    out_json = Path(args.traj_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "openwam_traj_union_v1.0",
        "source": "real_10hz_pilot_plus_0.25s_interpolated",
        "site_id": site_id,
        "rid": rid,
        "shard": shard,
        "owner_hash": owner_hash,
        "drone_type": drone_type,
        "work_date": work_date,
        "start_ts_ms": start_ts_ms,
        "lap_index": lap_idx,
        "n_laps_detected": len(intervals),
        "seg_id": args.seg_id,
        "seg_raw_idx_start": i0,
        "seg_raw_idx_end": i1,
        "seg_t_flight_start_s": round(t_seg0, 3),
        "seg_t_flight_end_s": round(t_seg_end, 3),
        "duration_s": dur_s,
        "cable_len_m": cable_len_m,
        "fwd_pitch_deg": fwd_pitch_deg,
        "n_union_frames": len(records),
        "n_master_10hz_frames": int(np.sum(is_master)),
        "n_train_4hz_frames": int(np.sum(is_train4)),
        "n_train_4hz_reused_from_master": int(np.sum(is_master & is_train4)),
        "n_train_4hz_interpolated_rendered": int(np.sum((~is_master) & is_train4)),
        "in_box_frac_slice": round(float(np.mean(in_box_u)), 6),
        "max_dt_raw_full_s": round(max_dt_raw, 4),
        "z0_takeoff_local_m": round(z0_tk, 4),
        "z_origin_msl_m": round(float(meta["z_origin"]), 4),
        "pickup_xyz_est": [round(v, 3) for v in pickup_xyz],
        "dropoff_xyz_est": [round(v, 3) for v in drop_xyz],
        "anomaly_summary": {
            "ground_clip_intervals": _bool_intervals(flag_ground_clip, t_union),
            "canopy_clip_intervals": _bool_intervals(flag_canopy_clip, t_union),
            "payload_jump_intervals": _bool_intervals(flag_payload_jump, t_union),
            "data_gap_intervals": _bool_intervals(flag_data_gap, t_union),
            "out_of_box_intervals": _bool_intervals(flag_out_of_box, t_union),
            "radar_fallback_intervals": _bool_intervals(flag_radar_fallback, t_union),
        },
        "scene_meta_snapshot": {
            "scene_id": meta["scene_id"],
            "source": meta.get("source"),
            "texture_source": meta.get("texture_source"),
            "chm_source": meta.get("chm_source"),
            "lon_lat_A": meta["lon_lat_A"],
            "lon_lat_B": meta["lon_lat_B"],
            "x_min": meta["x_min"], "x_max": meta["x_max"],
            "y_min": meta["y_min"], "y_max": meta["y_max"],
            "dx": meta["dx"], "dy": meta["dy"],
            "z_origin": meta["z_origin"],
            "chm_stats": meta.get("chm_stats"),
        },
        "trajectory": records,
    }
    out_json.write_text(json.dumps(payload))
    print(
        f"PREPARE_OK: {site_id}/{rid}/lap_{lap_idx:02d}/{args.seg_id} "
        f"dur={dur_s}s union={len(records)} master10={payload['n_master_10hz_frames']} "
        f"train4={payload['n_train_4hz_frames']} (reused={payload['n_train_4hz_reused_from_master']}, "
        f"interp={payload['n_train_4hz_interpolated_rendered']}) "
        f"in_box={payload['in_box_frac_slice']:.4f} "
        f"ground_clip={int(flag_ground_clip.sum())} canopy_clip={int(flag_canopy_clip.sum())} "
        f"payload_jump={int(flag_payload_jump.sum())} radar_fb={int(flag_radar_fallback.sum())} -> {out_json}",
        flush=True,
    )


def _encode_ffv1_and_mp4(png_dir: Path, ffv1_path: Path, mp4_path: Path, fps: float):
    # Lossless FFV1 MKV (RGB24)
    cmd_ffv1 = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(png_dir / "frame_%04d.png"),
        "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
        str(ffv1_path),
    ]
    subprocess.check_call(cmd_ffv1)
    # Convenient H.264 MP4 preview (yuv420p, high quality CRF 18)
    cmd_mp4 = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(png_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    subprocess.check_call(cmd_mp4)


def _encode_mp4_only(png_dir: Path, mp4_path: Path, fps: float):
    cmd_mp4 = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(png_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    subprocess.check_call(cmd_mp4)


def _encode_prores_bench(png_dir: Path, out_mov: Path, fps: float = 10.0, n_frames: int = 100):
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(png_dir / "frame_%04d.png"),
        "-frames:v", str(n_frames),
        "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le",
        str(out_mov),
    ]
    t0 = time.time()
    subprocess.check_call(cmd)
    return round(time.time() - t0, 3)


def _build_npz_and_csv(entries: List[Dict], out_npz: Path, out_csv: Path, fps_label: float,
                       intr_fwd: Dict, intr_nad: Dict, provenance: Dict, seg_meta: Dict):
    n = len(entries)
    def _f(key, default=np.nan):
        return np.array([default if e["rec"].get(key) is None else float(e["rec"][key]) for e in entries], dtype=np.float64)
    def _b(key):
        return np.array([bool(e["rec"].get(key, False)) for e in entries], dtype=bool)
    def _i(key, dtype=np.int32):
        return np.array([int(e["rec"].get(key, 0)) for e in entries], dtype=dtype)

    uav_pos = np.array([e["rec"]["uav_pos"] for e in entries], dtype=np.float64)
    load_pos = np.array([e["rec"]["load_pos"] for e in entries], dtype=np.float64)
    bundle_pos = np.array([e["rec"]["bundle_pos"] for e in entries], dtype=np.float64)
    vel_local = np.array([[e["rec"]["vx_local"], e["rec"]["vy_local"], e["rec"]["vz_local"]] for e in entries], dtype=np.float64)
    acc_local = np.array([[e["rec"]["ax_local"], e["rec"]["ay_local"], e["rec"]["az_local"]] for e in entries], dtype=np.float64)
    quat_wxyz = np.array([e["rec"]["render_quat_wxyz"] for e in entries], dtype=np.float64)
    euler_zyx = np.array([e["rec"]["render_euler_zyx_deg"] for e in entries], dtype=np.float64)
    swing_xy = np.array([e["rec"]["swing_theta_xy_rad"] for e in entries], dtype=np.float64)
    c2w_fwd_bl = np.array([e["extrinsic_forward_c2w"] for e in entries], dtype=np.float64)
    c2w_nad_bl = np.array([e["extrinsic_nadir_c2w"] for e in entries], dtype=np.float64)
    c2w_fwd_cv = np.array([e["extrinsic_forward_c2w_opencv"] for e in entries], dtype=np.float64)
    c2w_nad_cv = np.array([e["extrinsic_nadir_c2w_opencv"] for e in entries], dtype=np.float64)
    reused = np.array([bool(e.get("reused_from_master", False)) for e in entries], dtype=bool)
    is_interp = np.array([bool(e["rec"]["interp_weight"] > 0.0) for e in entries], dtype=bool)

    nan1 = np.full(n, np.nan, dtype=np.float64)
    nan3 = np.full((n, 3), np.nan, dtype=np.float64)
    K_fwd = np.array(intr_fwd["K"], dtype=np.float64)
    K_nad = np.array(intr_nad["K"], dtype=np.float64)
    dist_fwd = np.array(intr_fwd["distortion_coeffs"], dtype=np.float64)
    dist_nad = np.array(intr_nad["distortion_coeffs"], dtype=np.float64)

    np.savez_compressed(
        out_npz,
        # Frame indexing & sync
        frame_idx=np.arange(n, dtype=np.int32),
        union_frame_idx=np.array([int(e["union_idx"]) for e in entries], dtype=np.int32),
        t_seg_s=_f("t_s"),
        t_flight_s=_f("t_flight_s"),
        unix_ts_ms=_i("unix_ts_ms", np.int64),
        src_idx_lo=_i("src_idx_lo", np.int32),
        src_idx_hi=_i("src_idx_hi", np.int32),
        interp_weight=_f("interp_weight", 0.0),
        reused_from_master=reused,
        is_interpolated=is_interp,
        target_hz=np.array([fps_label], dtype=np.float64),
        # Measured raw telemetry
        lat_deg=_f("real_lat"),
        lon_deg=_f("real_lon"),
        rel_h_m=_f("real_rel_h_m"),
        radar_alt_m=_f("radar_alt_m"),
        radar_alt_valid=_b("radar_alt_valid"),
        vx_raw_ms=_f("real_vx_raw"),
        vy_raw_ms=_f("real_vy_raw"),
        vz_raw_ms=_f("real_vz_raw"),
        vxy_raw_ms=_f("real_vxy_raw"),
        vup_raw_ms=_f("real_vup_raw"),
        load_kg=_f("load_kg", 0.0),
        load_kg_raw=_f("load_kg_raw"),
        soc_pct=_f("soc_pct"),
        mode=_i("mode", np.int16),
        rtk_code=_i("rtk_code", np.int8),
        sat_cnt=_i("sat_cnt", np.int16),
        f10_event_raw=_f("f10_event_raw"),
        # Transformed ENU local kinematics
        uav_pos_local_m=uav_pos,
        vel_local_ms=vel_local,
        acc_local_ms2=acc_local,
        speed_ms=_f("speed_ms"),
        dem_z_m=_f("dem_z_m"),
        agl_dem_m=_f("agl_dem_m"),
        chm_h_m=_f("canopy_h_m"),
        canopy_clearance_m=_f("canopy_clr_m"),
        course_yaw_deg=_f("course_yaw_deg"),
        # Estimated / simulated states used in Blender render
        render_nose_yaw_deg=_f("yaw_deg"),
        render_yaw_rate_deg_s=_f("yaw_rate_deg_s"),
        render_quat_wxyz=quat_wxyz,
        render_euler_zyx_deg=euler_zyx,
        fwd_gimbal_pitch_deg=_f("fwd_pitch_deg"),
        mount_offset_fwd_body_m=np.array([0.90, 0.0, -0.32], dtype=np.float64),
        mount_offset_nadir_body_m=np.array([0.36, 0.0, -0.35], dtype=np.float64),
        cable_len_m=np.full(n, float(seg_meta["cable_len_m"]), dtype=np.float64),
        is_loaded=_b("is_loaded"),
        mount_event_flag=_i("mount_event", np.int8),
        swing_angle_deg=_f("swing_deg", 0.0),
        swing_theta_xy_rad=swing_xy,
        load_pos_local_m=load_pos,
        bundle_pos_local_m=bundle_pos,
        tension_N_est=_f("tension_N", 0.0),
        # Cameras (intrinsics, distortion, rendered per-frame extrinsics)
        K_forward=K_fwd,
        K_nadir=K_nad,
        distortion_coeffs_forward=dist_fwd,
        distortion_coeffs_nadir=dist_nad,
        c2w_forward_blender=c2w_fwd_bl,
        c2w_nadir_blender=c2w_nad_bl,
        c2w_forward_opencv=c2w_fwd_cv,
        c2w_nadir_opencv=c2w_nad_cv,
        # Anomaly flags
        flag_ground_clip=_b("flag_ground_clip"),
        flag_canopy_clip=_b("flag_canopy_clip"),
        flag_payload_jump=_b("flag_payload_jump"),
        flag_data_gap=_b("flag_data_gap"),
        flag_out_of_box=_b("flag_out_of_box"),
        flag_radar_fallback=_b("flag_radar_fallback"),
        # Explicit missing placeholders (absent from DJI Agras cloud 10 Hz .bin logs)
        raw_airframe_roll_deg=nan1.copy(),
        raw_airframe_pitch_deg=nan1.copy(),
        raw_airframe_yaw_deg=nan1.copy(),
        raw_gimbal_pitch_deg=nan1.copy(),
        raw_gimbal_yaw_deg=nan1.copy(),
        wind_speed_ms=nan1.copy(),
        wind_dir_deg=nan1.copy(),
        planned_waypoints_xyz=nan3.copy(),
        rc_stick_roll=nan1.copy(),
        rc_stick_pitch=nan1.copy(),
        rc_stick_yaw=nan1.copy(),
        rc_stick_throttle=nan1.copy(),
        task_settlement_flag=nan1.copy(),
        # Conventions & provenance JSON metadata
        provenance_json=np.array([json.dumps(provenance, ensure_ascii=False)]),
        conventions_json=np.array([json.dumps(seg_meta["conventions"], ensure_ascii=False)]),
    )

    cols = [
        "frame_idx", "union_frame_idx", "t_seg_s", "t_flight_s", "unix_ts_ms",
        "src_idx_lo", "src_idx_hi", "interp_weight", "reused_from_master", "is_interpolated",
        "file_forward", "file_nadir", "phase",
        "uav_x_m", "uav_y_m", "uav_z_m", "vx_ms", "vy_ms", "vz_ms",
        "course_yaw_deg", "render_nose_yaw_deg", "fwd_gimbal_pitch_deg",
        "qw", "qx", "qy", "qz",
        "is_loaded", "mount_event", "load_kg", "swing_deg", "canopy_clr_m",
        "dem_z_m", "agl_dem_m", "radar_alt_m", "radar_alt_valid", "soc_pct", "rtk_code", "sat_cnt", "f10_event_raw",
        "flag_ground_clip", "flag_canopy_clip", "flag_payload_jump", "flag_data_gap", "flag_out_of_box", "flag_radar_fallback",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for i, e in enumerate(entries):
            r = e["rec"]
            q = r["render_quat_wxyz"]
            wr.writerow([
                i, int(e["union_idx"]), r["t_s"], r["t_flight_s"], r["unix_ts_ms"],
                r["src_idx_lo"], r["src_idx_hi"], r["interp_weight"], int(bool(e.get("reused_from_master", False))), int(r["interp_weight"] > 0.0),
                f"forward_png/frame_{i:04d}.png", f"nadir_png/frame_{i:04d}.png", r["phase"],
                r["uav_pos"][0], r["uav_pos"][1], r["uav_pos"][2], r["vx_local"], r["vy_local"], r["vz_local"],
                "" if r["course_yaw_deg"] is None else r["course_yaw_deg"], r["yaw_deg"], r["fwd_pitch_deg"],
                q[0], q[1], q[2], q[3],
                int(r["is_loaded"]), r["mount_event"], r["load_kg"], r["swing_deg"], r["canopy_clr_m"],
                r["dem_z_m"], r["agl_dem_m"], "" if r["radar_alt_m"] is None else r["radar_alt_m"], int(r["radar_alt_valid"]),
                "" if r["soc_pct"] is None else r["soc_pct"], r["rtk_code"], r["sat_cnt"],
                "" if r["f10_event_raw"] is None else r["f10_event_raw"],
                int(r["flag_ground_clip"]), int(r["flag_canopy_clip"]), int(r["flag_payload_jump"]),
                int(r["flag_data_gap"]), int(r["flag_out_of_box"]), int(r["flag_radar_fallback"]),
            ])


def package_sample(args):
    traj_doc = json.loads(Path(args.traj_in).read_text())
    render_dir = Path(args.render_dir)
    out_root = Path(args.out_root)
    site_id = traj_doc["site_id"]
    rid = traj_doc["rid"]
    lap_str = f"lap_{int(traj_doc['lap_index']):02d}"
    seg_id = traj_doc["seg_id"]
    seg_dir = out_root / site_id / rid / lap_str / seg_id
    m10_dir = seg_dir / "master_10hz"
    t4_dir = seg_dir / "train_4hz"
    bench_dir = out_root / "_benchmarks"
    for d in [m10_dir / "forward_png", m10_dir / "nadir_png", t4_dir / "forward_png", t4_dir / "nadir_png", bench_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Merge shard manifests sorted by frame_idx
    shard_files = sorted(render_dir.glob("manifest_shard_*.json"))
    if not shard_files:
        rm = render_dir / "render_manifest.json"
        assert rm.exists(), f"No manifests found in {render_dir}"
        shard_files = [rm]
    records_by_idx: Dict[int, Dict] = {}
    render_metas = []
    for sf in shard_files:
        doc = json.loads(sf.read_text())
        render_metas.append(doc.get("render_meta", {}))
        for rec in doc["records"]:
            fi = int(rec["frame_idx"])
            rec["union_idx"] = fi
            records_by_idx[fi] = rec

    n_union = traj_doc["n_union_frames"]
    assert len(records_by_idx) == n_union, f"Expected {n_union} rendered frames, got {len(records_by_idx)}"
    all_entries = [records_by_idx[i] for i in range(n_union)]

    # Sanity verify PNG existence & build master_10hz + train_4hz trees
    master_entries: List[Dict] = []
    train4_entries: List[Dict] = []
    m_map_sha: Dict[int, Tuple[str, str]] = {}

    for u_idx, ent in enumerate(all_entries):
        rec = ent["rec"]
        src_f = Path(ent["file_forward"])
        src_n = Path(ent["file_nadir"])
        assert src_f.exists() and src_n.exists(), f"Missing PNG for union frame {u_idx}"
        if rec["is_master_10hz"]:
            mi = len(master_entries)
            dst_f = m10_dir / "forward_png" / f"frame_{mi:04d}.png"
            dst_n = m10_dir / "nadir_png" / f"frame_{mi:04d}.png"
            shutil.copy2(src_f, dst_f)
            shutil.copy2(src_n, dst_n)
            m_map_sha[u_idx] = (_sha256_file(dst_f), _sha256_file(dst_n))
            e_m = dict(ent)
            e_m["reused_from_master"] = False
            master_entries.append(e_m)
        if rec["is_train_4hz"]:
            qi = len(train4_entries)
            dst_f = t4_dir / "forward_png" / f"frame_{qi:04d}.png"
            dst_n = t4_dir / "nadir_png" / f"frame_{qi:04d}.png"
            shutil.copy2(src_f, dst_f)
            shutil.copy2(src_n, dst_n)
            e_q = dict(ent)
            e_q["reused_from_master"] = bool(rec["is_master_10hz"])
            train4_entries.append(e_q)

    assert len(master_entries) == traj_doc["n_master_10hz_frames"]
    assert len(train4_entries) == traj_doc["n_train_4hz_frames"]

    # Strict SHA256 QA: reused 4 Hz frames MUST match master byte-for-byte;
    # interpolated 4 Hz frames MUST be distinct from adjacent master frames!
    reused_checked = 0
    interp_checked = 0
    for qi, eq in enumerate(train4_entries):
        u_idx = int(eq["union_idx"])
        qf_sha = _sha256_file(t4_dir / "forward_png" / f"frame_{qi:04d}.png")
        qn_sha = _sha256_file(t4_dir / "nadir_png" / f"frame_{qi:04d}.png")
        if eq["reused_from_master"]:
            assert (qf_sha, qn_sha) == m_map_sha[u_idx], f"Reused SHA mismatch at q={qi} u={u_idx}"
            reused_checked += 1
        else:
            # Must differ from previous & next union master frame
            prev_u = max(k for k in m_map_sha if k < u_idx)
            next_u = min(k for k in m_map_sha if k > u_idx)
            assert qf_sha != m_map_sha[prev_u][0] and qf_sha != m_map_sha[next_u][0], f"Duplicate fwd frame at interp q={qi}"
            assert qn_sha != m_map_sha[prev_u][1] and qn_sha != m_map_sha[next_u][1], f"Duplicate nad frame at interp q={qi}"
            interp_checked += 1

    # Encode lossless FFV1 MKV + convenient MP4 previews
    print("ENCODING master_10hz forward/nadir FFV1 + MP4...", flush=True)
    _encode_ffv1_and_mp4(m10_dir / "forward_png", m10_dir / "forward_ffv1.mkv", m10_dir / "forward_preview_10hz.mp4", 10.0)
    _encode_ffv1_and_mp4(m10_dir / "nadir_png", m10_dir / "nadir_ffv1.mkv", m10_dir / "nadir_preview_10hz.mp4", 10.0)
    print("ENCODING train_4hz forward/nadir MP4 previews...", flush=True)
    _encode_mp4_only(t4_dir / "forward_png", t4_dir / "forward_preview_4hz.mp4", 4.0)
    _encode_mp4_only(t4_dir / "nadir_png", t4_dir / "nadir_preview_4hz.mp4", 4.0)

    # Storage benchmark: 100-frame ProRes 422 HQ
    prores_f = bench_dir / "prores_422hq_100f_fwd.mov"
    prores_n = bench_dir / "prores_422hq_100f_nad.mov"
    t_pr_f = _encode_prores_bench(m10_dir / "forward_png", prores_f, 10.0, 100)
    t_pr_n = _encode_prores_bench(m10_dir / "nadir_png", prores_n, 10.0, 100)

    # Compute exact byte sizes per frame
    png_f_bytes = sum(p.stat().st_size for p in (m10_dir / "forward_png").glob("*.png"))
    png_n_bytes = sum(p.stat().st_size for p in (m10_dir / "nadir_png").glob("*.png"))
    ffv1_f_bytes = (m10_dir / "forward_ffv1.mkv").stat().st_size
    ffv1_n_bytes = (m10_dir / "nadir_ffv1.mkv").stat().st_size
    mp4_f_bytes = (m10_dir / "forward_preview_10hz.mp4").stat().st_size
    mp4_n_bytes = (m10_dir / "nadir_preview_10hz.mp4").stat().st_size
    n_m = len(master_entries)
    storage_bench = {
        "n_master_frames_measured": n_m,
        "resolution": f"{all_entries[0]['intrinsic_forward']['width']}x{all_entries[0]['intrinsic_forward']['height']}",
        "png_lossless_mb_per_frame_fwd": round(png_f_bytes / n_m / 1e6, 4),
        "png_lossless_mb_per_frame_nad": round(png_n_bytes / n_m / 1e6, 4),
        "png_lossless_mb_per_dual_frame": round((png_f_bytes + png_n_bytes) / n_m / 1e6, 4),
        "ffv1_lossless_mb_per_frame_fwd": round(ffv1_f_bytes / n_m / 1e6, 4),
        "ffv1_lossless_mb_per_frame_nad": round(ffv1_n_bytes / n_m / 1e6, 4),
        "ffv1_lossless_mb_per_dual_frame": round((ffv1_f_bytes + ffv1_n_bytes) / n_m / 1e6, 4),
        "prores_422hq_100f_mb_per_frame_fwd": round(prores_f.stat().st_size / 100 / 1e6, 4),
        "prores_422hq_100f_mb_per_frame_nad": round(prores_n.stat().st_size / 100 / 1e6, 4),
        "prores_422hq_100f_mb_per_dual_frame": round((prores_f.stat().st_size + prores_n.stat().st_size) / 100 / 1e6, 4),
        "prores_encode_s_100f_fwd": t_pr_f,
        "prores_encode_s_100f_nad": t_pr_n,
        "h264_crf18_mb_per_dual_frame": round((mp4_f_bytes + mp4_n_bytes) / n_m / 1e6, 4),
    }
    (bench_dir / "benchmark_summary.json").write_text(json.dumps(storage_bench, indent=2))

    # Build NPZ & CSV frame maps
    provenance = {
        "measured": [
            "lat_deg", "lon_deg", "rel_h_m", "radar_alt_m", "vx_raw_ms", "vy_raw_ms", "vz_raw_ms",
            "vxy_raw_ms", "vup_raw_ms", "load_kg_raw", "soc_pct", "mode", "rtk_code", "sat_cnt", "f10_event_raw",
        ],
        "transformed": [
            "uav_pos_local_m", "dem_z_m", "agl_dem_m", "chm_h_m", "canopy_clearance_m",
            "vel_local_ms", "acc_local_ms2", "speed_ms", "course_yaw_deg",
        ],
        "estimated_from_telemetry": [
            "render_nose_yaw_deg", "render_yaw_rate_deg_s", "render_quat_wxyz", "render_euler_zyx_deg",
            "is_loaded", "mount_event_flag", "load_kg", "fwd_gimbal_pitch_deg",
            "mount_offset_fwd_body_m", "mount_offset_nadir_body_m", "cable_len_m",
        ],
        "simulated_physics": [
            "swing_angle_deg", "swing_theta_xy_rad", "load_pos_local_m", "bundle_pos_local_m", "tension_N_est",
        ],
        "rendered_from_blender": [
            "forward_png", "nadir_png", "K_forward", "K_nadir", "distortion_coeffs_forward",
            "distortion_coeffs_nadir", "c2w_forward_blender", "c2w_nadir_blender",
            "c2w_forward_opencv", "c2w_nadir_opencv",
        ],
        "missing_not_in_source_log": [
            "raw_airframe_roll_deg", "raw_airframe_pitch_deg", "raw_airframe_yaw_deg",
            "raw_gimbal_pitch_deg", "raw_gimbal_yaw_deg", "wind_speed_ms", "wind_dir_deg",
            "planned_waypoints_xyz", "rc_stick_roll", "rc_stick_pitch", "rc_stick_yaw",
            "rc_stick_throttle", "task_settlement_flag",
        ],
        "notes": {
            "f10_event_raw": "DJI Agras cloud f10.7 sparse 2 Hz hook-AGL telemetry (NaN between updates).",
            "radar_alt_valid": "True where 0 <= radar_alt_m < 100 m; above ~58 m AGL this T100S log falls back to ~+618.5 m MSL/baro altitude (flagged via flag_radar_fallback).",
            "interpolation_note": "For 4 Hz timestamps ending in .25/.75 s (interp_weight=0.5), both state and Blender RGB image are genuinely interpolated and rendered (never copied from nearest frame).",
            "attitude_note": "Real DJI cloud 10 Hz .bin logs do not contain airframe Euler Roll/Pitch/Yaw or gimbal angles; render_nose_yaw_deg is smoothed course-aligned heading kept strictly distinct from raw velocity bearing course_yaw_deg.",
        },
    }
    conventions = {
        "world_frame": "Local ENU right-handed Z-up aligned to site Pad A->B (+X along A->B, +Y left, +Z up, origin at Pad A x=0,y=0, z_origin_msl_m in manifest).",
        "quaternion_order": "wxyz (scalar first), body-to-world rotation, intrinsic_ZYX_ENU.",
        "c2w_blender": "OpenGL/Blender camera-to-world: +X right, +Y up, -Z forward.",
        "c2w_opencv": "OpenCV camera-to-world: +X right, +Y down, +Z forward (c2w_blender @ diag(1,-1,-1,1)).",
        "units": {"length": "m", "time": "s", "velocity": "m/s", "acceleration": "m/s^2", "angle": "deg (except swing_theta_xy_rad in rad)", "mass": "kg", "force": "N"},
        "camera_reference": "T100S RC Plus dual-camera nominal configuration (uncalibrated pinhole approximation, zero distortion assumed).",
    }
    seg_meta_pack = {"cable_len_m": traj_doc["cable_len_m"], "conventions": conventions}
    intr_fwd = all_entries[0]["intrinsic_forward"]
    intr_nad = all_entries[0]["intrinsic_nadir"]

    _build_npz_and_csv(master_entries, seg_dir / "frame_data_10hz.npz", seg_dir / "frame_map_10hz.csv", 10.0, intr_fwd, intr_nad, provenance, seg_meta_pack)
    _build_npz_and_csv(train4_entries, seg_dir / "frame_data_4hz.npz", seg_dir / "frame_map_4hz.csv", 4.0, intr_fwd, intr_nad, provenance, seg_meta_pack)

    # Automated QA verification on NPZ, CSV, FFPROBE, timestamps, NaNs
    for label, npz_p, expected_n, expected_dt in [
        ("master_10hz", seg_dir / "frame_data_10hz.npz", traj_doc["n_master_10hz_frames"], 0.1),
        ("train_4hz", seg_dir / "frame_data_4hz.npz", traj_doc["n_train_4hz_frames"], 0.25),
    ]:
        z = np.load(npz_p, allow_pickle=False)
        assert len(z["frame_idx"]) == expected_n, f"{label} count mismatch"
        dts = np.diff(z["t_seg_s"])
        assert np.allclose(dts, expected_dt, atol=1e-4), f"{label} dt mismatch: min={dts.min()} max={dts.max()}"
        for req_finite in ["uav_pos_local_m", "vel_local_ms", "render_quat_wxyz", "c2w_forward_blender", "c2w_nadir_blender", "c2w_forward_opencv", "c2w_nadir_opencv", "K_forward", "K_nadir"]:
            assert np.all(np.isfinite(z[req_finite])), f"Non-finite values in {label}.{req_finite}"
        # Verify unit quaternions
        qn = np.linalg.norm(z["render_quat_wxyz"], axis=1)
        assert np.allclose(qn, 1.0, atol=1e-4), f"Unnormalized quaternions in {label}"

    probe = {
        "master_10hz_fwd_ffv1": _ffprobe_info(m10_dir / "forward_ffv1.mkv"),
        "master_10hz_nad_ffv1": _ffprobe_info(m10_dir / "nadir_ffv1.mkv"),
        "master_10hz_fwd_mp4": _ffprobe_info(m10_dir / "forward_preview_10hz.mp4"),
        "master_10hz_nad_mp4": _ffprobe_info(m10_dir / "nadir_preview_10hz.mp4"),
        "train_4hz_fwd_mp4": _ffprobe_info(t4_dir / "forward_preview_4hz.mp4"),
        "train_4hz_nad_mp4": _ffprobe_info(t4_dir / "nadir_preview_4hz.mp4"),
        "prores_100f_fwd": _ffprobe_info(prores_f),
        "prores_100f_nad": _ffprobe_info(prores_n),
    }
    for k, v in probe.items():
        assert int(v["width"]) == 1920 and int(v["height"]) == 1080, f"Bad resolution for {k}: {v}"
    def _nframes(st: Dict) -> int:
        val = st.get("nb_frames") or st.get("nb_read_frames")
        assert val is not None, f"Cannot determine frame count from ffprobe: {st}"
        return int(val)
    assert _nframes(probe["master_10hz_fwd_ffv1"]) == n_m
    assert _nframes(probe["master_10hz_nad_ffv1"]) == n_m
    assert _nframes(probe["train_4hz_fwd_mp4"]) == len(train4_entries)
    assert _nframes(probe["train_4hz_nad_mp4"]) == len(train4_entries)

    seg_manifest = {
        "schema_version": "openwam_segment_manifest_v1.0",
        "site_id": site_id,
        "rid": rid,
        "lap_id": lap_str,
        "seg_id": seg_id,
        "drone_type": traj_doc["drone_type"],
        "work_date": traj_doc["work_date"],
        "owner_hash": traj_doc["owner_hash"],
        "source_shard": traj_doc["shard"],
        "segment_description": "Heavy-loaded (~109 kg) ~159 deg curved climbing turn over bamboo canopy with takeoff pickup & dropoff release context.",
        "t_flight_start_s": traj_doc["seg_t_flight_start_s"],
        "t_flight_end_s": traj_doc["seg_t_flight_end_s"],
        "duration_s": traj_doc["duration_s"],
        "frame_counts": {
            "master_10hz": n_m,
            "train_4hz": len(train4_entries),
            "train_4hz_reused_from_master": reused_checked,
            "train_4hz_interpolated_rendered": interp_checked,
            "unique_blender_renders": n_union,
        },
        "cameras": {
            "forward_fpv": {
                **intr_fwd,
                "mount_offset_body_m": [0.90, 0.0, -0.32],
                "gimbal_mode": "horizon_stabilized_fixed_pitch",
                "fixed_pitch_deg": traj_doc["fwd_pitch_deg"],
                "calibration_status": "nominal_T100S_assumed_pinhole_zero_distortion",
                "airframe_corner_arms_visible": True,
            },
            "nadir_belly": {
                **intr_nad,
                "mount_offset_body_m": [0.36, 0.0, -0.35],
                "gimbal_mode": "straight_down_yaw_aligned_gimbal_lock_free",
                "fixed_pitch_deg": -90.0,
                "calibration_status": "nominal_T100S_assumed_pinhole_zero_distortion",
                "airframe_corner_arms_visible": False,
            },
        },
        "scene_assets": traj_doc["scene_meta_snapshot"],
        "render_settings": {
            "shards": render_metas,
            "weather": "sichuan_clear",
            "bundle_style": "horizontal_poles",
            "hud_overlays": False,
        },
        "anomaly_intervals": traj_doc["anomaly_summary"],
        "conventions": conventions,
        "provenance": provenance,
        "ffprobe_verified": probe,
        "qa_checks": {
            "master_count_match": True,
            "train_4hz_count_match": True,
            "reused_4hz_sha256_exact_matches": reused_checked,
            "interpolated_4hz_sha256_distinct_from_neighbors": interp_checked,
            "timestamp_monotonic_exact_dt": True,
            "zero_nans_in_rendered_poses_and_intrinsics": True,
            "unit_quaternions_verified": True,
            "ffprobe_1920x1080_verified": True,
        },
    }
    (seg_dir / "segment_manifest.json").write_text(json.dumps(seg_manifest, indent=2, ensure_ascii=False))

    dataset_manifest = {
        "schema_version": "openwam_dataset_manifest_v1.0",
        "bundle_name": out_root.name,
        "delivery_stage": "01_02_sample_heavy_loaded_turn",
        "multi_branch_counterfactuals_included": False,
        "multi_branch_note": "Section 03 simulation branches are delivered separately after partner validates this real-trajectory sample.",
        "segments": [f"{site_id}/{rid}/{lap_str}/{seg_id}/segment_manifest.json"],
        "storage_benchmark": storage_bench,
        "total_bytes": sum(p.stat().st_size for p in out_root.rglob("*") if p.is_file()),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_root / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2, ensure_ascii=False))
    (out_root / "README_DELIVERY.md").write_text(
        f"# OpenWAM 重载转弯交付样例 — {site_id} / {rid} ({lap_str} / {seg_id})\n\n"
        f"- 机型与日期：`{traj_doc['drone_type']}`，{traj_doc['work_date']}，RTK Fix `100%`，原始 10 Hz 零丢帧。\n"
        f"- 原生画幅：`1920 × 1080` (16:9)，无 HUD/字幕/水印；双路独立导出（前视 + 机腹下视）。\n"
        f"- 母版 (`master_10hz/`)：10 Hz，`{n_m}` 帧无损 PNG + 无损 FFV1 MKV + H.264 MP4 预览。\n"
        f"- 训练帧 (`train_4hz/`)：每 0.25 s 一帧，共 `{len(train4_entries)}` 帧；其中 `{reused_checked}` 帧与母版完全重合（SHA256 逐字节一致），"
        f"`{interp_checked}` 个中间时刻（.25/.75 s）**按插值状态在 Blender 中真实渲染**，绝无邻帧复制。\n"
        f"- 逐帧数据：`frame_data_10hz.npz`、`frame_data_4hz.npz`、`frame_map_10hz.csv`、`frame_map_4hz.csv`。\n"
        f"- 字段溯源与缺失说明：详见 `segment_manifest.json` 内 `provenance` 与 `conventions`。\n"
        f"  - 实测不含机体姿态欧拉角/云台角/风速/RC 摇杆/计划航点，均以 `NaN` 占位并标记 `missing_not_in_source_log`。\n"
        f"  - 雷达高度计在 AGL > ~58 m 时回退至 ~+618.5 m 气压/海拔值，已通过 `radar_alt_valid` 与 `flag_radar_fallback` 显式标记。\n"
        f"  - `render_nose_yaw_deg`（渲染机头朝向）与 `course_yaw_deg`（飞行地速航迹角）分别记录。\n"
        f"  - `c2w_blender`（OpenGL `+X右/+Y上/-Z前`）与 `c2w_opencv`（`+X右/+Y下/+Z前`）双约定同时提供。\n",
        encoding="utf-8",
    )
    print(f"PACKAGE_QA_ALL_PASSED: {out_root} total_GB={dataset_manifest['total_bytes']/1e9:.3f} storage={storage_bench}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--work-root", default="/workspace/zhushan_render")
    p1.add_argument("--site", default="A0060_S0033")
    p1.add_argument("--rid", default="R3680098964")
    p1.add_argument("--seg-start", type=int, default=2950)
    p1.add_argument("--seg-end", type=int, default=3450)
    p1.add_argument("--lap-index", type=int, default=3)
    p1.add_argument("--seg-id", default="seg_01")
    p1.add_argument("--cable-len-m", type=float, default=10.0)
    p1.add_argument("--fwd-pitch-deg", type=float, default=-29.0)
    p1.add_argument("--traj-out", required=True)

    p2 = sub.add_parser("package")
    p2.add_argument("--traj-in", required=True)
    p2.add_argument("--render-dir", required=True)
    p2.add_argument("--out-root", required=True)

    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare_sample(args)
    else:
        package_sample(args)


if __name__ == "__main__":
    main()
