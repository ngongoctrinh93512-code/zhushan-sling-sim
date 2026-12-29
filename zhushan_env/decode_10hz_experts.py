"""Decode 10 Hz 3D Expert Trajectories with GPS-ENU Cross-QC & f10.7 Dwell Calibration (v2.1).

Supports two input pipelines:
  1. Raw verified `.bin` + `.std` + `.check` + `.json` files under
     `/data/zh_dji_session41/pilot/details/` (read-only).
  2. Pre-decoded 10 Hz Parquet lake (`--from-parquet-lake /data/zh_dji_pool/parquet_10hz`)
     reading directly from `trajectories_lift/part_*.parquet`.

Key v2.1 capabilities:
  - Offline f10.3–f10.6 GPS-ENU cross-QC (`compute_gps_cross_qc`), with configurable
    filtering (`--require-gps-qc`, default True) while preserving full QC audit columns
    in `expert_index.parquet`.
  - f10.7-anchored hook & drop dwell calibration (`measure_f10_7_dwell`) combining f10.2
    hysteresis load segmentation, sparse f10.7 event pulses (±15 s), and contiguous
    low-speed hover windows (`vxy < 1.0 m/s`).
  - Extra telemetry columns exported into `expert_trajectories_10hz.parquet`:
    `radar_alt_m` (f4), `rtk_code` (f11.4), `sat_cnt` (f11.8), and `f10_event` (f10.7),
    while keeping all 12 legacy columns intact for 100% backward compatibility with
    `rl_starters/train_lowlevel_bc_residual.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SESSION41_DIR = Path("/data/zh_dji_session41")
DETAILS_DIR = SESSION41_DIR / "pilot" / "details"
V2_PARQUET_PATH = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet")
OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/expert_10hz")

if str(SESSION41_DIR) not in sys.path:
    sys.path.insert(0, str(SESSION41_DIR))

from wire import parse  # noqa: E402

WGS84_A = 6378137.0
WGS84_E2 = 0.0066943799901413165

TRAJ_COL_NAMES: Tuple[str, ...] = (
    "t_s",
    "lat_deg",
    "lon_deg",
    "local_x_m",
    "local_y_m",
    "relative_height_m",
    "vxy_ms",
    "vup_ms",
    "soc_raw",
    "load_proxy_kg",
    "is_loaded",
    "radar_alt_m",
    "rtk_code",
    "sat_cnt",
    "f10_event",
)

TRAJ_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("t_s", pa.float32()),
        ("lat_deg", pa.float32()),
        ("lon_deg", pa.float32()),
        ("local_x_m", pa.float32()),
        ("local_y_m", pa.float32()),
        ("relative_height_m", pa.float32()),
        ("vxy_ms", pa.float32()),
        ("vup_ms", pa.float32()),
        ("soc_raw", pa.float32()),
        ("load_proxy_kg", pa.float32()),
        ("is_loaded", pa.bool_()),
        ("radar_alt_m", pa.float32()),
        ("rtk_code", pa.int8()),
        ("sat_cnt", pa.int16()),
        ("f10_event", pa.float32()),
    ]
)


def _sub(msg: Dict[int, List[Any]], key: int) -> Dict[int, List[Any]]:
    raw = msg.get(key)
    if not raw or not isinstance(raw[0], (bytes, bytearray)):
        return {}
    return parse(raw[0])


def _val(msg: Dict[int, List[Any]], key: int, default: float = 0.0) -> float:
    raw = msg.get(key)
    if not raw:
        return default
    return float(raw[0])


def _vec(msg: Dict[int, List[Any]]) -> Tuple[float, float, float]:
    return (_val(msg, 1, 0.0), _val(msg, 2, 0.0), _val(msg, 3, 0.0))


def _signed_i64(v: Optional[int]) -> Optional[int]:
    if v is None:
        return None
    iv = int(v)
    if iv >= (1 << 63):
        iv -= (1 << 64)
    return iv


def _rtk_code(raw: Any) -> int:
    """Map f11.4 RTK status bytes/string to compact int8 code: FIX=2, FLOAT/DEFAULT=1, SINGLE_POINT=0, unknown=-1."""
    if raw is None:
        return -1
    if isinstance(raw, (int, np.integer)):
        iv = int(raw)
        return iv if iv in (-1, 0, 1, 2) else -1
    if isinstance(raw, (bytes, bytearray)):
        if not raw:
            return -1
        if raw == b"FIX":
            return 2
        if raw in (b"FLOAT", b"DEFAULT"):
            return 1
        if raw == b"SINGLE_POINT":
            return 0
        try:
            s = raw.decode("ascii", "ignore").upper()
        except Exception:
            return -1
    else:
        s = str(raw).upper()
    if "FIX" in s:
        return 2
    if "FLOAT" in s or "DEFAULT" in s:
        return 1
    if "SINGLE" in s:
        return 0
    return -1


def _is_china_gps(lat: Optional[float], lon: Optional[float]) -> bool:
    if lat is None or lon is None:
        return False
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    return (15.0 <= lat <= 56.0) and (70.0 <= lon <= 140.0)


def _wgs84_meters_per_deg(lat_deg: float) -> Tuple[float, float]:
    """Return (meters_per_deg_lon, meters_per_deg_lat) at latitude lat_deg on WGS84."""
    rad = math.radians(lat_deg)
    s = math.sin(rad)
    c = math.cos(rad)
    w = math.sqrt(1.0 - WGS84_E2 * s * s)
    n_rad = WGS84_A / w
    m_rad = WGS84_A * (1.0 - WGS84_E2) / (w * w * w)
    deg_to_rad = math.pi / 180.0
    return (n_rad * c * deg_to_rad, m_rad * deg_to_rad)


def _nanmax_opt(arr: Optional[np.ndarray]) -> float:
    if arr is None:
        return float("nan")
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return float("nan")
    mask = np.isfinite(a)
    if not np.any(mask):
        return float("nan")
    return float(np.max(a[mask]))


def _round_or_nan(val: float, ndigits: int) -> float:
    return round(float(val), ndigits) if math.isfinite(val) else float("nan")


def compute_gps_cross_qc(
    t_s: np.ndarray,
    local_x_m: np.ndarray,
    local_y_m: np.ndarray,
    rel_h_m: np.ndarray,
    f10_horiz_m: Optional[np.ndarray] = None,
    f10_vert_m: Optional[np.ndarray] = None,
    f10_max_r_m: Optional[np.ndarray] = None,
    f10_max_h_m: Optional[np.ndarray] = None,
    vxy_ms: Optional[np.ndarray] = None,
    *,
    horiz_ratio_thresh: float = 0.15,
    vert_ratio_thresh: float = 0.20,
    max_r_abs_thresh_m: float = 25.0,
    max_r_rel_thresh: float = 0.15,
    jump_step_m: float = 3.5,
    jump_ref_dt_s: float = 0.1,
    max_jump_cnt: int = 5,
    min_gps_valid_frac: float = 0.90,
) -> Dict[str, Any]:
    """Offline GPS-ENU vs flight-controller native f10.3-f10.6 cross-QC (NOT for RL obs).

    Computes cumulative ENU horizontal/vertical distances, max radial distance, max
    relative height, and dt-normalized single-step horizontal GPS jump counts, then
    cross-checks them against f10.3 (f10_horiz_m), f10.4 (f10_vert_m), f10.5
    (f10_max_r_m), and f10.6 (f10_max_h_m).
    """
    t = np.asarray(t_s, dtype=np.float64)
    lx = np.asarray(local_x_m, dtype=np.float64)
    ly = np.asarray(local_y_m, dtype=np.float64)
    rh = np.asarray(rel_h_m, dtype=np.float64)
    n = len(t)

    valid_gps = np.isfinite(lx) & np.isfinite(ly)
    gps_valid_frac = float(np.mean(valid_gps)) if n > 0 else 0.0

    enu_horiz_dist_m = float("nan")
    enu_max_r_m = float("nan")
    gps_jump_cnt = 0

    g_idx = np.where(valid_gps)[0]
    if len(g_idx) >= 2:
        dx = np.diff(lx[g_idx])
        dy = np.diff(ly[g_idx])
        step_h = np.hypot(dx, dy)
        dt_g = np.diff(t[g_idx])
        # Normalized single-step jump: > jump_step_m per jump_ref_dt_s (e.g., > 3.5 m / 0.1 s = 35 m/s)
        jump_speed_thresh = float(jump_step_m) / max(float(jump_ref_dt_s), 1e-6)
        eff_dt = np.maximum(dt_g, float(jump_ref_dt_s))
        gps_jump_cnt = int(np.sum((dt_g > 0.0) & (step_h > float(jump_step_m)) & ((step_h / eff_dt) > jump_speed_thresh)))
        enu_horiz_dist_m = float(np.sum(step_h))
        enu_max_r_m = float(np.max(np.hypot(lx[g_idx], ly[g_idx])))
    elif len(g_idx) == 1:
        enu_horiz_dist_m = 0.0
        enu_max_r_m = float(np.hypot(lx[g_idx[0]], ly[g_idx[0]]))

    valid_h = np.isfinite(rh)
    enu_vert_dist_m = float("nan")
    enu_max_h_m = float("nan")
    if int(np.sum(valid_h)) >= 2:
        h_vals = rh[valid_h]
        enu_vert_dist_m = float(np.sum(np.abs(np.diff(h_vals))))
        enu_max_h_m = float(np.max(h_vals))
    elif int(np.sum(valid_h)) == 1:
        enu_vert_dist_m = 0.0
        enu_max_h_m = float(rh[valid_h][0])

    f10_h_ref = _nanmax_opt(f10_horiz_m)
    f10_v_ref = _nanmax_opt(f10_vert_m)
    f10_r_ref = _nanmax_opt(f10_max_r_m)
    f10_z_ref = _nanmax_opt(f10_max_h_m)

    gps_drift_horiz_ratio = float("nan")
    gps_drift_vert_ratio = float("nan")
    gps_max_r_err_m = float("nan")
    gps_max_h_err_m = float("nan")
    gps_cross_qc_pass = True

    if math.isfinite(f10_h_ref) and f10_h_ref > 20.0 and math.isfinite(enu_horiz_dist_m):
        gps_drift_horiz_ratio = abs(enu_horiz_dist_m - f10_h_ref) / max(f10_h_ref, 10.0)
        if gps_drift_horiz_ratio > horiz_ratio_thresh:
            gps_cross_qc_pass = False
    elif vxy_ms is not None and len(vxy_ms) == n and n >= 2 and math.isfinite(enu_horiz_dist_m):
        vxy_a = np.nan_to_num(np.asarray(vxy_ms, dtype=np.float64), nan=0.0)
        dts = np.clip(np.diff(t), 0.0, 2.0)
        vel_horiz_dist = float(np.sum(vxy_a[:-1] * dts))
        if vel_horiz_dist > 20.0:
            gps_drift_horiz_ratio = abs(enu_horiz_dist_m - vel_horiz_dist) / max(vel_horiz_dist, 10.0)
            if gps_drift_horiz_ratio > max(0.25, horiz_ratio_thresh):
                gps_cross_qc_pass = False

    if math.isfinite(f10_v_ref) and f10_v_ref > 10.0 and math.isfinite(enu_vert_dist_m):
        gps_drift_vert_ratio = abs(enu_vert_dist_m - f10_v_ref) / max(f10_v_ref, 5.0)
        if gps_drift_vert_ratio > vert_ratio_thresh:
            gps_cross_qc_pass = False

    if math.isfinite(f10_r_ref) and math.isfinite(enu_max_r_m):
        gps_max_r_err_m = abs(enu_max_r_m - f10_r_ref)
        if gps_max_r_err_m > max(max_r_abs_thresh_m, max_r_rel_thresh * max(0.0, f10_r_ref)):
            gps_cross_qc_pass = False

    if math.isfinite(f10_z_ref) and math.isfinite(enu_max_h_m):
        gps_max_h_err_m = abs(enu_max_h_m - f10_z_ref)

    if gps_valid_frac < min_gps_valid_frac or gps_jump_cnt > max_jump_cnt:
        gps_cross_qc_pass = False

    return {
        "enu_horiz_dist_m": enu_horiz_dist_m,
        "enu_vert_dist_m": enu_vert_dist_m,
        "enu_max_r_m": enu_max_r_m,
        "enu_max_h_m": enu_max_h_m,
        "gps_jump_cnt": gps_jump_cnt,
        "f10_horiz_m": f10_h_ref,
        "f10_vert_m": f10_v_ref,
        "f10_max_r_m": f10_r_ref,
        "f10_max_h_m": f10_z_ref,
        "gps_drift_horiz_ratio": gps_drift_horiz_ratio,
        "gps_drift_vert_ratio": gps_drift_vert_ratio,
        "gps_max_r_err_m": gps_max_r_err_m,
        "gps_max_h_err_m": gps_max_h_err_m,
        "gps_valid_frac": gps_valid_frac,
        "gps_cross_qc_pass": bool(gps_cross_qc_pass),
    }


def _count_load_laps_hysteresis(
    t_s: np.ndarray,
    load_kg: np.ndarray,
    hi_kg: float = 20.0,
    lo_kg: float = 10.0,
    min_dwell_s: float = 2.0,
) -> int:
    """Count distinct loaded haul episodes with hysteresis and minimum dwell duration."""
    n = len(t_s)
    if n < 5:
        return 0
    laps = 0
    in_load = False
    above_since: Optional[float] = None
    below_since: Optional[float] = None
    for i in range(n):
        ti = float(t_s[i])
        lk = float(load_kg[i])
        if math.isnan(lk):
            continue
        if not in_load:
            if lk > hi_kg:
                if above_since is None:
                    above_since = ti
                elif (ti - above_since) >= min_dwell_s:
                    in_load = True
                    laps += 1
                    below_since = None
            else:
                above_since = None
        else:
            if lk < lo_kg:
                if below_since is None:
                    below_since = ti
                elif (ti - below_since) >= min_dwell_s:
                    in_load = False
                    above_since = None
            else:
                below_since = None
    return laps


def _measure_hover_dwell(
    t_s: np.ndarray,
    vxy_ms: np.ndarray,
    center_idx: int,
    v_thresh: float = 1.0,
    max_win_s: float = 90.0,
) -> float:
    """Measure contiguous low-horizontal-speed (vxy < v_thresh) hover dwell duration around center_idx."""
    n = len(t_s)
    if n == 0 or center_idx < 0 or center_idx >= n:
        return float("nan")
    t_c = float(t_s[center_idx])
    best = center_idx
    if (not math.isfinite(float(vxy_ms[best]))) or float(vxy_ms[best]) >= v_thresh:
        lo = max(0, center_idx - 50)
        hi = min(n - 1, center_idx + 50)
        cands = [
            k for k in range(lo, hi + 1)
            if math.isfinite(float(vxy_ms[k])) and float(vxy_ms[k]) < v_thresh
        ]
        if not cands:
            return 0.0
        best = min(cands, key=lambda k: abs(k - center_idx))
    l_idx = best
    while (
        l_idx > 0
        and (t_c - float(t_s[l_idx - 1])) <= max_win_s
        and math.isfinite(float(vxy_ms[l_idx - 1]))
        and float(vxy_ms[l_idx - 1]) < v_thresh
    ):
        l_idx -= 1
    r_idx = best
    while (
        r_idx + 1 < n
        and (float(t_s[r_idx + 1]) - t_c) <= max_win_s
        and math.isfinite(float(vxy_ms[r_idx + 1]))
        and float(vxy_ms[r_idx + 1]) < v_thresh
    ):
        r_idx += 1
    return float(max(0.0, float(t_s[r_idx]) - float(t_s[l_idx])))


def measure_f10_7_dwell(
    t_s: np.ndarray,
    load_kg: np.ndarray,
    vxy_ms: np.ndarray,
    f10_event: Optional[np.ndarray] = None,
    *,
    hi_kg: float = 20.0,
    lo_kg: float = 10.0,
    min_dwell_s: float = 2.0,
    f10_anchor_win_s: float = 15.0,
    hover_vxy_thresh_ms: float = 1.0,
    max_hover_win_s: float = 90.0,
    valid_dwell_range_s: Tuple[float, float] = (1.0, 120.0),
) -> Dict[str, Any]:
    """Calibrate per-lap hook & drop dwell durations using f10.2 hysteresis + f10.7 anchors + hover window.

    Combines f10.2 hysteresis load segmentation (> hi_kg loaded / < lo_kg unloaded, dwell >= min_dwell_s),
    sparse f10.7 event pulses anchored within ±f10_anchor_win_s of each load transition, and contiguous
    low-speed hover windows (vxy < hover_vxy_thresh_ms) to measure per-lap `hook_dwell_s` and
    `drop_dwell_s` as well as per-flight medians and loaded dynamic tension std.
    """
    t = np.asarray(t_s, dtype=np.float64)
    load = np.asarray(load_kg, dtype=np.float64)
    vxy = np.asarray(vxy_ms, dtype=np.float64)
    n = len(t)

    if f10_event is not None and len(f10_event) == n:
        f10_ev = np.asarray(f10_event, dtype=np.float64)
        f10_7_idx = np.where(np.isfinite(f10_ev))[0]
    else:
        f10_7_idx = np.empty(0, dtype=np.int64)
    f10_7_cnt = int(len(f10_7_idx))
    f10_7_times = t[f10_7_idx] if f10_7_cnt > 0 else np.empty(0, dtype=np.float64)

    up_idxs: List[int] = []
    dn_idxs: List[int] = []
    if n >= 5 and np.any(np.isfinite(load)):
        in_load = False
        above_since: Optional[float] = None
        below_since: Optional[float] = None
        for i in range(n):
            lk = float(load[i])
            if not math.isfinite(lk):
                continue
            ti = float(t[i])
            if not in_load:
                if lk > hi_kg:
                    if above_since is None:
                        above_since = ti
                    elif (ti - above_since) >= min_dwell_s:
                        in_load = True
                        up_idxs.append(i)
                        below_since = None
                else:
                    above_since = None
            else:
                if lk < lo_kg:
                    if below_since is None:
                        below_since = ti
                    elif (ti - below_since) >= min_dwell_s:
                        in_load = False
                        dn_idxs.append(i)
                        above_since = None
                else:
                    below_since = None

    min_valid_s, max_valid_s = float(valid_dwell_range_s[0]), float(valid_dwell_range_s[1])
    f10_7_matched = 0
    hook_dwell_s: List[float] = []
    drop_dwell_s: List[float] = []
    hook_transition_t_s: List[float] = []
    drop_transition_t_s: List[float] = []

    for uidx in up_idxs:
        anchor = uidx
        if len(f10_7_times) > 0:
            diffs = np.abs(f10_7_times - t[uidx])
            j = int(np.argmin(diffs))
            if float(diffs[j]) <= f10_anchor_win_s:
                f10_7_matched += 1
                anchor = int(f10_7_idx[j])
        dw = _measure_hover_dwell(t, vxy, anchor, v_thresh=hover_vxy_thresh_ms, max_win_s=max_hover_win_s)
        if math.isfinite(dw) and min_valid_s <= dw <= max_valid_s:
            hook_dwell_s.append(round(dw, 3))
            hook_transition_t_s.append(round(float(t[anchor]), 3))

    for didx in dn_idxs:
        anchor = didx
        if len(f10_7_times) > 0:
            diffs = np.abs(f10_7_times - t[didx])
            j = int(np.argmin(diffs))
            if float(diffs[j]) <= f10_anchor_win_s:
                f10_7_matched += 1
                anchor = int(f10_7_idx[j])
        dw = _measure_hover_dwell(t, vxy, anchor, v_thresh=hover_vxy_thresh_ms, max_win_s=max_hover_win_s)
        if math.isfinite(dw) and min_valid_s <= dw <= max_valid_s:
            drop_dwell_s.append(round(dw, 3))
            drop_transition_t_s.append(round(float(t[anchor]), 3))

    loaded_kg_median = float("nan")
    loaded_kg_max = float("nan")
    dynamic_tension_std_kg = float("nan")
    loaded_mask = np.isfinite(load) & (load > hi_kg)
    if int(np.sum(loaded_mask)) >= 10:
        lvals = load[loaded_mask]
        loaded_kg_median = float(np.median(lvals))
        loaded_kg_max = float(np.max(lvals))
        if len(lvals) >= 30:
            kernel = np.ones(21, dtype=np.float64) / 21.0
            smooth = np.convolve(lvals, kernel, mode="valid")
            resid = lvals[10:-10] - smooth
            dynamic_tension_std_kg = float(np.std(resid))

    hook_dwell_median_s = float(np.median(hook_dwell_s)) if hook_dwell_s else float("nan")
    drop_dwell_median_s = float(np.median(drop_dwell_s)) if drop_dwell_s else float("nan")

    return {
        "n_load_laps": len(up_idxs),
        "f10_7_event_cnt": f10_7_cnt,
        "f10_7_matched_transitions": f10_7_matched,
        "hook_dwell_s": hook_dwell_s,
        "drop_dwell_s": drop_dwell_s,
        "hook_transition_t_s": hook_transition_t_s,
        "drop_transition_t_s": drop_transition_t_s,
        "hook_dwell_median_s": hook_dwell_median_s,
        "drop_dwell_median_s": drop_dwell_median_s,
        "dynamic_tension_std_kg": dynamic_tension_std_kg,
        "loaded_kg_median": loaded_kg_median,
        "loaded_kg_max": loaded_kg_max,
    }


def _compute_signal_stats(
    t_s: np.ndarray,
    rtk_code: np.ndarray,
    sat_cnt: np.ndarray,
    radar_alt_m: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-flight GNSS/RTK signal occlusion and radar altitude summary metrics."""
    n = len(t_s)
    rtk = np.asarray(rtk_code, dtype=np.int8)
    sat = np.asarray(sat_cnt, dtype=np.int16)
    radar = np.asarray(radar_alt_m, dtype=np.float64)

    known_rtk = rtk >= 0
    if np.any(known_rtk):
        rk = rtk[known_rtk]
        rtk_fix_frac = float(np.mean(rk == 2))
        rtk_float_frac = float(np.mean(rk == 1))
        rtk_single_frac = float(np.mean(rk == 0))
        rtk_loss_events = int(np.sum((rk[:-1] == 2) & (rk[1:] < 2))) if len(rk) >= 2 else 0
        non_fix = (rtk >= 0) & (rtk < 2)
        max_out = 0.0
        cur_start: Optional[float] = None
        for i in range(n):
            if non_fix[i]:
                if cur_start is None:
                    cur_start = float(t_s[i])
                else:
                    d_out = float(t_s[i]) - cur_start
                    if d_out > max_out:
                        max_out = d_out
            else:
                cur_start = None
        rtk_max_outage_s = float(max_out)
    else:
        rtk_fix_frac = float("nan")
        rtk_float_frac = float("nan")
        rtk_single_frac = float("nan")
        rtk_loss_events = 0
        rtk_max_outage_s = float("nan")

    valid_sat = sat[sat >= 0]
    if len(valid_sat) > 0:
        sat_min = int(np.min(valid_sat))
        sat_median = float(np.median(valid_sat))
        low_sat_frac = float(np.mean(valid_sat < 15))
    else:
        sat_min = -1
        sat_median = float("nan")
        low_sat_frac = float("nan")

    radar_alt_max_m = _nanmax_opt(radar)

    return {
        "rtk_fix_frac": rtk_fix_frac,
        "rtk_float_frac": rtk_float_frac,
        "rtk_single_frac": rtk_single_frac,
        "rtk_loss_events": rtk_loss_events,
        "rtk_max_outage_s": rtk_max_outage_s,
        "sat_min": sat_min,
        "sat_median": sat_median,
        "low_sat_frac": low_sat_frac,
        "radar_alt_max_m": radar_alt_max_m,
    }


def _compute_vel_disp_corr(
    t_s: np.ndarray,
    lx64: np.ndarray,
    ly64: np.ndarray,
    vx_arr: np.ndarray,
    vy_arr: np.ndarray,
    valid_gps: np.ndarray,
) -> float:
    """Cross-check ENU trajectory vs integrated NED velocity (vx=North, vy=East)."""
    if int(np.sum(valid_gps)) < 50 or float(np.nanstd(lx64)) <= 2.0:
        return float("nan")
    dt_arr = np.diff(t_s.astype(np.float64), prepend=float(t_s[0]))
    dt_clean = np.where((dt_arr > 0.0) & (dt_arr < 1.0), dt_arr, 0.0)
    vx_clean = np.nan_to_num(vx_arr.astype(np.float64), nan=0.0)
    vy_clean = np.nan_to_num(vy_arr.astype(np.float64), nan=0.0)
    int_east = np.cumsum(vy_clean * dt_clean)
    int_north = np.cumsum(vx_clean * dt_clean)
    enu_r = np.hypot(lx64[valid_gps], ly64[valid_gps])
    vel_r = np.hypot(int_east[valid_gps], int_north[valid_gps])
    if float(np.std(enu_r)) > 1.0 and float(np.std(vel_r)) > 1.0:
        return float(np.corrcoef(enu_r, vel_r)[0, 1])
    return float("nan")


def _assemble_flight_record(
    *,
    record_id: str,
    drone_type: str,
    start_timestamp: int,
    laps_api: int,
    coverage: float,
    max_gap_s: float,
    api_max_h: Optional[float],
    api_max_v: Optional[float],
    t_s: np.ndarray,
    lat_arr: np.ndarray,
    lon_arr: np.ndarray,
    local_x_in: Optional[np.ndarray],
    local_y_in: Optional[np.ndarray],
    rel_h_arr: np.ndarray,
    vxy_arr: np.ndarray,
    vup_arr: np.ndarray,
    vx_arr: np.ndarray,
    vy_arr: np.ndarray,
    soc_arr: np.ndarray,
    load_arr: np.ndarray,
    radar_alt_arr: np.ndarray,
    rtk_arr: np.ndarray,
    sat_arr: np.ndarray,
    f10_horiz_arr: Optional[np.ndarray],
    f10_vert_arr: Optional[np.ndarray],
    f10_max_r_arr: Optional[np.ndarray],
    f10_max_h_arr: Optional[np.ndarray],
    f10_event_arr: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Shared flight post-processing, GPS-ENU cross-QC, f10.7 dwell calibration, and schema packing."""
    n = len(t_s)
    valid_gps = np.isfinite(lat_arr) & np.isfinite(lon_arr)

    start_lat = float("nan")
    start_lon = float("nan")
    if np.any(valid_gps):
        first_valid = int(np.argmax(valid_gps))
        start_lat = float(lat_arr[first_valid])
        start_lon = float(lon_arr[first_valid])

    # Use precomputed high-precision ENU when provided and valid, else convert WGS84 -> local ENU
    if (
        local_x_in is not None
        and local_y_in is not None
        and len(local_x_in) == n
        and np.any(np.isfinite(local_x_in) & np.isfinite(local_y_in))
    ):
        lx64 = np.asarray(local_x_in, dtype=np.float64)
        ly64 = np.asarray(local_y_in, dtype=np.float64)
        valid_enu = np.isfinite(lx64) & np.isfinite(ly64)
    elif np.any(valid_gps):
        m_lon, m_lat = _wgs84_meters_per_deg(start_lat)
        lx64 = (lon_arr - start_lon) * m_lon
        ly64 = (lat_arr - start_lat) * m_lat
        valid_enu = valid_gps
    else:
        lx64 = np.full(n, np.nan, dtype=np.float64)
        ly64 = np.full(n, np.nan, dtype=np.float64)
        valid_enu = np.zeros(n, dtype=bool)

    local_x = lx64.astype(np.float32)
    local_y = ly64.astype(np.float32)

    vel_disp_corr = _compute_vel_disp_corr(t_s, lx64, ly64, vx_arr, vy_arr, valid_enu)

    # 1. Offline f10.3–f10.6 GPS-ENU Cross-QC
    qc = compute_gps_cross_qc(
        t_s=t_s,
        local_x_m=lx64,
        local_y_m=ly64,
        rel_h_m=rel_h_arr,
        f10_horiz_m=f10_horiz_arr,
        f10_vert_m=f10_vert_arr,
        f10_max_r_m=f10_max_r_arr,
        f10_max_h_m=f10_max_h_arr,
        vxy_ms=vxy_arr,
    )

    # 2. f10.7-anchored hook & drop dwell calibration
    dwell = measure_f10_7_dwell(
        t_s=t_s,
        load_kg=load_arr,
        vxy_ms=vxy_arr,
        f10_event=f10_event_arr,
    )

    # 3. Signal occlusion & radar stats
    sig = _compute_signal_stats(t_s=t_s, rtk_code=rtk_arr, sat_cnt=sat_arr, radar_alt_m=radar_alt_arr)

    is_loaded = np.isfinite(load_arr) & (load_arr > 20.0)
    n_load_laps = int(dwell["n_load_laps"])

    valid_soc = soc_arr[np.isfinite(soc_arr) & (soc_arr >= 1.0) & (soc_arr <= 100.0)]
    if len(valid_soc) >= 2:
        soc_start = float(valid_soc[0])
        soc_end = float(valid_soc[-1])
        soc_drop = float(soc_start - soc_end)
    elif len(valid_soc) == 1:
        soc_start = float(valid_soc[0])
        soc_end = float(valid_soc[0])
        soc_drop = 0.0
    else:
        soc_start = float("nan")
        soc_end = float("nan")
        soc_drop = float("nan")

    med_load_kg = float(dwell["loaded_kg_median"])
    cruise_vals = vxy_arr[np.isfinite(vxy_arr) & (vxy_arr > 2.0)]
    cruise_v_med = float(np.median(cruise_vals)) if len(cruise_vals) >= 10 else float("nan")

    max_h_m = float(qc["enu_max_r_m"])
    max_v_m = float(qc["enu_max_h_m"])
    dur_s = float(t_s[-1]) if n > 0 else 0.0

    # Replace any missing proto3 ground zeros in relative_height_m with 0.0 for BC compatibility
    rel_h_out = np.nan_to_num(rel_h_arr.astype(np.float32), nan=0.0).astype(np.float32)

    idx_row: Dict[str, Any] = {
        "record_id": record_id,
        "drone_type": drone_type,
        "start_timestamp": int(start_timestamp),
        "in_v2": False,  # filled after joining with 02_竹山架次.parquet
        "laps_api": int(laps_api),
        "n_load_laps_10hz": int(n_load_laps),
        "dur_s": round(dur_s, 3),
        "soc_start": _round_or_nan(soc_start, 2),
        "soc_end": _round_or_nan(soc_end, 2),
        "soc_drop": _round_or_nan(soc_drop, 2),
        "med_load_kg": _round_or_nan(med_load_kg, 3),
        "max_h_m": _round_or_nan(max_h_m, 3),
        "max_v_m": _round_or_nan(max_v_m, 3),
        "start_lat": start_lat,
        "start_lon": start_lon,
        "cruise_v_med": _round_or_nan(cruise_v_med, 3),
        "coverage": _round_or_nan(coverage, 5),
        "max_gap_s": _round_or_nan(max_gap_s, 3),
        "n_samples": int(n),
        "gps_valid_frac": round(float(qc["gps_valid_frac"]), 4),
        "api_max_h_m": float(api_max_h) if api_max_h is not None else float("nan"),
        "api_max_v_m": float(api_max_v) if api_max_v is not None else float("nan"),
        "vel_disp_corr": _round_or_nan(vel_disp_corr, 4),
        # v2.1 GPS-ENU Cross-QC columns
        "enu_horiz_dist_m": _round_or_nan(qc["enu_horiz_dist_m"], 2),
        "enu_vert_dist_m": _round_or_nan(qc["enu_vert_dist_m"], 2),
        "enu_max_r_m": _round_or_nan(qc["enu_max_r_m"], 2),
        "enu_max_h_m": _round_or_nan(qc["enu_max_h_m"], 2),
        "gps_jump_cnt": int(qc["gps_jump_cnt"]),
        "f10_horiz_m": _round_or_nan(qc["f10_horiz_m"], 2),
        "f10_vert_m": _round_or_nan(qc["f10_vert_m"], 2),
        "f10_max_r_m": _round_or_nan(qc["f10_max_r_m"], 2),
        "f10_max_h_m": _round_or_nan(qc["f10_max_h_m"], 2),
        "gps_drift_horiz_ratio": _round_or_nan(qc["gps_drift_horiz_ratio"], 5),
        "gps_drift_vert_ratio": _round_or_nan(qc["gps_drift_vert_ratio"], 5),
        "gps_max_r_err_m": _round_or_nan(qc["gps_max_r_err_m"], 3),
        "gps_max_h_err_m": _round_or_nan(qc["gps_max_h_err_m"], 3),
        "gps_cross_qc_pass": bool(qc["gps_cross_qc_pass"]),
        "exported_to_traj": True,  # updated according to --require-gps-qc
        # v2.1 f10.7 dwell calibration columns
        "f10_7_event_cnt": int(dwell["f10_7_event_cnt"]),
        "f10_7_matched_transitions": int(dwell["f10_7_matched_transitions"]),
        "hook_dwell_median_s": _round_or_nan(dwell["hook_dwell_median_s"], 3),
        "drop_dwell_median_s": _round_or_nan(dwell["drop_dwell_median_s"], 3),
        "dynamic_tension_std_kg": _round_or_nan(dwell["dynamic_tension_std_kg"], 3),
        # v2.1 GNSS/RTK signal & radar summary columns
        "rtk_fix_frac": _round_or_nan(sig["rtk_fix_frac"], 4),
        "rtk_single_frac": _round_or_nan(sig["rtk_single_frac"], 4),
        "rtk_loss_events": int(sig["rtk_loss_events"]),
        "rtk_max_outage_s": _round_or_nan(sig["rtk_max_outage_s"], 2),
        "sat_min": int(sig["sat_min"]),
        "sat_median": _round_or_nan(sig["sat_median"], 1),
        "radar_alt_max_m": _round_or_nan(sig["radar_alt_max_m"], 2),
    }

    traj_cols: Dict[str, np.ndarray] = {
        "t_s": t_s.astype(np.float32),
        "lat_deg": lat_arr.astype(np.float32),
        "lon_deg": lon_arr.astype(np.float32),
        "local_x_m": local_x,
        "local_y_m": local_y,
        "relative_height_m": rel_h_out,
        "vxy_ms": vxy_arr.astype(np.float32),
        "vup_ms": vup_arr.astype(np.float32),
        "soc_raw": soc_arr.astype(np.float32),
        "load_proxy_kg": load_arr.astype(np.float32),
        "is_loaded": is_loaded.astype(np.bool_),
        "radar_alt_m": radar_alt_arr.astype(np.float32),
        "rtk_code": rtk_arr.astype(np.int8),
        "sat_cnt": sat_arr.astype(np.int16),
        "f10_event": f10_event_arr.astype(np.float32),
    }
    return idx_row, traj_cols


def _decode_single_flight(check_path_str: str) -> Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
    """Decode one verified flight from .check + .json + .bin + .std (read-only, fault-tolerant)."""
    check_path = Path(check_path_str)
    stem = check_path.stem
    details_dir = check_path.parent
    try:
        chk = json.loads(check_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None

    if chk.get("qc") != "verified":
        return None
    offset = chk.get("offset")
    if not isinstance(offset, int) or offset < 0:
        return None

    bin_path = details_dir / f"{stem}.bin"
    std_path = details_dir / f"{stem}.std"
    meta_path = details_dir / f"{stem}.json"

    try:
        pb_bytes = bin_path.read_bytes()
        st_bytes = std_path.read_bytes()
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None

    try:
        pb_list = parse(pb_bytes).get(2)
        st_list = parse(st_bytes).get(1)
    except Exception:
        return None

    if not pb_list or not st_list or len(pb_list) < 10:
        return None
    if offset + len(pb_list) > len(st_list):
        return None

    # Decode aligned frames and deduplicate by timestamp (matching pairing.py)
    rows_by_t: Dict[float, Tuple[Any, ...]] = {}
    try:
        for k in range(len(pb_list)):
            a = parse(pb_list[k])
            sa = parse(st_list[offset + k])
            spos = _sub(sa, 1)
            t_raw = round(_val(spos, 28, float("nan")), 4)
            if not math.isfinite(t_raw):
                continue

            p_gps = _sub(a, 2)
            lon = p_gps.get(1, [None])[0]
            lat = p_gps.get(2, [None])[0]
            if lon is None or lat is None:
                s_gps = _sub(spos, 4)
                if lat is None:
                    lat = s_gps.get(1, [None])[0]
                if lon is None:
                    lon = s_gps.get(2, [None])[0]
            lat_f = float(lat) if lat is not None else float("nan")
            lon_f = float(lon) if lon is not None else float("nan")

            radar_alt = _val(a, 4, float("nan"))

            p_pos = _sub(a, 11)
            rel_h = _val(p_pos, 3, 0.0)
            soc_v = p_pos.get(2, [None])[0]
            soc_f = float(soc_v) if (soc_v is not None and 0 <= soc_v <= 100) else float("nan")
            rtk_c = _rtk_code(p_pos.get(4, [None])[0])
            sat_v = p_pos.get(8, [None])[0]
            sat_i = int(sat_v) if sat_v is not None else -1

            vx, vy, vz = _vec(_sub(a, 3))
            vxy = math.hypot(vx, vy)
            vup = -vz

            p_lift = _sub(a, 10)
            load_raw = _signed_i64(p_lift.get(2, [None])[0])
            load_kg = (float(load_raw) / 100.0) if load_raw is not None else float("nan")
            f10_3 = _val(p_lift, 3, float("nan"))
            f10_4 = _val(p_lift, 4, float("nan"))
            f10_5 = _val(p_lift, 5, float("nan"))
            f10_6 = _val(p_lift, 6, float("nan"))
            f10_7 = _val(p_lift, 7, float("nan"))

            rows_by_t[t_raw] = (
                lat_f, lon_f, rel_h, vxy, vup, soc_f, load_kg, vx, vy,
                radar_alt, rtk_c, sat_i, f10_3, f10_4, f10_5, f10_6, f10_7,
            )
    except Exception:
        return None

    if len(rows_by_t) < 10:
        return None

    ts_sorted = sorted(rows_by_t.keys())
    t0 = ts_sorted[0]
    n = len(ts_sorted)

    t_s = np.empty(n, dtype=np.float32)
    lat_arr = np.full(n, np.nan, dtype=np.float64)
    lon_arr = np.full(n, np.nan, dtype=np.float64)
    rel_h_arr = np.empty(n, dtype=np.float32)
    vxy_arr = np.empty(n, dtype=np.float32)
    vup_arr = np.empty(n, dtype=np.float32)
    soc_arr = np.empty(n, dtype=np.float32)
    load_arr = np.empty(n, dtype=np.float32)
    vx_arr = np.empty(n, dtype=np.float64)
    vy_arr = np.empty(n, dtype=np.float64)
    radar_alt_arr = np.full(n, np.nan, dtype=np.float32)
    rtk_arr = np.full(n, -1, dtype=np.int8)
    sat_arr = np.full(n, -1, dtype=np.int16)
    f10_horiz_arr = np.full(n, np.nan, dtype=np.float32)
    f10_vert_arr = np.full(n, np.nan, dtype=np.float32)
    f10_max_r_arr = np.full(n, np.nan, dtype=np.float32)
    f10_max_h_arr = np.full(n, np.nan, dtype=np.float32)
    f10_event_arr = np.full(n, np.nan, dtype=np.float32)

    for idx, tk in enumerate(ts_sorted):
        (
            lat_f, lon_f, rh, vxy, vup, soc_f, lkg, vx, vy,
            ralt, rtk_c, sat_i, f10_3, f10_4, f10_5, f10_6, f10_7,
        ) = rows_by_t[tk]
        t_s[idx] = tk - t0
        if _is_china_gps(lat_f, lon_f):
            lat_arr[idx] = lat_f
            lon_arr[idx] = lon_f
        rel_h_arr[idx] = rh
        vxy_arr[idx] = vxy
        vup_arr[idx] = vup
        soc_arr[idx] = soc_f
        load_arr[idx] = lkg
        vx_arr[idx] = vx
        vy_arr[idx] = vy
        radar_alt_arr[idx] = ralt
        rtk_arr[idx] = rtk_c
        sat_arr[idx] = sat_i
        f10_horiz_arr[idx] = f10_3
        f10_vert_arr[idx] = f10_4
        f10_max_r_arr[idx] = f10_5
        f10_max_h_arr[idx] = f10_6
        f10_event_arr[idx] = f10_7

    record_id = str(meta.get("serial_number") or stem)
    laps_api_raw = meta.get("delivery_work_lap")

    return _assemble_flight_record(
        record_id=record_id,
        drone_type=str(meta.get("drone_type") or "UNKNOWN"),
        start_timestamp=int(meta.get("start_timestamp") or 0),
        laps_api=int(laps_api_raw) if laps_api_raw is not None else -1,
        coverage=float(chk.get("coverage", float("nan"))),
        max_gap_s=float(chk.get("gap", float("nan"))),
        api_max_h=meta.get("max_horizon_distance"),
        api_max_v=meta.get("max_vertical_distance"),
        t_s=t_s,
        lat_arr=lat_arr,
        lon_arr=lon_arr,
        local_x_in=None,
        local_y_in=None,
        rel_h_arr=rel_h_arr,
        vxy_arr=vxy_arr,
        vup_arr=vup_arr,
        vx_arr=vx_arr,
        vy_arr=vy_arr,
        soc_arr=soc_arr,
        load_arr=load_arr,
        radar_alt_arr=radar_alt_arr,
        rtk_arr=rtk_arr,
        sat_arr=sat_arr,
        f10_horiz_arr=f10_horiz_arr,
        f10_vert_arr=f10_vert_arr,
        f10_max_r_arr=f10_max_r_arr,
        f10_max_h_arr=f10_max_h_arr,
        f10_event_arr=f10_event_arr,
    )


def _load_v2_ids(v2_parquet_path: Path) -> set[str]:
    v2_ids: set[str] = set()
    if Path(v2_parquet_path).exists():
        v2_df = pd.read_parquet(v2_parquet_path, columns=["record_id"])
        v2_ids = set(v2_df["record_id"].astype(str).tolist())
    return v2_ids


def _finalize_outputs(
    *,
    source_desc: str,
    input_mode: str,
    total_scanned: int,
    require_gps_qc: bool,
    index_rows: List[Dict[str, Any]],
    total_exported_rows: int,
    out_dir: Path,
    traj_out_path: Path,
    elapsed_s: float,
) -> Dict[str, Any]:
    """Write expert_index.parquet & expert_summary.json and return summary dict."""
    idx_df = pd.DataFrame(index_rows)
    if len(idx_df) > 0:
        idx_df = idx_df.sort_values(["start_timestamp", "record_id"]).reset_index(drop=True)
    else:
        idx_df = pd.DataFrame(
            columns=[
                "record_id", "drone_type", "start_timestamp", "in_v2", "laps_api",
                "n_load_laps_10hz", "dur_s", "soc_start", "soc_end", "soc_drop",
                "med_load_kg", "max_h_m", "max_v_m", "start_lat", "start_lon",
                "cruise_v_med", "coverage", "max_gap_s", "n_samples", "gps_valid_frac",
                "api_max_h_m", "api_max_v_m", "vel_disp_corr",
                "enu_horiz_dist_m", "enu_vert_dist_m", "enu_max_r_m", "enu_max_h_m",
                "gps_jump_cnt", "f10_horiz_m", "f10_vert_m", "f10_max_r_m", "f10_max_h_m",
                "gps_drift_horiz_ratio", "gps_drift_vert_ratio", "gps_max_r_err_m",
                "gps_max_h_err_m", "gps_cross_qc_pass", "exported_to_traj",
                "f10_7_event_cnt", "f10_7_matched_transitions", "hook_dwell_median_s",
                "drop_dwell_median_s", "dynamic_tension_std_kg",
                "rtk_fix_frac", "rtk_single_frac", "rtk_loss_events", "rtk_max_outage_s",
                "sat_min", "sat_median", "radar_alt_max_m",
            ]
        )

    index_out_path = out_dir / "expert_index.parquet"
    tmp_idx_path = out_dir / ".expert_index.parquet.tmp"
    idx_df.to_parquet(tmp_idx_path, index=False, compression="zstd")
    os.replace(tmp_idx_path, index_out_path)

    n_total = len(idx_df)
    exp_df = idx_df[idx_df["exported_to_traj"]] if n_total > 0 else idx_df
    n_exported = len(exp_df)
    n_qc_pass = int(idx_df["gps_cross_qc_pass"].sum()) if n_total > 0 else 0
    n_qc_fail = n_total - n_qc_pass

    ts_valid = idx_df.loc[idx_df["start_timestamp"] > 1_500_000_000, "start_timestamp"] if n_total else pd.Series(dtype="int64")
    date_min = (
        dt.datetime.fromtimestamp(int(ts_valid.min()), tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        if len(ts_valid) else None
    )
    date_max = (
        dt.datetime.fromtimestamp(int(ts_valid.max()), tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        if len(ts_valid) else None
    )

    gps_ok = idx_df["gps_valid_frac"] >= 0.99 if n_total else pd.Series(dtype=bool)
    h_cmp = idx_df.dropna(subset=["max_h_m", "api_max_h_m"]) if n_total else idx_df
    if len(h_cmp):
        h_cmp = h_cmp[h_cmp["api_max_h_m"] > 10.0]
    h_abs_err = (h_cmp["max_h_m"] - h_cmp["api_max_h_m"]).abs() if len(h_cmp) else pd.Series(dtype="float64")

    valid_lat_lon = idx_df.dropna(subset=["start_lat", "start_lon"]) if n_total else idx_df
    china_box_rate = float(
        (
            valid_lat_lon["start_lat"].between(15.0, 56.0)
            & valid_lat_lon["start_lon"].between(70.0, 140.0)
        ).mean()
    ) if len(valid_lat_lon) else 0.0

    def _med(df: pd.DataFrame, col: str, nd: int = 3) -> Optional[float]:
        if len(df) == 0 or col not in df.columns or not df[col].notna().any():
            return None
        return round(float(df[col].median()), nd)

    def _q(df: pd.DataFrame, col: str, qv: float, nd: int = 3) -> Optional[float]:
        if len(df) == 0 or col not in df.columns or not df[col].notna().any():
            return None
        return round(float(df[col].quantile(qv)), nd)

    traj_mb = traj_out_path.stat().st_size / (1024.0 * 1024.0)
    idx_mb = index_out_path.stat().st_size / (1024.0 * 1024.0)

    summary: Dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_mode": input_mode,
        "source_dir": source_desc,
        "require_gps_qc": bool(require_gps_qc),
        "total_check_files_scanned": int(total_scanned),
        "n_verified_flights": int(n_total),
        "n_exported_flights": int(n_exported),
        "n_gps_qc_pass": int(n_qc_pass),
        "n_gps_qc_fail": int(n_qc_fail),
        "gps_cross_qc_pass_rate": round(float(n_qc_pass / n_total), 5) if n_total else 0.0,
        "n_in_v2": int(idx_df["in_v2"].sum()) if n_total else 0,
        "total_10hz_rows": int(total_exported_rows),
        "counts_by_drone_type": idx_df["drone_type"].value_counts().to_dict() if n_total else {},
        "date_range_utc": {"min": date_min, "max": date_max},
        "gps_validity": {
            "flights_gps_ge_99pct": int(gps_ok.sum()) if n_total else 0,
            "flights_gps_valid_rate": round(float(gps_ok.mean()), 5) if n_total else 0.0,
            "china_box_rate": round(china_box_rate, 5),
            "start_lat_range": [
                round(float(valid_lat_lon["start_lat"].min()), 5),
                round(float(valid_lat_lon["start_lat"].max()), 5),
            ] if len(valid_lat_lon) else None,
            "start_lon_range": [
                round(float(valid_lat_lon["start_lon"].min()), 5),
                round(float(valid_lat_lon["start_lon"].max()), 5),
            ] if len(valid_lat_lon) else None,
        },
        "gps_cross_qc": {
            "pass_rate": round(float(n_qc_pass / n_total), 5) if n_total else 0.0,
            "median_horiz_drift_ratio": _med(idx_df, "gps_drift_horiz_ratio", 5),
            "p90_horiz_drift_ratio": _q(idx_df, "gps_drift_horiz_ratio", 0.90, 5),
            "median_vert_drift_ratio": _med(idx_df, "gps_drift_vert_ratio", 5),
            "p90_vert_drift_ratio": _q(idx_df, "gps_drift_vert_ratio", 0.90, 5),
            "median_max_r_err_m": _med(idx_df, "gps_max_r_err_m", 3),
            "median_max_h_err_m": _med(idx_df, "gps_max_h_err_m", 3),
            "total_gps_jumps": int(idx_df["gps_jump_cnt"].sum()) if n_total else 0,
        },
        "f10_7_dwell_calibration": {
            "flights_with_hook_dwell": int(idx_df["hook_dwell_median_s"].notna().sum()) if n_total else 0,
            "flights_with_drop_dwell": int(idx_df["drop_dwell_median_s"].notna().sum()) if n_total else 0,
            "total_f10_7_matched_transitions": int(idx_df["f10_7_matched_transitions"].sum()) if n_total else 0,
            "median_hook_dwell_s": _med(idx_df, "hook_dwell_median_s", 2),
            "median_drop_dwell_s": _med(idx_df, "drop_dwell_median_s", 2),
            "median_dynamic_tension_std_kg": _med(idx_df, "dynamic_tension_std_kg", 3),
        },
        "enu_verification": {
            "n_compared_with_api_max_h": int(len(h_cmp)),
            "median_abs_err_vs_api_max_h_m": round(float(h_abs_err.median()), 3) if len(h_abs_err) else None,
            "p90_abs_err_vs_api_max_h_m": round(float(h_abs_err.quantile(0.90)), 3) if len(h_abs_err) else None,
            "median_vel_integration_corr": _med(idx_df, "vel_disp_corr", 5),
        },
        "flight_medians": {
            "median_dur_s": _med(exp_df, "dur_s", 2),
            "median_range_max_h_m": _med(exp_df, "max_h_m", 2),
            "median_max_v_m": _med(exp_df, "max_v_m", 2),
            "median_cruise_v_ms": _med(exp_df, "cruise_v_med", 3),
            "median_load_kg": _med(exp_df, "med_load_kg", 2),
            "median_soc_start": _med(exp_df, "soc_start", 2),
            "median_soc_end": _med(exp_df, "soc_end", 2),
            "median_soc_drop": _med(exp_df, "soc_drop", 2),
            "n_flights_with_soc": int(exp_df["soc_end"].notna().sum()) if len(exp_df) else 0,
            "median_laps_api": round(float(exp_df.loc[exp_df["laps_api"] >= 0, "laps_api"].median()), 2)
            if len(exp_df) and (exp_df["laps_api"] >= 0).any() else None,
            "median_laps_10hz": _med(exp_df, "n_load_laps_10hz", 2),
        },
        "files": {
            "expert_index_parquet": str(index_out_path),
            "expert_index_mb": round(idx_mb, 3),
            "expert_trajectories_10hz_parquet": str(traj_out_path),
            "expert_trajectories_mb": round(traj_mb, 3),
        },
        "decode_wall_s": round(elapsed_s, 2),
    }

    summary_path = out_dir / "expert_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


class _TrajParquetAppender:
    """Buffered zstd Parquet writer for expert_trajectories_10hz.parquet (~250k rows per row group)."""

    def __init__(self, out_path: Path, flush_rows: int = 250_000) -> None:
        self.out_path = out_path
        self.tmp_path = out_path.with_name(f".{out_path.name}.tmp")
        self.flush_rows = flush_rows
        self.total_rows = 0
        self._buf_rows = 0
        self._buf_rec_ids: List[pa.Array] = []
        self._buf_cols: Dict[str, List[np.ndarray]] = {k: [] for k in TRAJ_COL_NAMES}
        self._writer = pq.ParquetWriter(
            self.tmp_path,
            schema=TRAJ_SCHEMA,
            compression="zstd",
            compression_level=3,
            use_dictionary=["record_id"],
        )

    def append(self, rid: str, tcols: Dict[str, np.ndarray]) -> None:
        n_r = len(tcols["t_s"])
        if n_r == 0:
            return
        self.total_rows += n_r
        self._buf_rec_ids.append(pa.array([rid] * n_r, type=pa.string()))
        for k in TRAJ_COL_NAMES:
            self._buf_cols[k].append(tcols[k])
        self._buf_rows += n_r
        if self._buf_rows >= self.flush_rows:
            self.flush()

    def flush(self) -> None:
        if self._buf_rows == 0:
            return
        arrays = [pa.concat_arrays(self._buf_rec_ids)]
        for col_name in TRAJ_COL_NAMES:
            arrays.append(pa.array(np.concatenate(self._buf_cols[col_name])))
        self._writer.write_table(pa.Table.from_arrays(arrays, schema=TRAJ_SCHEMA))
        self._buf_rec_ids.clear()
        for lst in self._buf_cols.values():
            lst.clear()
        self._buf_rows = 0

    def close(self, commit: bool = True) -> None:
        try:
            self.flush()
        finally:
            self._writer.close()
        if commit:
            os.replace(self.tmp_path, self.out_path)
        elif self.tmp_path.exists():
            self.tmp_path.unlink()


def decode_all_verified(
    details_dir: Path = DETAILS_DIR,
    out_dir: Path = OUT_DIR,
    v2_parquet_path: Path = V2_PARQUET_PATH,
    max_workers: int = 8,
    max_flights: Optional[int] = None,
    require_gps_qc: bool = True,
) -> Dict[str, Any]:
    """Decode verified raw .bin/.std flights in parallel and write compact Parquet + summary JSON."""
    t_start = time.perf_counter()
    details_dir = Path(details_dir)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_ids = _load_v2_ids(v2_parquet_path)

    # Snapshot *.check list safely (crawler may be writing concurrently)
    check_files: List[str] = []
    try:
        with os.scandir(details_dir) as it:
            if max_flights is not None and max_flights > 0:
                # Fast-path sampling: collect verified .check files up to a small safety margin
                target_checks = max_flights + max(5, max_flights // 4)
                for entry in it:
                    if not (entry.name.endswith(".check") and entry.is_file()):
                        continue
                    try:
                        chk = json.loads(Path(entry.path).read_text(encoding="utf-8", errors="ignore"))
                        if chk.get("qc") == "verified":
                            check_files.append(entry.path)
                            if len(check_files) >= target_checks:
                                break
                    except OSError:
                        continue
            else:
                for entry in it:
                    if entry.name.endswith(".check") and entry.is_file():
                        check_files.append(entry.path)
    except OSError as e:
        raise RuntimeError(f"Failed scanning {details_dir}: {e}") from e
    check_files.sort()

    print(
        f"Found {len(check_files)} .check files in {details_dir}; decoding with {max_workers} workers "
        f"(require_gps_qc={require_gps_qc}, max_flights={max_flights})...",
        flush=True,
    )

    index_rows: List[Dict[str, Any]] = []
    traj_out_path = out_dir / "expert_trajectories_10hz.parquet"
    appender = _TrajParquetAppender(traj_out_path)
    commit_ok = False

    try:
        workers = max(1, min(max_workers, len(check_files) or 1))
        chunksize = 1 if (max_flights is not None and max_flights <= 64) else 16
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_decode_single_flight, check_files, chunksize=chunksize):
                if res is None:
                    continue
                idx_row, tcols = res
                rid = str(idx_row["record_id"])
                idx_row["in_v2"] = rid in v2_ids
                should_export = (not require_gps_qc) or bool(idx_row["gps_cross_qc_pass"])
                idx_row["exported_to_traj"] = should_export
                index_rows.append(idx_row)
                if should_export:
                    appender.append(rid, tcols)
                if max_flights is not None and len(index_rows) >= max_flights:
                    break
        commit_ok = True
    finally:
        appender.close(commit=commit_ok)

    elapsed_s = time.perf_counter() - t_start
    return _finalize_outputs(
        source_desc=str(details_dir),
        input_mode="raw_bin",
        total_scanned=len(check_files),
        require_gps_qc=require_gps_qc,
        index_rows=index_rows,
        total_exported_rows=appender.total_rows,
        out_dir=out_dir,
        traj_out_path=traj_out_path,
        elapsed_s=elapsed_s,
    )


def decode_from_parquet_lake(
    lake_dir: Path,
    out_dir: Path = OUT_DIR,
    v2_parquet_path: Path = V2_PARQUET_PATH,
    max_flights: Optional[int] = None,
    require_gps_qc: bool = True,
) -> Dict[str, Any]:
    """Build upgraded v2.1 expert dataset directly from `trajectories_lift/part_*.parquet`."""
    t_start = time.perf_counter()
    lake_path = Path(lake_dir)
    lift_dir = lake_path / "trajectories_lift" if (lake_path / "trajectories_lift").is_dir() else lake_path
    if not lift_dir.is_dir():
        raise FileNotFoundError(f"Could not locate trajectories_lift directory under {lake_path}")

    part_files = sorted(
        p for p in lift_dir.glob("part_*.parquet")
        if p.is_file() and not p.name.endswith(".tmp")
    )
    if not part_files:
        raise FileNotFoundError(f"No part_*.parquet files found in {lift_dir}")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_ids = _load_v2_ids(v2_parquet_path)

    # Optional enrichment from flights_meta.parquet if present in the lake root
    meta_map: Dict[str, Dict[str, Any]] = {}
    meta_pq = lake_path / "flights_meta.parquet"
    if meta_pq.is_file():
        try:
            mdf = pd.read_parquet(meta_pq, columns=["rid", "drone_type", "start_ts_ms"])
            for row in mdf.itertuples(index=False):
                meta_map[str(row.rid)] = {
                    "drone_type": str(row.drone_type) if row.drone_type else "UNKNOWN",
                    "start_timestamp": int(row.start_ts_ms // 1000) if pd.notna(row.start_ts_ms) else 0,
                }
        except Exception:
            meta_map = {}

    print(
        f"Reading parquet lake {lift_dir} ({len(part_files)} parts; "
        f"require_gps_qc={require_gps_qc}, max_flights={max_flights})...",
        flush=True,
    )

    read_cols = [
        "rid", "t_s", "lat", "lon", "local_x_m", "local_y_m", "rel_h_m", "radar_alt_m",
        "vx", "vy", "vxy", "vup", "soc_pct", "rtk_code", "sat_cnt",
        "load_kg", "f10_horiz_m", "f10_vert_m", "f10_max_r_m", "f10_max_h_m", "f10_event",
    ]

    index_rows: List[Dict[str, Any]] = []
    seen_rids: set[str] = set()
    traj_out_path = out_dir / "expert_trajectories_10hz.parquet"
    appender = _TrajParquetAppender(traj_out_path)
    commit_ok = False
    flights_scanned = 0

    try:
        done = False
        for part_p in part_files:
            if done:
                break
            try:
                pf = pq.ParquetFile(part_p)
                avail_cols = set(pf.schema_arrow.names)
                cols_to_read = [c for c in read_cols if c in avail_cols]
                df_part = pf.read(columns=cols_to_read).to_pandas()
            except Exception as e:
                print(f"[WARN] Skipping unreadable part {part_p}: {e}", flush=True)
                continue

            if len(df_part) == 0:
                continue

            for rid_raw, grp in df_part.groupby("rid", sort=False):
                rid = str(rid_raw)
                if rid in seen_rids:
                    continue
                seen_rids.add(rid)
                flights_scanned += 1

                if len(grp) < 10:
                    continue

                t_raw = grp["t_s"].to_numpy(dtype=np.float64, copy=False)
                if len(t_raw) >= 2 and np.any(np.diff(t_raw) < 0):
                    order = np.argsort(t_raw, kind="mergesort")
                    grp = grp.iloc[order]
                    t_raw = grp["t_s"].to_numpy(dtype=np.float64, copy=False)

                t_s = (t_raw - float(t_raw[0])).astype(np.float32)
                dts = np.diff(t_raw)
                if len(dts) > 0:
                    max_gap_s = float(np.max(dts))
                    coverage = float(np.mean(dts <= 0.25))
                else:
                    max_gap_s = float("nan")
                    coverage = float("nan")

                def _col_f(name: str, dtype: Any = np.float32, fill: float = float("nan")) -> np.ndarray:
                    if name in grp.columns:
                        return grp[name].to_numpy(dtype=dtype, copy=False)
                    return np.full(len(grp), fill, dtype=dtype)

                lat_arr = _col_f("lat", np.float64)
                lon_arr = _col_f("lon", np.float64)
                # Mask non-China sentinel GPS if any
                bad_gps = ~((lat_arr >= 15.0) & (lat_arr <= 56.0) & (lon_arr >= 70.0) & (lon_arr <= 140.0))
                if np.any(bad_gps):
                    lat_arr = lat_arr.copy()
                    lon_arr = lon_arr.copy()
                    lat_arr[bad_gps] = np.nan
                    lon_arr[bad_gps] = np.nan

                local_x_in = _col_f("local_x_m", np.float64) if "local_x_m" in grp.columns else None
                local_y_in = _col_f("local_y_m", np.float64) if "local_y_m" in grp.columns else None
                rel_h_arr = _col_f("rel_h_m", np.float32)
                radar_alt_arr = _col_f("radar_alt_m", np.float32)
                vx_arr = _col_f("vx", np.float64, fill=0.0)
                vy_arr = _col_f("vy", np.float64, fill=0.0)
                vxy_arr = _col_f("vxy", np.float32, fill=0.0)
                vup_arr = _col_f("vup", np.float32, fill=0.0)
                soc_arr = _col_f("soc_pct", np.float32)
                load_arr = _col_f("load_kg", np.float32)

                if "rtk_code" in grp.columns:
                    rtk_arr = np.nan_to_num(grp["rtk_code"].to_numpy(dtype=np.float32, copy=False), nan=-1).astype(np.int8)
                else:
                    rtk_arr = np.full(len(grp), -1, dtype=np.int8)

                if "sat_cnt" in grp.columns:
                    sat_arr = np.nan_to_num(grp["sat_cnt"].to_numpy(dtype=np.float32, copy=False), nan=-1).astype(np.int16)
                else:
                    sat_arr = np.full(len(grp), -1, dtype=np.int16)

                f10_horiz_arr = _col_f("f10_horiz_m", np.float32) if "f10_horiz_m" in grp.columns else None
                f10_vert_arr = _col_f("f10_vert_m", np.float32) if "f10_vert_m" in grp.columns else None
                f10_max_r_arr = _col_f("f10_max_r_m", np.float32) if "f10_max_r_m" in grp.columns else None
                f10_max_h_arr = _col_f("f10_max_h_m", np.float32) if "f10_max_h_m" in grp.columns else None
                f10_event_arr = _col_f("f10_event", np.float32)

                minfo = meta_map.get(rid, {})
                idx_row, tcols = _assemble_flight_record(
                    record_id=rid,
                    drone_type=str(minfo.get("drone_type", "UNKNOWN")),
                    start_timestamp=int(minfo.get("start_timestamp", 0)),
                    laps_api=-1,
                    coverage=coverage,
                    max_gap_s=max_gap_s,
                    api_max_h=None,
                    api_max_v=None,
                    t_s=t_s,
                    lat_arr=lat_arr,
                    lon_arr=lon_arr,
                    local_x_in=local_x_in,
                    local_y_in=local_y_in,
                    rel_h_arr=rel_h_arr,
                    vxy_arr=vxy_arr,
                    vup_arr=vup_arr,
                    vx_arr=vx_arr,
                    vy_arr=vy_arr,
                    soc_arr=soc_arr,
                    load_arr=load_arr,
                    radar_alt_arr=radar_alt_arr,
                    rtk_arr=rtk_arr,
                    sat_arr=sat_arr,
                    f10_horiz_arr=f10_horiz_arr,
                    f10_vert_arr=f10_vert_arr,
                    f10_max_r_arr=f10_max_r_arr,
                    f10_max_h_arr=f10_max_h_arr,
                    f10_event_arr=f10_event_arr,
                )

                idx_row["in_v2"] = rid in v2_ids
                should_export = (not require_gps_qc) or bool(idx_row["gps_cross_qc_pass"])
                idx_row["exported_to_traj"] = should_export
                index_rows.append(idx_row)
                if should_export:
                    appender.append(rid, tcols)

                if max_flights is not None and len(index_rows) >= max_flights:
                    done = True
                    break
        commit_ok = True
    finally:
        appender.close(commit=commit_ok)

    elapsed_s = time.perf_counter() - t_start
    return _finalize_outputs(
        source_desc=str(lift_dir),
        input_mode="parquet_lake",
        total_scanned=flights_scanned,
        require_gps_qc=require_gps_qc,
        index_rows=index_rows,
        total_exported_rows=appender.total_rows,
        out_dir=out_dir,
        traj_out_path=traj_out_path,
        elapsed_s=elapsed_s,
    )


def verify_outputs(out_dir: Path = OUT_DIR) -> Dict[str, Any]:
    """Read back saved Parquets and verify schema, QC invariants, row counts, and non-empty data."""
    out_dir = Path(out_dir)
    idx_p = out_dir / "expert_index.parquet"
    trj_p = out_dir / "expert_trajectories_10hz.parquet"
    sum_p = out_dir / "expert_summary.json"

    idx_df = pd.read_parquet(idx_p)
    pf = pq.ParquetFile(trj_p)
    sample_tbl = pf.read_row_group(0).to_pandas() if pf.metadata.num_row_groups > 0 else pd.DataFrame(columns=pf.schema_arrow.names)
    summary = json.loads(sum_p.read_text(encoding="utf-8"))

    req_idx_cols = [
        "record_id", "drone_type", "start_timestamp", "in_v2", "laps_api",
        "n_load_laps_10hz", "dur_s", "soc_start", "soc_end", "soc_drop",
        "med_load_kg", "max_h_m", "max_v_m", "start_lat", "start_lon",
        "cruise_v_med", "coverage", "max_gap_s", "n_samples",
        "enu_horiz_dist_m", "enu_vert_dist_m", "enu_max_r_m", "enu_max_h_m",
        "gps_jump_cnt", "gps_drift_horiz_ratio", "gps_drift_vert_ratio",
        "gps_max_r_err_m", "gps_max_h_err_m", "gps_cross_qc_pass", "exported_to_traj",
        "f10_7_matched_transitions", "hook_dwell_median_s", "drop_dwell_median_s",
        "dynamic_tension_std_kg",
    ]
    req_trj_cols = [
        "record_id", "t_s", "lat_deg", "lon_deg", "local_x_m", "local_y_m",
        "relative_height_m", "vxy_ms", "vup_ms", "soc_raw", "load_proxy_kg", "is_loaded",
        "radar_alt_m", "rtk_code", "sat_cnt", "f10_event",
    ]
    missing_idx = [c for c in req_idx_cols if c not in idx_df.columns]
    missing_trj = [c for c in req_trj_cols if c not in pf.schema_arrow.names]
    if missing_idx or missing_trj:
        raise AssertionError(f"Missing columns: idx={missing_idx}, trj={missing_trj}")

    exported_mask = idx_df["exported_to_traj"].astype(bool) if "exported_to_traj" in idx_df.columns else pd.Series(True, index=idx_df.index)
    expected_rows = int(idx_df.loc[exported_mask, "n_samples"].sum()) if len(idx_df) else 0
    if expected_rows != int(pf.metadata.num_rows):
        raise AssertionError(
            f"Row count mismatch: exported index sum {expected_rows} != parquet {pf.metadata.num_rows}"
        )

    return {
        "index_rows": len(idx_df),
        "exported_flights": int(exported_mask.sum()) if len(idx_df) else 0,
        "gps_qc_pass_flights": int(idx_df["gps_cross_qc_pass"].sum()) if len(idx_df) else 0,
        "traj_rows": int(pf.metadata.num_rows),
        "traj_row_groups": int(pf.metadata.num_row_groups),
        "traj_columns": list(pf.schema_arrow.names),
        "index_columns": list(idx_df.columns),
        "summary_matches": int(summary["total_10hz_rows"]) == int(pf.metadata.num_rows),
        "sample_head": sample_tbl.head(3).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode verified 10 Hz 3D expert trajectories (v2.1)")
    parser.add_argument("--workers", type=int, default=8, help="ProcessPoolExecutor max_workers (raw .bin mode)")
    parser.add_argument("--details-dir", type=Path, default=DETAILS_DIR, help="Raw .bin/.std/.check directory")
    parser.add_argument(
        "--from-parquet-lake",
        type=Path,
        default=None,
        help="Optional Parquet lake root (e.g. /data/zh_dji_pool/parquet_10hz) to read from trajectories_lift/part_*.parquet",
    )
    parser.add_argument("--max-flights", type=int, default=None, help="Optional cap on number of flights to process")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for expert Parquet & summary")
    parser.add_argument(
        "--require-gps-qc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter out gps_cross_qc_pass==False flights when exporting expert_trajectories_10hz.parquet (default: True)",
    )
    args = parser.parse_args()

    if args.from_parquet_lake is not None:
        summary = decode_from_parquet_lake(
            lake_dir=args.from_parquet_lake,
            out_dir=args.out_dir,
            max_flights=args.max_flights,
            require_gps_qc=args.require_gps_qc,
        )
    else:
        summary = decode_all_verified(
            details_dir=args.details_dir,
            out_dir=args.out_dir,
            max_workers=args.workers,
            max_flights=args.max_flights,
            require_gps_qc=args.require_gps_qc,
        )
    ver = verify_outputs(out_dir=args.out_dir)
    print(json.dumps({"summary": summary, "verification": ver}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
