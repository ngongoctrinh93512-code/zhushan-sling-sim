"""
Real-Time Interactive Flight Monitor Server (FastAPI + WebSocket)
for the Zhushan UAV Bamboo-Sling Platform.

Endpoints:
  GET  /                         -> Self-contained HTML5 Canvas Cockpit UI
  GET  /api/health               -> Health & backend capabilities
  GET  /api/sites                -> 20-site manifest (+ case80505_v5 fallback) & airframes
  GET  /api/site/{site_id}/profile -> Real DEM valley profile + downsampled top-down heightmap
  WS   /ws/sim                   -> Real-time 10-20 Hz telemetry stream + live parameter hot-update

Launch:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/bamboo_mujoco_sim/.venv/bin/python -m zhushan_env.live_monitor_server \
      --host 127.0.0.1 --port 8795
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Enforce single-threaded BLAS/OMP before importing numpy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

ZHUSHAN_ENV_DIR = Path(__file__).resolve().parent
SIM_ROOT = ZHUSHAN_ENV_DIR.parent
V5_IRL_DIR = SIM_ROOT / "v5_irl"
STATIC_INDEX_PATH = ZHUSHAN_ENV_DIR / "static" / "index.html"
MANIFEST_PATH = ZHUSHAN_ENV_DIR / "scenes_20" / "manifest_20sites.json"
FALLBACK_CASE80505_DIR = V5_IRL_DIR / "scenes" / "case80505_v5"
V5_RESULTS_PATH = V5_IRL_DIR / "v5_results.json"

if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

AIRFRAMES_INFO: Dict[str, Dict[str, Any]] = {
    "T100S": {
        "name": "T100S",
        "label": "DJI FlyCart T100S (93.4 kg / 2.15 kWh)",
        "empty_kg": 54.9,
        "cap_kg": 93.4,
        "nominal_kwh": 2.1525,
        "v_cruise": 12.0,
        "default_payload_kg": 72.0,
    },
    "T100": {
        "name": "T100",
        "label": "DJI FlyCart T100 (83.4 kg / 2.15 kWh)",
        "empty_kg": 64.9,
        "cap_kg": 83.4,
        "nominal_kwh": 2.1525,
        "v_cruise": 10.5,
        "default_payload_kg": 68.0,
    },
    "T70": {
        "name": "T70",
        "label": "DJI FlyCart T70 (65.0 kg / 1.54 kWh)",
        "empty_kg": 48.0,
        "cap_kg": 65.0,
        "nominal_kwh": 1.5400,
        "v_cruise": 10.0,
        "default_payload_kg": 55.0,
    },
    "Future120": {
        "name": "Future120",
        "label": "Future120 重载概念机 (120 kg / 2.80 kWh)",
        "empty_kg": 72.0,
        "cap_kg": 120.0,
        "nominal_kwh": 2.8000,
        "v_cruise": 12.5,
        "default_payload_kg": 105.0,
    },
}

POLICIES_INFO: List[Dict[str, str]] = [
    {"id": "v5_baseline", "label": "V5 理性飞手 (Rust Bellman IRL)"},
    {"id": "heuristic_90dod", "label": "90% DoD 启发式基线"},
]


# ---------------------------------------------------------------------------
# Site & DEM helpers
# ---------------------------------------------------------------------------

def _fallback_case80505_site() -> Dict[str, Any]:
    meta_path = FALLBACK_CASE80505_DIR / "scene_meta.json"
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    pad_a = meta.get("pad_A", [0.0, 0.0, 124.52])
    pad_b = meta.get("pad_B", [255.09, 0.0, 74.08])
    return {
        "site_id": meta.get("scene_id", "case80505_v5"),
        "scene_dir": str(FALLBACK_CASE80505_DIR),
        "d_m": float(meta.get("distance_m", 255.09)),
        "dh_m": float(meta.get("dz_m", -50.44)),
        "slope_far_deg": float(meta.get("slope_deg_mean", 24.46)),
        "slope_bin": "15-25°",
        "elev_base_m": float(meta.get("z_origin", 508.73)) + float(pad_b[2] if len(pad_b) > 2 else 74.08),
        "pad_a_xy": [float(pad_a[0]), float(pad_a[1])],
        "pad_b_xy": [float(pad_b[0]), float(pad_b[1])],
        "emp_mean_laps": 4.44,
        "emp_med_payload_kg": 72.0,
        "emp_n_sorties": 100,
    }


def get_available_sites() -> Tuple[List[Dict[str, Any]], bool]:
    """Return (sites_list, manifest_loaded)."""
    sites: List[Dict[str, Any]] = []
    manifest_loaded = False

    try:
        from zhushan_env.site_library import load_site_manifest  # type: ignore
        loaded = load_site_manifest()
        if isinstance(loaded, list) and loaded:
            sites = list(loaded)
            manifest_loaded = True
    except Exception:
        pass

    if not sites and MANIFEST_PATH.exists():
        try:
            raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                sites = raw
                manifest_loaded = True
            elif isinstance(raw, dict) and isinstance(raw.get("sites"), list) and raw["sites"]:
                sites = raw["sites"]
                manifest_loaded = True
        except Exception:
            pass

    fallback = _fallback_case80505_site()
    if not sites:
        sites = [fallback]
    elif not any(str(s.get("site_id")) == fallback["site_id"] for s in sites):
        # Keep case80505_v5 available as a classic reference scene if desired
        sites.append(fallback)

    return sites, manifest_loaded


def find_site(site_id: Optional[str]) -> Dict[str, Any]:
    sites, _ = get_available_sites()
    if site_id:
        for s in sites:
            if str(s.get("site_id")) == str(site_id):
                return s
    return sites[0]


def _sample_dem_height(
    z_grid: np.ndarray,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
    x: float,
    y: float,
) -> float:
    ny, nx = z_grid.shape
    fx = float(np.clip((x - x_min) / max(dx, 1e-6), 0.0, nx - 1.0001))
    fy = float(np.clip((y - y_min) / max(dy, 1e-6), 0.0, ny - 1.0001))
    ix0 = int(math.floor(fx))
    iy0 = int(math.floor(fy))
    ix1 = min(ix0 + 1, nx - 1)
    iy1 = min(iy0 + 1, ny - 1)
    tx = fx - ix0
    ty = fy - iy0
    z00 = float(z_grid[iy0, ix0])
    z10 = float(z_grid[iy0, ix1])
    z01 = float(z_grid[iy1, ix0])
    z11 = float(z_grid[iy1, ix1])
    return (1 - tx) * (1 - ty) * z00 + tx * (1 - ty) * z10 + (1 - tx) * ty * z01 + tx * ty * z11


def build_site_dem_profile(site_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Load real DEM 1D A->B valley profile & compact 2D contour grid for Canvas rendering."""
    scene_dir = Path(str(site_spec.get("scene_dir", "")))
    meta_path = scene_dir / "scene_meta.json"
    zgrid_path = scene_dir / "z_grid.npy"

    if meta_path.exists() and zgrid_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            z_grid = np.load(zgrid_path)
            pad_a = [float(v) for v in meta.get("pad_A", [0.0, 0.0, 120.0])]
            pad_b = [float(v) for v in meta.get("pad_B", [float(site_spec.get("d_m", 250.0)), 0.0, 70.0])]
            x_min = float(meta.get("x_min", -100.0))
            x_max = float(meta.get("x_max", 400.0))
            y_min = float(meta.get("y_min", -180.0))
            y_max = float(meta.get("y_max", 180.0))
            dx = float(meta.get("dx", 5.0))
            dy = float(meta.get("dy", 5.0))

            # Sample 120 points along the A -> B corridor with +/- 40 m margin
            vx = pad_b[0] - pad_a[0]
            vy = pad_b[1] - pad_a[1]
            dist = max(math.hypot(vx, vy), 1.0)
            ux, uy = vx / dist, vy / dist

            s_margin = min(40.0, 0.18 * dist)
            n_prof = 120
            s_vals = np.linspace(-s_margin, dist + s_margin, n_prof)
            z_vals = [
                round(_sample_dem_height(z_grid, x_min, y_min, dx, dy, pad_a[0] + ux * s, pad_a[1] + uy * s), 2)
                for s in s_vals
            ]

            # Compact 44x32 heightmap for top-down mini-map
            ny, nx = z_grid.shape
            iy_idx = np.linspace(0, ny - 1, 32).astype(int)
            ix_idx = np.linspace(0, nx - 1, 44).astype(int)
            grid_small = np.round(z_grid[np.ix_(iy_idx, ix_idx)], 1).tolist()

            return {
                "site_id": str(site_spec.get("site_id", "unknown")),
                "source": "dem_z_grid",
                "d_m": round(dist, 2),
                "dh_m": round(pad_b[2] - pad_a[2], 2),
                "slope_far_deg": float(site_spec.get("slope_far_deg", meta.get("slope_deg_mean", 24.0))),
                "pad_a": [round(v, 2) for v in pad_a],
                "pad_b": [round(v, 2) for v in pad_b],
                "profile_s": [round(float(s), 2) for s in s_vals],
                "profile_z": z_vals,
                "bounds": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
                "z_min": round(float(z_grid.min()), 2),
                "z_max": round(float(z_grid.max()), 2),
                "grid_small": grid_small,
            }
        except Exception:
            pass

    # Synthetic smooth mountain valley profile fallback if z_grid.npy is absent
    d_m = float(site_spec.get("d_m", 255.0))
    dh_m = float(site_spec.get("dh_m", -50.0))
    slope_deg = float(site_spec.get("slope_far_deg", 24.0))
    pa_xy = site_spec.get("pad_a_xy", [0.0, 0.0])
    pb_xy = site_spec.get("pad_b_xy", [d_m, 0.0])
    z_a = 120.0
    z_b = z_a + dh_m
    s_margin = min(40.0, 0.18 * d_m)
    s_vals = np.linspace(-s_margin, d_m + s_margin, 120)
    t_norm = np.clip(s_vals / max(d_m, 1.0), -0.2, 1.2)
    # Realistic concave mountain valley + small ridge bump
    z_vals = (
        z_a
        + dh_m * t_norm
        - 16.0 * np.sin(np.clip(t_norm, 0.0, 1.0) * math.pi)
        + 4.5 * np.sin(t_norm * 3.0 * math.pi)
    )
    x_min = min(pa_xy[0], pb_xy[0]) - 80.0
    x_max = max(pa_xy[0], pb_xy[0]) + 80.0
    y_min = min(pa_xy[1], pb_xy[1]) - 100.0
    y_max = max(pa_xy[1], pb_xy[1]) + 100.0
    xs = np.linspace(x_min, x_max, 44)
    ys = np.linspace(y_min, y_max, 32)
    xx, yy = np.meshgrid(xs, ys)
    tt = np.clip((xx - pa_xy[0]) / max(d_m, 1.0), -0.3, 1.3)
    zz = z_a + dh_m * tt - 14.0 * np.sin(np.clip(tt, 0.0, 1.0) * math.pi) + 0.0012 * (yy ** 2)
    return {
        "site_id": str(site_spec.get("site_id", "unknown")),
        "source": "synthetic_profile",
        "d_m": round(d_m, 2),
        "dh_m": round(dh_m, 2),
        "slope_far_deg": round(slope_deg, 2),
        "pad_a": [round(float(pa_xy[0]), 2), round(float(pa_xy[1]), 2), round(z_a, 2)],
        "pad_b": [round(float(pb_xy[0]), 2), round(float(pb_xy[1]), 2), round(z_b, 2)],
        "profile_s": [round(float(s), 2) for s in s_vals],
        "profile_z": [round(float(z), 2) for z in z_vals],
        "bounds": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
        "z_min": round(float(zz.min()), 2),
        "z_max": round(float(zz.max()), 2),
        "grid_small": np.round(zz, 1).tolist(),
    }


def _env_available() -> bool:
    try:
        from zhushan_env.env_gym import ZhushanSlingEnv  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def _instantiate_policy(policy_id: str) -> Any:
    try:
        from zhushan_env.policy_api import Heuristic90DoDPolicy, V5BaselinePolicy  # type: ignore
        if policy_id == "heuristic_90dod":
            return Heuristic90DoDPolicy()
        return V5BaselinePolicy()
    except Exception:
        return {"policy_id": policy_id}


def _construct_native_env(
    backend: str,
    airframe: str,
    site_spec: Dict[str, Any],
    wind_ms: float,
    gust_amp_ms: float,
    payload_kg: float,
    anti_swing: bool,
) -> Optional[Any]:
    try:
        from zhushan_env.env_gym import ZhushanSlingEnv  # type: ignore
    except Exception:
        return None

    scene_dir = site_spec.get("scene_dir")
    if scene_dir and not Path(str(scene_dir)).exists():
        scene_dir = None
    route_params = {
        "d_m": float(site_spec.get("d_m", 255.0)),
        "dh_m": float(site_spec.get("dh_m", -50.0)),
        "slope_far_deg": float(site_spec.get("slope_far_deg", 24.5)),
        "elev_base_m": float(site_spec.get("elev_base_m", 580.0)),
    }
    kwargs: Dict[str, Any] = {
        "backend": backend,
        "airframe": airframe,
        "scene_dir": scene_dir,
        "scene_id": str(site_spec.get("site_id", "")) or None,
        "site_spec": site_spec,
        "route_params": route_params,
        "wind_ms": float(wind_ms),
        "gust_amp_ms": float(gust_amp_ms),
        "payload_kg": float(payload_kg),
        "anti_swing": bool(anti_swing),
    }
    try:
        sig = inspect.signature(ZhushanSlingEnv.__init__)
        valid = {k: v for k, v in kwargs.items() if k in sig.parameters}
        env = ZhushanSlingEnv(**valid)
    except Exception:
        env = ZhushanSlingEnv(
            backend=backend,
            airframe=airframe,
            scene_dir=site_spec.get("scene_dir"),
            site_spec=site_spec,
            wind_ms=float(wind_ms),
        )
    if hasattr(env, "set_live_params"):
        try:
            env.set_live_params(
                wind_ms=float(wind_ms),
                gust_amp_ms=float(gust_amp_ms),
                payload_kg=float(payload_kg),
                anti_swing=bool(anti_swing),
            )
        except Exception:
            pass
    return env


# ---------------------------------------------------------------------------
# Warning computation & frame normalization
# ---------------------------------------------------------------------------

_PAD_GROUND_PHASES = {
    "ARMING",
    "TAKEOFF_A",
    "DESCEND_HOOK_B",
    "SETTLE_RELEASE_A",
    "LAND_A",
    "SWAP_BATTERY",
    "HOOK_B",
    "UNHOOK_A",
    "CLIMB_A",
}


def _extract_event_warnings(raw_events: Any) -> List[str]:
    out: List[str] = []
    if not isinstance(raw_events, list):
        return out
    for ev in raw_events:
        code = str(ev.get("code") or ev.get("type") or ev.get("event") or "").upper() if isinstance(ev, dict) else str(ev).upper()
        if not code:
            continue
        if "SWING" in code and "SWING_OVER_LIMIT" not in out:
            out.append("SWING_OVER_LIMIT")
        elif ("COLLISION" in code or "CRASH" in code) and "COLLISION" not in out:
            out.append("COLLISION")
        elif "CLEARANCE" in code and "CLEARANCE_WARN" not in out:
            out.append("CLEARANCE_WARN")
        elif ("LOW_SOC" in code or "SOC" in code) and "LOW_SOC" not in out:
            out.append("LOW_SOC")
    return out


def _compute_warnings(
    swing_deg: float,
    clearance_m: float,
    soc_pct: float,
    is_loaded: bool,
    phase: str = "",
    existing: Optional[List[str]] = None,
) -> List[str]:
    warns: List[str] = list(existing) if existing else []
    swing_lim = 26.0 if is_loaded else 36.0
    if swing_deg >= swing_lim and "SWING_OVER_LIMIT" not in warns:
        warns.append("SWING_OVER_LIMIT")
    in_pad_phase = str(phase).upper() in _PAD_GROUND_PHASES
    if not in_pad_phase:
        if clearance_m <= 0.5:
            if "COLLISION" not in warns:
                warns.append("COLLISION")
        elif clearance_m < 6.0:
            if "CLEARANCE_WARN" not in warns:
                warns.append("CLEARANCE_WARN")
    if soc_pct < 15.0 and "LOW_SOC" not in warns:
        warns.append("LOW_SOC")
    return warns


def _interp_profile_z(profile: Dict[str, Any], s_m: float) -> float:
    s_arr = profile.get("profile_s") or [0.0, 250.0]
    z_arr = profile.get("profile_z") or [120.0, 70.0]
    return float(np.interp(s_m, s_arr, z_arr))


def _normalize_frame(
    raw: Dict[str, Any],
    profile: Dict[str, Any],
    params: Dict[str, Any],
    backend: str,
) -> Dict[str, Any]:
    pad_a = profile["pad_a"]
    pad_b = profile["pad_b"]
    uav_pos = [float(v) for v in raw.get("uav_pos", pad_a)]
    is_loaded = bool(raw.get("is_loaded", False))
    swing_deg = float(raw.get("swing_deg", 0.0))

    # Derive sling / hook / bundle positions cleanly if backend omitted them
    sling_len = 12.0
    if raw.get("hook_pos") is not None:
        hook_pos = [float(v) for v in raw["hook_pos"]]
    else:
        rad = math.radians(swing_deg)
        hook_pos = [
            uav_pos[0] - sling_len * math.sin(rad),
            uav_pos[1],
            uav_pos[2] - sling_len * math.cos(rad),
        ]

    if raw.get("bundle_pos") is not None:
        bundle_pos = [float(v) for v in raw["bundle_pos"]]
    else:
        bundle_pos = (
            [hook_pos[0], hook_pos[1], hook_pos[2] - 0.8]
            if is_loaded
            else [pad_b[0], pad_b[1], pad_b[2] + 0.6]
        )

    # Compute along-track s coordinate for 2.5D valley projection
    vx = pad_b[0] - pad_a[0]
    vy = pad_b[1] - pad_a[1]
    dist = max(math.hypot(vx, vy), 1.0)
    ux, uy = vx / dist, vy / dist
    uav_s = (uav_pos[0] - pad_a[0]) * ux + (uav_pos[1] - pad_a[1]) * uy
    hook_s = (hook_pos[0] - pad_a[0]) * ux + (hook_pos[1] - pad_a[1]) * uy
    bundle_s = (bundle_pos[0] - pad_a[0]) * ux + (bundle_pos[1] - pad_a[1]) * uy

    ground_z_uav = _interp_profile_z(profile, uav_s)
    ground_z_low = _interp_profile_z(profile, bundle_s if is_loaded else hook_s)
    lowest_z = bundle_pos[2] if is_loaded else min(hook_pos[2], uav_pos[2])
    default_clearance = max(0.0, lowest_z - ground_z_low)
    clearance_m = float(raw.get("clearance_m", default_clearance))

    soc_pct = float(raw.get("soc_pct", 98.0))
    power_kw = float(raw.get("power_kw", 0.0))
    energy_wh = float(raw.get("energy_wh", 0.0))
    v_cont = float(raw.get("v_cont", 90.0))
    v_swap = float(raw.get("v_swap", 80.0))
    p_cont = float(raw.get("p_cont", 0.5))
    cum_profit = float(raw.get("cum_profit_yuan", 0.0))

    raw_warns = raw.get("warnings")
    existing_warns = [str(w) for w in raw_warns] if isinstance(raw_warns, list) else []
    for ew in _extract_event_warnings(raw.get("events")):
        if ew not in existing_warns:
            existing_warns.append(ew)
    phase_str = str(raw.get("phase", "CRUISE"))
    warnings = _compute_warnings(swing_deg, clearance_m, soc_pct, is_loaded, phase=phase_str, existing=existing_warns)

    return {
        "type": "frame",
        "t_s": round(float(raw.get("t_s", 0.0)), 3),
        "lap": int(raw.get("lap", 1)),
        "phase": str(raw.get("phase", "CRUISE")),
        "uav_pos": [round(v, 3) for v in uav_pos],
        "hook_pos": [round(v, 3) for v in hook_pos],
        "bundle_pos": [round(v, 3) for v in bundle_pos],
        "uav_s": round(float(uav_s), 2),
        "hook_s": round(float(hook_s), 2),
        "bundle_s": round(float(bundle_s), 2),
        "ground_z": round(float(ground_z_uav), 2),
        "is_loaded": is_loaded,
        "swing_deg": round(swing_deg, 2),
        "clearance_m": round(clearance_m, 2),
        "power_kw": round(power_kw, 2),
        "energy_wh": round(energy_wh, 2),
        "soc_pct": round(soc_pct, 2),
        "v_cont": round(v_cont, 2),
        "v_swap": round(v_swap, 2),
        "p_cont": round(p_cont, 4),
        "cum_profit_yuan": round(cum_profit, 2),
        "wind_ms": round(float(raw.get("wind_ms", params["wind_ms"])), 2),
        "gust_amp_ms": round(float(raw.get("gust_amp_ms", params["gust_amp_ms"])), 2),
        "payload_kg": round(float(raw.get("payload_kg", params["payload_kg"])), 1),
        "anti_swing": bool(raw.get("anti_swing", params["anti_swing"])),
        "speed_mult": round(float(params["speed_mult"]), 2),
        "warnings": warnings,
        "backend": backend,
    }


# ---------------------------------------------------------------------------
# Fallback real-time physics simulator (used ONLY when env_gym not yet ready)
# ---------------------------------------------------------------------------

class _AbortEpisode(Exception):
    pass


def _run_fallback_live_episode(
    site_spec: Dict[str, Any],
    profile: Dict[str, Any],
    airframe: str,
    policy_id: str,
    params_getter: Callable[[], Dict[str, Any]],
    frame_cb: Callable[[Dict[str, Any]], None],
    stop_event: threading.Event,
) -> Dict[str, Any]:
    """Physically responsive real-time 2.5D/3D fallback with 12 m pendulum & Rust Bellman curve."""
    af = AIRFRAMES_INFO.get(airframe, AIRFRAMES_INFO["T100S"])
    pad_a = profile["pad_a"]
    pad_b = profile["pad_b"]
    vx = pad_b[0] - pad_a[0]
    vy = pad_b[1] - pad_a[1]
    dist = max(math.hypot(vx, vy), 1.0)
    ux, uy = vx / dist, vy / dist

    # Load bellman reference if available
    soc_grid = np.linspace(0.0, 100.0, 51)
    v1_ref = 72.0 + 0.52 * soc_grid - 0.002 * (100.0 - soc_grid) ** 2
    v0_ref = np.full_like(soc_grid, 88.5)
    p_ref = 1.0 / (1.0 + np.exp(-(soc_grid - 21.0) / 4.0))
    if V5_RESULTS_PATH.exists():
        try:
            v5r = json.loads(V5_RESULTS_PATH.read_text(encoding="utf-8"))
            bd = v5r.get("bellman_demo", {})
            if bd.get("v_cont") and bd.get("v_swap") and bd.get("p_cont"):
                v1_ref = np.asarray(bd["v_cont"], dtype=float)
                v0_ref = np.asarray(bd["v_swap"], dtype=float)
                p_ref = np.asarray(bd["p_cont"], dtype=float)
                soc_grid = np.linspace(0.0, 100.0, len(v1_ref))
        except Exception:
            pass

    dt = 0.25  # 4 Hz sim ticks (paced to 15-20 Hz wall rate by speed_mult)
    sling_len = 12.0
    g_acc = 9.81
    t_s = 0.0
    soc = 98.5
    energy_wh = 0.0
    cum_profit = 0.0
    theta = 0.0  # sling angle in radians
    omega = 0.0  # sling angular velocity
    max_swing_seen = 0.0
    min_clear_seen = 99.0
    completed_laps = 0

    for lap in range(1, 9):
        if stop_event.is_set():
            break

        # Build lap phase segments: (phase_name, duration_s, s0, s1, z_agl0, z_agl1, is_loaded)
        p_now = params_getter()
        v_cr = float(af["v_cruise"])
        t_out = max(14.0, dist / max(v_cr, 4.0))
        t_ret = max(16.0, dist / max(v_cr * 0.85, 3.5))
        phases = [
            ("CLIMB_A", 5.0, 0.0, 0.0, 2.0, 22.0, False),
            ("CRUISE_OUT", t_out, 0.0, dist, 22.0, 24.0, False),
            ("HOOK_B", 6.0, dist, dist, 24.0, 14.0, False),
            ("LIFT_B", 6.0, dist, dist, 14.0, 28.0, True),
            ("RETURN_LOADED", t_ret, dist, 0.0, 28.0, 24.0, True),
            ("UNHOOK_A", 5.0, 0.0, 0.0, 24.0, 14.0, True),
        ]

        lap_energy = 0.0
        for phase_name, dur_s, s0, s1, agl0, agl1, is_loaded in phases:
            n_steps = max(4, int(round(dur_s / dt)))
            for k in range(n_steps):
                if stop_event.is_set():
                    break
                frac = (k + 0.5) / n_steps
                cur_p = params_getter()
                wind_ms = float(cur_p["wind_ms"])
                gust_amp = float(cur_p["gust_amp_ms"])
                payload_kg = float(np.clip(cur_p["payload_kg"], 20.0, af["cap_kg"]))
                anti_swing = bool(cur_p["anti_swing"])

                s_cur = s0 + (s1 - s0) * frac
                agl_cur = agl0 + (agl1 - agl0) * frac
                gz = _interp_profile_z(profile, s_cur)
                uav_z = gz + agl_cur
                # Slight lateral sway from crosswind
                lat_y = 1.6 * math.sin(0.35 * t_s) * (wind_ms / 6.0)
                uav_x = pad_a[0] + ux * s_cur - uy * lat_y
                uav_y = pad_a[1] + uy * s_cur + ux * lat_y

                # Dynamic pendulum equation forced by wind + gust + horizontal accel
                eff_wind = wind_ms + gust_amp * math.sin(1.45 * t_s + 0.7 * math.cos(0.4 * t_s))
                mass_eff = payload_kg if is_loaded else 4.0
                drag_accel = (0.045 if is_loaded else 0.095) * (eff_wind * abs(eff_wind)) / max(mass_eff / 35.0, 0.6)
                accel_lat = 0.0
                if phase_name in ("CRUISE_OUT", "RETURN_LOADED"):
                    if frac < 0.12:
                        accel_lat = 1.8 if s1 > s0 else -1.8
                    elif frac > 0.88:
                        accel_lat = -1.8 if s1 > s0 else 1.8

                damping = 0.92 if anti_swing else 0.14
                alpha_ang = -(g_acc / sling_len) * math.sin(theta) - damping * omega + (drag_accel - 0.35 * accel_lat) / sling_len
                if anti_swing:
                    alpha_ang -= 0.45 * theta
                omega += alpha_ang * dt
                theta = float(np.clip(theta + omega * dt, -math.radians(52.0), math.radians(52.0)))
                swing_deg = abs(math.degrees(theta))

                hook_s = s_cur - sling_len * math.sin(theta)
                hook_x = pad_a[0] + ux * hook_s - uy * lat_y
                hook_y = pad_a[1] + uy * hook_s + ux * lat_y
                hook_z = uav_z - sling_len * math.cos(theta)
                if is_loaded:
                    bundle_pos = [hook_x, hook_y, hook_z - 0.8]
                else:
                    bundle_pos = [pad_b[0], pad_b[1], pad_b[2] + 0.6]

                low_s = hook_s if is_loaded else s_cur
                low_z = (bundle_pos[2] if is_loaded else hook_z)
                clearance_m = max(0.0, low_z - _interp_profile_z(profile, low_s))
                max_swing_seen = max(max_swing_seen, swing_deg)
                min_clear_seen = min(min_clear_seen, clearance_m)

                # Power & SOC draw
                total_mass = float(af["empty_kg"]) + (payload_kg if is_loaded else 0.0)
                base_kw = 10.6 * ((total_mass / 95.0) ** 1.45)
                if phase_name in ("CLIMB_A", "LIFT_B"):
                    base_kw *= 1.18
                power_kw = base_kw * (1.0 + 0.016 * abs(eff_wind))
                d_wh = power_kw * (dt / 3600.0) * 1000.0
                energy_wh += d_wh
                lap_energy += d_wh
                wh_per_pp = (20.4 if soc >= 55.0 else 18.0) * (float(af["nominal_kwh"]) / 2.1525)
                soc = max(0.0, soc - d_wh / wh_per_pp)

                v_cont = float(np.interp(soc, soc_grid, v1_ref))
                v_swap = float(np.interp(soc, soc_grid, v0_ref))
                p_cont = float(np.interp(soc, soc_grid, p_ref))
                if policy_id == "heuristic_90dod":
                    p_cont = 1.0 if soc > 26.0 else 0.0

                t_s += dt
                frame_cb(
                    {
                        "t_s": t_s,
                        "lap": lap,
                        "phase": phase_name,
                        "uav_pos": [uav_x, uav_y, uav_z],
                        "hook_pos": [hook_x, hook_y, hook_z],
                        "bundle_pos": bundle_pos,
                        "is_loaded": is_loaded,
                        "swing_deg": swing_deg,
                        "clearance_m": clearance_m,
                        "power_kw": power_kw,
                        "energy_wh": energy_wh,
                        "soc_pct": soc,
                        "v_cont": v_cont,
                        "v_swap": v_swap,
                        "p_cont": p_cont,
                        "cum_profit_yuan": cum_profit,
                        "wind_ms": wind_ms,
                        "gust_amp_ms": gust_amp,
                        "payload_kg": payload_kg,
                        "anti_swing": anti_swing,
                    }
                )
            if stop_event.is_set():
                break

        if stop_event.is_set():
            break

        completed_laps = lap
        cur_p = params_getter()
        q_lap = float(np.clip(cur_p["payload_kg"], 20.0, af["cap_kg"]))
        cum_profit += 164.48 * (q_lap / 1000.0) - 0.7936 * (lap_energy / 1000.0) - 40.0 * (52.0 / 3600.0)

        # Decide continue vs swap
        if policy_id == "heuristic_90dod":
            should_cont = soc > 25.0
        else:
            p_now_cont = float(np.interp(soc, soc_grid, p_ref))
            should_cont = p_now_cont >= 0.5

        if not should_cont or soc <= 10.0:
            # Emit final SWAP_BATTERY frame
            cum_profit -= 18.66
            frame_cb(
                {
                    "t_s": t_s + 1.0,
                    "lap": lap,
                    "phase": "SWAP_BATTERY",
                    "uav_pos": [pad_a[0], pad_a[1], pad_a[2] + 1.2],
                    "hook_pos": [pad_a[0], pad_a[1], pad_a[2] + 0.4],
                    "bundle_pos": [pad_a[0] + 1.2, pad_a[1], pad_a[2] + 0.5],
                    "is_loaded": False,
                    "swing_deg": 0.0,
                    "clearance_m": 1.2,
                    "power_kw": 0.0,
                    "energy_wh": energy_wh,
                    "soc_pct": soc,
                    "v_cont": float(np.interp(soc, soc_grid, v1_ref)),
                    "v_swap": float(np.interp(soc, soc_grid, v0_ref)),
                    "p_cont": 0.0,
                    "cum_profit_yuan": cum_profit,
                    "wind_ms": cur_p["wind_ms"],
                    "gust_amp_ms": cur_p["gust_amp_ms"],
                    "payload_kg": q_lap,
                    "anti_swing": cur_p["anti_swing"],
                }
            )
            break

    return {
        "success": True,
        "airframe": airframe,
        "site_id": site_spec.get("site_id", "unknown"),
        "n_laps_completed": completed_laps,
        "end_soc_pct": round(soc, 2),
        "total_energy_Wh": round(energy_wh, 2),
        "cum_profit_yuan": round(cum_profit, 2),
        "max_swing_deg": round(max_swing_seen, 2),
        "min_clearance_m": round(min_clear_seen, 2),
        "fallback_engine": True,
    }


# ---------------------------------------------------------------------------
# Per-WebSocket simulation session manager (strict thread cleanup!)
# ---------------------------------------------------------------------------

class SimSession:
    """Manages one background simulation worker thread per WebSocket client."""

    def __init__(self, loop: asyncio.AbstractEventLoop, out_queue: asyncio.Queue):
        self.loop = loop
        self.out_queue = out_queue
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._env: Optional[Any] = None
        self.params: Dict[str, Any] = {
            "wind_ms": 4.0,
            "gust_amp_ms": 1.0,
            "payload_kg": 72.0,
            "anti_swing": True,
            "speed_mult": 4.0,
        }

    def _enqueue(self, payload: Dict[str, Any]) -> None:
        def _put() -> None:
            if self.out_queue.full():
                try:
                    self.out_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self.out_queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(_put)

    def get_params(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.params)

    def update_params(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for key in ("wind_ms", "gust_amp_ms", "payload_kg", "speed_mult"):
                if key in updates and updates[key] is not None:
                    self.params[key] = float(updates[key])
            if "anti_swing" in updates and updates["anti_swing"] is not None:
                self.params["anti_swing"] = bool(updates["anti_swing"])
            self.params["speed_mult"] = float(np.clip(self.params["speed_mult"], 0.25, 30.0))
            snapshot = dict(self.params)
            env_ref = self._env

        if env_ref is not None and hasattr(env_ref, "set_live_params"):
            try:
                env_ref.set_live_params(
                    wind_ms=snapshot["wind_ms"],
                    gust_amp_ms=snapshot["gust_amp_ms"],
                    payload_kg=snapshot["payload_kg"],
                    anti_swing=snapshot["anti_swing"],
                )
            except Exception:
                pass
        return snapshot

    def pause(self) -> None:
        self.pause_event.set()
        self._enqueue({"type": "status", "state": "paused"})

    def resume(self) -> None:
        self.pause_event.clear()
        self._enqueue({"type": "status", "state": "running"})

    def stop(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.5)
        self._worker = None
        with self._lock:
            if self._env is not None and hasattr(self._env, "close"):
                try:
                    self._env.close()
                except Exception:
                    pass
            self._env = None

    def start(self, cfg: Dict[str, Any]) -> None:
        # Cleanly stop any prior simulation thread before starting a new one
        self.stop()

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()

        backend = str(cfg.get("backend", "reduced")).lower()
        if backend not in ("reduced", "mujoco"):
            backend = "reduced"
        airframe = str(cfg.get("airframe", "T100S"))
        if airframe not in AIRFRAMES_INFO:
            airframe = "T100S"
        policy_id = str(cfg.get("policy", "v5_baseline"))
        site_spec = find_site(cfg.get("site_id"))
        profile = build_site_dem_profile(site_spec)

        with self._lock:
            self.params = {
                "wind_ms": float(cfg.get("wind_ms", 4.0)),
                "gust_amp_ms": float(cfg.get("gust_amp_ms", 1.0)),
                "payload_kg": float(cfg.get("payload_kg", AIRFRAMES_INFO[airframe]["default_payload_kg"])),
                "anti_swing": bool(cfg.get("anti_swing", True)),
                "speed_mult": float(np.clip(float(cfg.get("speed_mult", 4.0)), 0.25, 30.0)),
            }
            init_params = dict(self.params)

        stop_ev = self.stop_event
        pause_ev = self.pause_event

        def _worker_main() -> None:
            self._enqueue(
                {
                    "type": "session_meta",
                    "site": site_spec,
                    "profile": profile,
                    "airframe": airframe,
                    "policy": policy_id,
                    "backend": backend,
                    "params": init_params,
                }
            )
            self._enqueue({"type": "status", "state": "running"})

            last_sim_t: Optional[float] = None
            last_wall_t = time.monotonic()
            prev_lap_soc = 99.0
            prev_lap_t = 0.0
            prev_lap_wh = 0.0
            prev_lap_profit = 0.0

            def _emit_paced(raw_f: Dict[str, Any], force_wall_dt: Optional[float] = None) -> None:
                nonlocal last_sim_t, last_wall_t
                while pause_ev.is_set() and not stop_ev.is_set():
                    stop_ev.wait(0.03)
                    last_wall_t = time.monotonic()
                if stop_ev.is_set():
                    raise _AbortEpisode()

                cur_p = self.get_params()
                norm = _normalize_frame(raw_f, profile=profile, params=cur_p, backend=backend)
                sim_t = float(norm["t_s"])
                sim_dt = 0.07 if last_sim_t is None else max(0.02, sim_t - last_sim_t)
                last_sim_t = sim_t

                if force_wall_dt is not None:
                    target_wall_dt = force_wall_dt
                else:
                    target_wall_dt = float(np.clip(sim_dt / max(cur_p["speed_mult"], 0.25), 0.045, 0.16))
                now = time.monotonic()
                sleep_s = target_wall_dt - (now - last_wall_t)
                if sleep_s > 0.002:
                    stop_ev.wait(sleep_s)
                last_wall_t = time.monotonic()
                if stop_ev.is_set():
                    raise _AbortEpisode()
                self._enqueue(norm)

            def _on_frame(raw_frame: Dict[str, Any]) -> None:
                nonlocal prev_lap_soc, prev_lap_t, prev_lap_wh, prev_lap_profit
                if str(raw_frame.get("phase", "")).upper() == "REDUCED_LAP":
                    # Expand reduced lap summary into smooth 24-frame DEM valley flight animation
                    t_end = float(raw_frame.get("t_s", prev_lap_t + 90.0))
                    soc_end = float(raw_frame.get("soc_pct", prev_lap_soc - 15.0))
                    wh_end = float(raw_frame.get("energy_wh", prev_lap_wh + 300.0))
                    prof_end = float(raw_frame.get("cum_profit_yuan", prev_lap_profit))
                    pad_a = profile["pad_a"]
                    pad_b = profile["pad_b"]
                    vx, vy = pad_b[0] - pad_a[0], pad_b[1] - pad_a[1]
                    dist = max(math.hypot(vx, vy), 1.0)
                    ux, uy = vx / dist, vy / dist
                    n_sub = 24
                    for idx in range(1, n_sub + 1):
                        u = idx / n_sub
                        cur_p = self.get_params()
                        w_ms = float(cur_p["wind_ms"])
                        g_ms = float(cur_p["gust_amp_ms"])
                        anti = bool(cur_p["anti_swing"])
                        if u < 0.42:
                            s_cur = dist * (u / 0.42)
                            agl = 22.0
                            is_loaded = False
                            ph = "CRUISE_TO_B"
                        elif u < 0.52:
                            s_cur = dist
                            agl = 15.0
                            is_loaded = True
                            ph = "DESCEND_HOOK_B"
                        elif u < 0.94:
                            s_cur = dist * (1.0 - (u - 0.52) / 0.42)
                            agl = 26.0
                            is_loaded = True
                            ph = "CLIMB_CRUISE_TO_A"
                        else:
                            s_cur = 0.0
                            agl = 14.0
                            is_loaded = False
                            ph = "SETTLE_RELEASE_A"

                        gz = _interp_profile_z(profile, s_cur)
                        uav_z = gz + agl
                        lat = 1.4 * math.sin(u * math.pi * 2.0) * (w_ms / 6.0)
                        uav_x = pad_a[0] + ux * s_cur - uy * lat
                        uav_y = pad_a[1] + uy * s_cur + ux * lat
                        t_now = prev_lap_t + (t_end - prev_lap_t) * u
                        eff_w = w_ms + g_ms * math.sin(1.4 * t_now)
                        sw_scale = 1.0 if anti else 2.25
                        sw_deg = float(np.clip(abs(eff_w) * (1.55 if is_loaded else 1.1) * sw_scale, 0.5, 44.0))
                        rad = math.radians(sw_deg) * (1.0 if math.sin(0.9 * t_now) >= 0 else -1.0)
                        hook_s = s_cur - 12.0 * math.sin(rad)
                        hook_x = pad_a[0] + ux * hook_s - uy * lat
                        hook_y = pad_a[1] + uy * hook_s + ux * lat
                        hook_z = uav_z - 12.0 * math.cos(rad)
                        b_pos = [hook_x, hook_y, hook_z - 0.8] if is_loaded else [pad_b[0], pad_b[1], pad_b[2] + 0.6]
                        sub_frame = dict(raw_frame)
                        sub_frame.update(
                            {
                                "t_s": t_now,
                                "phase": ph,
                                "uav_pos": [uav_x, uav_y, uav_z],
                                "hook_pos": [hook_x, hook_y, hook_z],
                                "bundle_pos": b_pos,
                                "is_loaded": is_loaded,
                                "swing_deg": sw_deg,
                                "clearance_m": max(0.5, (b_pos[2] if is_loaded else hook_z) - _interp_profile_z(profile, hook_s)),
                                "soc_pct": prev_lap_soc + (soc_end - prev_lap_soc) * u,
                                "energy_wh": prev_lap_wh + (wh_end - prev_lap_wh) * u,
                                "cum_profit_yuan": prev_lap_profit if u < 0.95 else prof_end,
                                "wind_ms": w_ms,
                                "gust_amp_ms": g_ms,
                                "payload_kg": cur_p["payload_kg"],
                                "anti_swing": anti,
                            }
                        )
                        wall_dt = float(np.clip(0.24 / max(cur_p["speed_mult"], 0.25), 0.045, 0.14))
                        _emit_paced(sub_frame, force_wall_dt=wall_dt)
                    prev_lap_t = t_end
                    prev_lap_soc = soc_end
                    prev_lap_wh = wh_end
                    prev_lap_profit = prof_end
                else:
                    _emit_paced(raw_frame)

            env = None
            try:
                env = _construct_native_env(
                    backend=backend,
                    airframe=airframe,
                    site_spec=site_spec,
                    wind_ms=init_params["wind_ms"],
                    gust_amp_ms=init_params["gust_amp_ms"],
                    payload_kg=init_params["payload_kg"],
                    anti_swing=init_params["anti_swing"],
                )
                with self._lock:
                    self._env = env

                if env is not None:
                    policy = _instantiate_policy(policy_id)
                    sig = inspect.signature(env.run_episode)
                    run_kwargs: Dict[str, Any] = {}
                    if "frame_cb" in sig.parameters:
                        run_kwargs["frame_cb"] = _on_frame
                    if "stop_event" in sig.parameters:
                        run_kwargs["stop_event"] = stop_ev
                    summary = env.run_episode(policy, **run_kwargs)
                else:
                    summary = _run_fallback_live_episode(
                        site_spec=site_spec,
                        profile=profile,
                        airframe=airframe,
                        policy_id=policy_id,
                        params_getter=self.get_params,
                        frame_cb=_on_frame,
                        stop_event=stop_ev,
                    )

                if not stop_ev.is_set():
                    # Keep JSON payload compact (drop raw telemetry array if huge)
                    clean_summary = {
                        k: v
                        for k, v in (summary or {}).items()
                        if k not in ("telemetry", "frames")
                    }
                    self._enqueue({"type": "episode_end", "summary": clean_summary})
                    self._enqueue({"type": "status", "state": "completed"})
            except _AbortEpisode:
                self._enqueue({"type": "status", "state": "stopped"})
            except Exception as exc:
                self._enqueue({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                self._enqueue({"type": "status", "state": "error"})
            finally:
                with self._lock:
                    if env is not None and hasattr(env, "close"):
                        try:
                            env.close()
                        except Exception:
                            pass
                    if self._env is env:
                        self._env = None

        t = threading.Thread(target=_worker_main, name=f"zhushan-sim-{backend}", daemon=True)
        self._worker = t
        t.start()


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Zhushan UAV Bamboo-Sling Live Flight Monitor", version="1.0.0")


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail=f"UI not found at {STATIC_INDEX_PATH}")
    return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def api_health() -> JSONResponse:
    sites, manifest_loaded = get_available_sites()
    return JSONResponse(
        {
            "ok": True,
            "backends": ["reduced", "mujoco"],
            "env_ready": _env_available(),
            "manifest_loaded": manifest_loaded,
            "n_sites": len(sites),
        }
    )


@app.get("/api/sites")
async def api_sites() -> JSONResponse:
    sites, manifest_loaded = get_available_sites()
    return JSONResponse(
        {
            "manifest_loaded": manifest_loaded,
            "sites": sites,
            "airframes": list(AIRFRAMES_INFO.values()),
            "policies": POLICIES_INFO,
        }
    )


@app.get("/api/site/{site_id}/profile")
async def api_site_profile(site_id: str) -> JSONResponse:
    site = find_site(site_id)
    profile = build_site_dem_profile(site)
    return JSONResponse(profile)


@app.websocket("/ws/sim")
async def ws_sim(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    out_queue: asyncio.Queue = asyncio.Queue(maxsize=64)
    session = SimSession(loop=loop, out_queue=out_queue)

    async def _sender() -> None:
        while True:
            msg = await out_queue.get()
            if msg is None:
                break
            await websocket.send_json(msg)

    sender_task = asyncio.create_task(_sender())
    try:
        await websocket.send_json({"type": "status", "state": "connected"})
        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON command"})
                continue

            cmd = str(msg.get("cmd", "")).lower()
            if cmd == "start":
                session.start(msg)
            elif cmd == "update_params":
                updated = session.update_params(msg)
                await websocket.send_json({"type": "params_ack", "params": updated})
            elif cmd == "pause":
                session.pause()
            elif cmd == "resume":
                session.resume()
            elif cmd == "stop":
                session.stop()
                await websocket.send_json({"type": "status", "state": "stopped"})
            elif cmd == "ping":
                await websocket.send_json({"type": "pong", "ts": time.time()})
            else:
                await websocket.send_json({"type": "error", "message": f"Unknown cmd: {cmd}"})
    except WebSocketDisconnect:
        pass
    finally:
        session.stop()
        await out_queue.put(None)
        try:
            await asyncio.wait_for(sender_task, timeout=1.5)
        except Exception:
            sender_task.cancel()


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Zhushan UAV Live Flight Monitor Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8795, help="Bind port (default: 8795)")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
