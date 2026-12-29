"""
Unified Benchmark Evaluator for Zhushan UAV Bamboo-Sling Platform.

Evaluates any BasePilotPolicy (RL, MPC, heuristic, or structural IRL) alongside
standardized V5BaselinePolicy and Heuristic90DoDPolicy across the 20-site real
Zhushan benchmark (with automatic fallback to case80505_v5 when needed).

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/bamboo_mujoco_sim/.venv/bin/python -m zhushan_env.evaluator \
        --backend reduced --airframe T100S --out-md benchmark_report.md
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

# Enforce single-threaded BLAS/OMP before importing numpy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ZHUSHAN_ENV_DIR = Path(__file__).resolve().parent
SIM_ROOT = ZHUSHAN_ENV_DIR.parent
V5_IRL_DIR = SIM_ROOT / "v5_irl"
MANIFEST_PATH = ZHUSHAN_ENV_DIR / "scenes_20" / "manifest_20sites.json"
FALLBACK_CASE80505_DIR = V5_IRL_DIR / "scenes" / "case80505_v5"
V5_RESULTS_PATH = V5_IRL_DIR / "v5_results.json"

# Default V5 structural economic parameters (from verified v5_results.json)
DEFAULT_ECON = {
    "rev_per_ton": 164.4817,
    "w_time_yuan_hr": 40.0054,
    "c_elec_yuan_kwh": 0.7936,
    "c_bat_yuan": 10.66,
    "c_fuel_yuan": 8.00,
    "c_swap_yuan": 18.66,
    "tau_swap_s": 90.0,
}

DEFAULT_AIRFRAMES = {
    "T100S": {"empty_kg": 54.9, "cap_kg": 93.4, "nominal_kwh": 2.1525, "default_payload_kg": 72.0},
    "T100": {"empty_kg": 64.9, "cap_kg": 83.4, "nominal_kwh": 2.1525, "default_payload_kg": 68.0},
    "T70": {"empty_kg": 48.0, "cap_kg": 65.0, "nominal_kwh": 1.5400, "default_payload_kg": 55.0},
    "Future120": {"empty_kg": 72.0, "cap_kg": 120.0, "nominal_kwh": 2.8000, "default_payload_kg": 105.0},
}


# ---------------------------------------------------------------------------
# Dynamic interface loaders (with graceful fallback when Agent 1/2 are building)
# ---------------------------------------------------------------------------

def _load_policy_classes() -> Tuple[Any, Any, Any, bool]:
    """Import (BasePilotPolicy, V5BaselinePolicy, Heuristic90DoDPolicy, is_native)."""
    try:
        from zhushan_env.policy_api import (  # type: ignore
            BasePilotPolicy,
            Heuristic90DoDPolicy,
            V5BaselinePolicy,
        )
        return BasePilotPolicy, V5BaselinePolicy, Heuristic90DoDPolicy, True
    except Exception:
        pass

    class _FallbackBasePilotPolicy:
        name: str = "FallbackBasePilotPolicy"

        def choose_pad_a(self, site_spec: Dict[str, Any]) -> Any:
            return site_spec.get("pad_a_xy", [0.0, 0.0])

        def decide_lap(self, state: Dict[str, Any]) -> Dict[str, Any]:
            return {"action": "continue", "payload_kg": float(state.get("payload_kg", 72.0))}

        def step_control(self, obs: Any, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
            return np.zeros(4, dtype=np.float32)

    class _FallbackV5BaselinePolicy(_FallbackBasePilotPolicy):
        name: str = "V5BaselinePolicy"

        def __init__(self, soc_stop_pct: float = 21.5):
            self.soc_stop_pct = float(soc_stop_pct)

        def decide_lap(self, state: Dict[str, Any]) -> Dict[str, Any]:
            soc = float(state.get("soc_pct", 98.0))
            p_cont = state.get("p_cont")
            if p_cont is not None:
                action = "continue" if float(p_cont) >= 0.5 else "swap"
            else:
                action = "continue" if soc > self.soc_stop_pct else "swap"
            return {"action": action, "payload_kg": float(state.get("payload_kg", 72.0))}

    class _FallbackHeuristic90DoDPolicy(_FallbackBasePilotPolicy):
        name: str = "Heuristic90DoDPolicy"

        def __init__(self, soc_min_pct: float = 10.0):
            self.soc_min_pct = float(soc_min_pct)

        def decide_lap(self, state: Dict[str, Any]) -> Dict[str, Any]:
            soc = float(state.get("soc_pct", 98.0))
            est_drop = float(state.get("est_lap_soc_drop_pp", 16.0))
            action = "continue" if (soc - est_drop) >= self.soc_min_pct else "swap"
            return {"action": action, "payload_kg": float(state.get("payload_kg", 72.0))}

    return (
        _FallbackBasePilotPolicy,
        _FallbackV5BaselinePolicy,
        _FallbackHeuristic90DoDPolicy,
        False,
    )


def _load_env_class() -> Tuple[Optional[Any], bool]:
    """Import ZhushanSlingEnv if available."""
    try:
        from zhushan_env.env_gym import ZhushanSlingEnv  # type: ignore
        return ZhushanSlingEnv, True
    except Exception:
        return None, False


def _build_case80505_fallback_site() -> Dict[str, Any]:
    """Build a valid site_spec from verified V5 case80505_v5 scene."""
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


def load_benchmark_sites(
    sites: Union[str, int, Sequence[Union[str, Dict[str, Any]]]] = "all",
) -> List[Dict[str, Any]]:
    """Load site specs from site_library / manifest_20sites.json with case80505_v5 fallback."""
    manifest: List[Dict[str, Any]] = []
    try:
        from zhushan_env.site_library import load_site_manifest  # type: ignore
        loaded = load_site_manifest()
        if isinstance(loaded, list) and len(loaded) > 0:
            manifest = list(loaded)
    except Exception:
        pass

    if not manifest and MANIFEST_PATH.exists():
        try:
            raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                manifest = raw
            elif isinstance(raw, dict) and isinstance(raw.get("sites"), list):
                manifest = raw["sites"]
        except Exception:
            manifest = []

    if not manifest:
        manifest = [_build_case80505_fallback_site()]

    if sites == "all" or sites is None:
        return manifest
    if isinstance(sites, int):
        return manifest[: max(1, sites)]
    if isinstance(sites, str):
        if sites.isdigit():
            return manifest[: max(1, int(sites))]
        wanted = [s.strip() for s in sites.split(",") if s.strip()]
        by_id = {str(item.get("site_id")): item for item in manifest}
        selected = [by_id[w] for w in wanted if w in by_id]
        if not selected:
            raise ValueError(f"No matching sites for '{sites}'. Available: {list(by_id.keys())}")
        return selected

    selected_list: List[Dict[str, Any]] = []
    by_id = {str(item.get("site_id")): item for item in manifest}
    for entry in sites:
        if isinstance(entry, dict):
            selected_list.append(entry)
        elif str(entry) in by_id:
            selected_list.append(by_id[str(entry)])
    if not selected_list:
        raise ValueError("Requested sites list resolved to empty set.")
    return selected_list


# ---------------------------------------------------------------------------
# Fallback reduced physics runner (used ONLY if zhushan_env.env_gym not yet built)
# ---------------------------------------------------------------------------

def _load_v5_params() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read-only load of verified V5 structural theta and physics phi."""
    if V5_RESULTS_PATH.exists():
        try:
            res = json.loads(V5_RESULTS_PATH.read_text(encoding="utf-8"))
            return res.get("theta_main", {}), res.get("phi_models", {})
        except Exception:
            pass
    return {}, {}


def _run_fallback_reduced_episode(
    policy: Any,
    site_spec: Dict[str, Any],
    airframe: str = "T100S",
    wind_ms: float = 4.0,
    max_laps: int = 12,
) -> Dict[str, Any]:
    """Lightweight reduced-order fallback using read-only v5_irl physics_layer & rust_irl."""
    if str(V5_IRL_DIR) not in sys.path:
        sys.path.insert(0, str(V5_IRL_DIR))

    theta_main, phi_models = _load_v5_params()
    af_spec = DEFAULT_AIRFRAMES.get(airframe, DEFAULT_AIRFRAMES["T100S"])
    payload_kg = min(
        float(site_spec.get("emp_med_payload_kg", af_spec["default_payload_kg"])),
        float(af_spec["cap_kg"]),
    )
    d_m = float(site_spec.get("d_m", 255.0))
    dh_m = float(site_spec.get("dh_m", -50.0))
    slope_deg = float(site_spec.get("slope_far_deg", 24.5))
    elev_m = float(site_spec.get("elev_base_m", 580.0))

    use_v5_phys = False
    try:
        import physics_layer as pl  # type: ignore
        import rust_irl as rl  # type: ignore

        phi = phi_models.get(airframe)
        if phi is None and "T100S" in phi_models:
            phi = pl.physics_transfer_from_t100s(phi_models["T100S"], airframe)
        if phi is not None:
            use_v5_phys = True
    except Exception:
        pl = None
        rl = None
        phi = None

    soc = 98.0
    total_flight_s = 0.0
    total_energy_wh = 0.0
    cum_profit = 0.0
    total_kg = 0.0
    laps_records: List[Dict[str, Any]] = []
    max_swing_all = 0.0
    min_clear_all = 99.0
    collisions = 0
    low_soc_events = 0

    rev_per_ton = float(theta_main.get("rev_param", DEFAULT_ECON["rev_per_ton"]))
    w_time = float(theta_main.get("w_time", DEFAULT_ECON["w_time_yuan_hr"]))
    c_elec = float(theta_main.get("c_elec", DEFAULT_ECON["c_elec_yuan_kwh"]))
    c_swap = float(theta_main.get("c_swap", DEFAULT_ECON["c_swap_yuan"]))
    tau_swap_s = float(theta_main.get("tau_swap_s", DEFAULT_ECON["tau_swap_s"]))

    # Pre-solve Bellman curve if V5 rust_irl is available
    p_cont_grid = None
    soc_grid = None
    if use_v5_phys and theta_main and rl is not None:
        try:
            tau_arr, e_arr = pl.predict_lap_physics(
                np.array([d_m]),
                np.array([dh_m]),
                np.array([slope_deg]),
                np.array([elev_m]),
                np.array([wind_ms]),
                np.array([payload_kg]),
                phi,
            )
            z_batch = {
                "d_m": np.array([d_m]),
                "dh_m": np.array([dh_m]),
                "slope_far_deg": np.array([slope_deg]),
                "elev_base_m": np.array([elev_m]),
                "wind_ms": np.array([wind_ms]),
                "payload_kg": np.array([payload_kg]),
                "tau_s": tau_arr,
                "e_wh": e_arr,
                "nominal_kwh": np.array([af_spec["nominal_kwh"]]),
            }
            bell = rl.solve_bellman(z_batch, phi, theta_main)
            p_cont_grid = np.asarray(bell["p_continue"][0], dtype=float)
            soc_grid = np.linspace(0.0, 100.0, len(p_cont_grid))
        except Exception:
            p_cont_grid = None

    for lap_idx in range(1, max_laps + 1):
        if use_v5_phys and pl is not None:
            tau_arr, e_arr = pl.predict_lap_physics(
                np.array([d_m]),
                np.array([dh_m]),
                np.array([slope_deg]),
                np.array([elev_m]),
                np.array([wind_ms]),
                np.array([payload_kg]),
                phi,
            )
            tau_s = float(tau_arr[0])
            e_wh = float(e_arr[0])
            dsoc = float(
                pl.soc_drop(
                    np.array([e_wh]),
                    np.array([soc]),
                    nominal_kwh=af_spec["nominal_kwh"],
                )[0]
            )
        else:
            tau_s = 32.0 + 2.0 * d_m / 11.0 + abs(dh_m) / 3.5 + 1.4 * wind_ms
            power_kw = 9.5 + 0.055 * payload_kg + 0.18 * wind_ms
            e_wh = power_kw * (tau_s / 3600.0) * 1000.0
            wh_per_pp = 20.4 if soc >= 55.0 else 18.0
            dsoc = e_wh / (wh_per_pp * (af_spec["nominal_kwh"] / 2.1525))

        # Execute lap
        soc = max(0.0, soc - dsoc)
        total_flight_s += tau_s
        total_energy_wh += e_wh
        total_kg += payload_kg
        lap_rev = rev_per_ton * (payload_kg / 1000.0)
        lap_cost = w_time * (tau_s / 3600.0) + c_elec * (e_wh / 1000.0)
        lap_profit = lap_rev - lap_cost
        cum_profit += lap_profit

        swing_deg = float(np.clip(8.5 + 1.35 * wind_ms + 0.06 * slope_deg + 0.03 * payload_kg, 4.0, 42.0))
        clearance_m = float(np.clip(16.5 - 0.12 * slope_deg - 0.18 * wind_ms, 2.5, 25.0))
        max_swing_all = max(max_swing_all, swing_deg)
        min_clear_all = min(min_clear_all, clearance_m)
        if soc < 10.0:
            low_soc_events += 1

        laps_records.append(
            {
                "lap": lap_idx,
                "lap_time_s": tau_s,
                "lap_energy_wh": e_wh,
                "lap_soc_drop_pp": dsoc,
                "payload_kg": payload_kg,
                "soc_end_pct": soc,
                "lap_profit_yuan": lap_profit,
                "cum_profit_yuan": cum_profit,
                "max_swing_deg": swing_deg,
                "min_clearance_m": clearance_m,
            }
        )

        # Query policy whether to continue or swap
        p_cont_val = None
        if p_cont_grid is not None and soc_grid is not None:
            p_cont_val = float(np.interp(soc, soc_grid, p_cont_grid))

        decision_state = {
            "soc_pct": soc,
            "lap": lap_idx,
            "lap_idx": lap_idx,
            "payload_kg": payload_kg,
            "est_lap_soc_drop_pp": dsoc,
            "p_cont": p_cont_val,
            "site_spec": site_spec,
            "airframe": airframe,
            "wind_ms": wind_ms,
        }
        decision_state.update({
            "max_laps": max_laps,
            "d_m": d_m,
            "dh_m": dh_m,
            "slope_far_deg": slope_deg,
            "elev_base_m": elev_m,
            "cap_kg": af_spec["cap_kg"],
            "nominal_kwh": af_spec["nominal_kwh"],
            "last_lap_stats": laps_records[-1],
        })
        action = "swap_battery"
        if hasattr(policy, "plan_next_lap"):
            dec = policy.plan_next_lap(decision_state)
            if isinstance(dec, dict):
                action = str(dec.get("action", "swap_battery")).lower()
                if dec.get("payload_kg") is not None:
                    payload_kg = float(np.clip(float(dec["payload_kg"]), 20.0, af_spec["cap_kg"]))
            elif isinstance(dec, str):
                action = dec.lower()
        elif hasattr(policy, "decide_lap"):
            dec = policy.decide_lap(decision_state)
            if isinstance(dec, dict):
                action = str(dec.get("action", "swap")).lower()
                if dec.get("payload_kg") is not None:
                    payload_kg = float(np.clip(float(dec["payload_kg"]), 20.0, af_spec["cap_kg"]))
            elif isinstance(dec, str):
                action = dec.lower()
        elif soc > 21.5:
            action = "continue"

        if action != "continue" or soc <= 5.0:
            break

    cycle_time_s = total_flight_s + tau_swap_s
    net_profit = cum_profit - c_swap - w_time * (tau_swap_s / 3600.0)
    total_ton = max(total_kg / 1000.0, 1e-6)
    ton_per_hour = total_ton / max(cycle_time_s / 3600.0, 1e-6)
    total_cost_yuan = (
        c_swap
        + w_time * (cycle_time_s / 3600.0)
        + c_elec * (total_energy_wh / 1000.0)
    )
    yuan_per_ton = total_cost_yuan / total_ton

    return {
        "success": collisions == 0 and low_soc_events == 0,
        "safety_pass": collisions == 0 and low_soc_events == 0 and max_swing_all <= 45.0,
        "failure_reason": "" if (collisions == 0 and low_soc_events == 0) else "LOW_SOC",
        "airframe": airframe,
        "site_id": site_spec.get("site_id", "unknown"),
        "n_laps_completed": len(laps_records),
        "cycle_time_s": cycle_time_s,
        "total_flight_s": total_flight_s,
        "swap_s": tau_swap_s,
        "total_energy_Wh": total_energy_wh,
        "end_soc_pct": soc,
        "total_ton": total_ton,
        "ton_per_hour": ton_per_hour,
        "yuan_per_ton": yuan_per_ton,
        "cum_profit_yuan": net_profit,
        "max_swing_deg": max_swing_all,
        "loaded_max_swing_deg": max_swing_all,
        "min_clearance_m": min_clear_all,
        "collisions": collisions,
        "low_soc_events": low_soc_events,
        "laps": laps_records,
        "fallback_engine": True,
    }


# ---------------------------------------------------------------------------
# Episode execution & result normalization
# ---------------------------------------------------------------------------

def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if str(SIM_ROOT) not in sys.path:
        sys.path.insert(0, str(SIM_ROOT))


def _construct_env(
    env_cls: Any,
    backend: str,
    airframe: str,
    site_spec: Dict[str, Any],
    wind_ms: float,
) -> Any:
    """Instantiate ZhushanSlingEnv with exact route_params, scene_dir, and scene_id."""
    import inspect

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
    }
    sig = inspect.signature(env_cls.__init__)
    valid = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return env_cls(**valid)


def _normalize_episode_result(
    raw: Dict[str, Any],
    site_spec: Dict[str, Any],
    airframe: str,
) -> Dict[str, Any]:
    """Normalize heterogeneous episode dicts from reduced/mujoco backends into standard schema."""
    laps_list = raw.get("laps") if isinstance(raw.get("laps"), list) else []
    n_laps = int(
        raw.get(
            "n_laps_completed",
            raw.get("laps_completed", raw.get("n_laps", len(laps_list))),
        )
    )
    af_spec = DEFAULT_AIRFRAMES.get(airframe, DEFAULT_AIRFRAMES["T100S"])
    default_q = float(site_spec.get("emp_med_payload_kg", af_spec["default_payload_kg"]))

    if raw.get("total_ton") is not None:
        total_ton = float(raw["total_ton"])
    elif raw.get("total_payload_kg") is not None:
        total_ton = float(raw["total_payload_kg"]) / 1000.0
    elif laps_list and any("payload_kg" in lp for lp in laps_list):
        total_ton = sum(float(lp.get("payload_kg", default_q)) for lp in laps_list) / 1000.0
    else:
        total_ton = max(n_laps, 0) * default_q / 1000.0

    swap_s = float(raw.get("swap_s", DEFAULT_ECON["tau_swap_s"]))
    total_flight_s = float(
        raw.get(
            "total_flight_s",
            sum(float(lp.get("lap_time_s", 0.0)) for lp in laps_list) if laps_list else 0.0,
        )
    )
    cycle_time_s = float(raw.get("cycle_time_s", total_flight_s + swap_s))
    if cycle_time_s <= 0.0:
        cycle_time_s = max(total_flight_s + swap_s, 1.0)

    total_energy_wh = float(
        raw.get(
            "total_energy_Wh",
            raw.get(
                "total_energy_wh",
                sum(float(lp.get("lap_energy_wh", 0.0)) for lp in laps_list) if laps_list else 0.0,
            ),
        )
    )

    ton_per_hour = raw.get("ton_per_hour")
    if ton_per_hour is None:
        ton_per_hour = total_ton / max(cycle_time_s / 3600.0, 1e-6)
    ton_per_hour = float(ton_per_hour)

    c_swap = float(raw.get("c_swap_yuan", DEFAULT_ECON["c_swap_yuan"]))
    w_time = DEFAULT_ECON["w_time_yuan_hr"]
    c_elec = DEFAULT_ECON["c_elec_yuan_kwh"]
    rev_per_ton = DEFAULT_ECON["rev_per_ton"]

    if raw.get("cum_profit_yuan") is not None:
        cum_profit_yuan = float(raw["cum_profit_yuan"])
    elif raw.get("net_profit_yuan") is not None:
        cum_profit_yuan = float(raw["net_profit_yuan"])
    else:
        cum_profit_yuan = (
            rev_per_ton * total_ton
            - c_swap
            - w_time * (cycle_time_s / 3600.0)
            - c_elec * (total_energy_wh / 1000.0)
        )

    if raw.get("yuan_per_ton") is not None:
        yuan_per_ton = float(raw["yuan_per_ton"])
    elif raw.get("cost_yuan_per_ton") is not None:
        yuan_per_ton = float(raw["cost_yuan_per_ton"])
    elif raw.get("c_uav_yuan_t") is not None:
        yuan_per_ton = float(raw["c_uav_yuan_t"])
    else:
        total_cost = (
            c_swap
            + w_time * (cycle_time_s / 3600.0)
            + c_elec * (total_energy_wh / 1000.0)
        )
        yuan_per_ton = total_cost / max(total_ton, 1e-4) if total_ton > 0 else float("nan")

    end_soc_pct = float(
        raw.get(
            "end_soc_pct",
            laps_list[-1].get("soc_end_pct", 20.0) if laps_list else 20.0,
        )
    )
    max_swing_deg = float(
        raw.get(
            "loaded_max_swing_deg",
            raw.get("max_swing_deg", 0.0),
        )
    )
    min_clearance_m = float(raw.get("min_clearance_m", 10.0))
    failure_reason = str(raw.get("failure_reason", "") or "")
    fail_lower = failure_reason.lower()

    raw_events = raw.get("events") if isinstance(raw.get("events"), list) else []
    ev_codes = []
    for ev in raw_events:
        if isinstance(ev, dict):
            ev_codes.append(str(ev.get("code") or ev.get("type") or ev.get("event") or ev).upper())
        else:
            ev_codes.append(str(ev).upper())

    if raw.get("collisions") is not None:
        collisions = int(raw["collisions"])
    elif raw.get("n_collisions") is not None:
        collisions = int(raw["n_collisions"])
    else:
        ev_col = sum(1 for c in ev_codes if "COLLISION" in c or "CRASH" in c)
        collisions = ev_col or int(
            bool(raw.get("collision", False))
            or ("collision" in fail_lower)
            or ("crash" in fail_lower)
            or (min_clearance_m <= 0.1)
        )

    if raw.get("low_soc_events") is not None:
        low_soc_events = int(raw["low_soc_events"])
    elif raw.get("n_low_soc") is not None:
        low_soc_events = int(raw["n_low_soc"])
    else:
        ev_low = sum(1 for c in ev_codes if "LOW_SOC" in c or "BATTERY_DEPLETED" in c)
        low_soc_events = ev_low or int(
            (end_soc_pct < 10.0)
            or ("low_soc" in fail_lower)
            or ("battery" in fail_lower and "empty" in fail_lower)
        )

    if raw.get("safety_passed") is not None:
        safety_pass = bool(raw["safety_passed"])
    elif raw.get("safety_pass") is not None:
        safety_pass = bool(raw["safety_pass"])
    else:
        safety_pass = (
            bool(raw.get("success", True))
            and collisions == 0
            and low_soc_events == 0
            and max_swing_deg <= 45.0
        )

    emp_laps = float(site_spec.get("emp_mean_laps", float("nan")))
    laps_diff = (n_laps - emp_laps) if not math.isnan(emp_laps) else float("nan")

    return {
        "site_id": str(site_spec.get("site_id", raw.get("site_id", "unknown"))),
        "d_m": float(site_spec.get("d_m", 0.0)),
        "dh_m": float(site_spec.get("dh_m", 0.0)),
        "slope_far_deg": float(site_spec.get("slope_far_deg", 0.0)),
        "slope_bin": str(site_spec.get("slope_bin", "")),
        "emp_mean_laps": emp_laps,
        "emp_n_sorties": int(site_spec.get("emp_n_sorties", 0)),
        "sim_laps": n_laps,
        "laps_diff_vs_emp": laps_diff,
        "end_soc_pct": end_soc_pct,
        "total_ton": total_ton,
        "cycle_time_s": cycle_time_s,
        "ton_per_hour": ton_per_hour,
        "yuan_per_ton": yuan_per_ton,
        "cum_profit_yuan": cum_profit_yuan,
        "max_swing_deg": max_swing_deg,
        "min_clearance_m": min_clearance_m,
        "collisions": collisions,
        "low_soc_events": low_soc_events,
        "safety_pass": safety_pass,
        "failure_reason": failure_reason,
    }


def _eval_single_site_task(args: Tuple[Any, Dict[str, Any], str, str, float]) -> Dict[str, Any]:
    """Top-level picklable worker function for ProcessPoolExecutor."""
    policy_or_tag, site_spec, airframe, backend, wind_ms = args
    _worker_init()

    # Resolve built-in policy tags inside worker to guarantee picklability
    if isinstance(policy_or_tag, str):
        _, v5_cls, h90_cls, _ = _load_policy_classes()
        if policy_or_tag == "__v5_baseline__":
            policy = v5_cls()
        elif policy_or_tag == "__heuristic_90dod__":
            policy = h90_cls()
        else:
            raise ValueError(f"Unknown built-in policy tag: {policy_or_tag}")
    else:
        policy = policy_or_tag

    env_cls, has_native_env = _load_env_class()
    if has_native_env and env_cls is not None:
        env = _construct_env(env_cls, backend=backend, airframe=airframe, site_spec=site_spec, wind_ms=wind_ms)
        try:
            raw = env.run_episode(policy)
        finally:
            if hasattr(env, "close"):
                try:
                    env.close()
                except Exception:
                    pass
    else:
        raw = _run_fallback_reduced_episode(
            policy=policy,
            site_spec=site_spec,
            airframe=airframe,
            wind_ms=wind_ms,
        )

    return _normalize_episode_result(raw, site_spec=site_spec, airframe=airframe)


def _aggregate_policy_results(
    policy_name: str,
    per_site: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate standardized leaderboard metrics across all evaluated sites."""
    n = len(per_site)
    if n == 0:
        return {"policy_name": policy_name, "n_sites": 0, "per_site": []}

    def _arr(key: str) -> np.ndarray:
        vals = [float(r[key]) for r in per_site if r.get(key) is not None and not math.isnan(float(r[key]))]
        return np.asarray(vals, dtype=float)

    safety_pass_rate = 100.0 * sum(1 for r in per_site if r["safety_pass"]) / n
    total_collisions = int(sum(int(r["collisions"]) for r in per_site))
    total_low_soc = int(sum(int(r["low_soc_events"]) for r in per_site))

    tph = _arr("ton_per_hour")
    ypt = _arr("yuan_per_ton")
    prof = _arr("cum_profit_yuan")
    laps = _arr("sim_laps")
    emp_laps = _arr("emp_mean_laps")
    laps_diff = _arr("laps_diff_vs_emp")
    end_soc = _arr("end_soc_pct")
    swing = _arr("max_swing_deg")
    clear = _arr("min_clearance_m")

    return {
        "policy_name": policy_name,
        "n_sites": n,
        "safety_pass_rate_pct": round(float(safety_pass_rate), 2),
        "total_collisions": total_collisions,
        "total_low_soc_events": total_low_soc,
        "mean_ton_per_hour": round(float(np.mean(tph)) if len(tph) else 0.0, 4),
        "mean_yuan_per_ton": round(float(np.mean(ypt)) if len(ypt) else 0.0, 2),
        "mean_cum_profit_yuan": round(float(np.mean(prof)) if len(prof) else 0.0, 2),
        "mean_laps": round(float(np.mean(laps)) if len(laps) else 0.0, 3),
        "mean_emp_laps": round(float(np.mean(emp_laps)) if len(emp_laps) else float("nan"), 3),
        "laps_mae_vs_emp": round(float(np.mean(np.abs(laps_diff))) if len(laps_diff) else float("nan"), 3),
        "laps_bias_vs_emp": round(float(np.mean(laps_diff)) if len(laps_diff) else float("nan"), 3),
        "mean_end_soc_pct": round(float(np.mean(end_soc)) if len(end_soc) else 0.0, 2),
        "max_swing_deg_p95": round(float(np.percentile(swing, 95)) if len(swing) else 0.0, 2),
        "min_clearance_m_p05": round(float(np.percentile(clear, 5)) if len(clear) else 0.0, 2),
        "per_site": per_site,
    }


def _can_pickle(obj: Any) -> bool:
    try:
        pickle.dumps(obj)
        return True
    except Exception:
        return False


def _run_policy_across_sites(
    policy_or_tag: Any,
    site_list: List[Dict[str, Any]],
    airframe: str,
    backend: str,
    wind_ms: float,
    n_workers: int,
) -> List[Dict[str, Any]]:
    tasks = [(policy_or_tag, site, airframe, backend, wind_ms) for site in site_list]
    if n_workers <= 1 or len(tasks) <= 1 or not _can_pickle(policy_or_tag):
        return [_eval_single_site_task(t) for t in tasks]

    results_by_idx: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=min(int(n_workers), len(tasks)),
        initializer=_worker_init,
    ) as pool:
        future_map = {pool.submit(_eval_single_site_task, t): idx for idx, t in enumerate(tasks)}
        for fut in as_completed(future_map):
            idx = future_map[fut]
            results_by_idx[idx] = fut.result()
    return [results_by_idx[i] for i in range(len(tasks))]


# ---------------------------------------------------------------------------
# Public API: evaluate_policy + Markdown formatter
# ---------------------------------------------------------------------------

def format_markdown_report(report: Dict[str, Any]) -> str:
    """Render standardized leaderboard and per-site empirical comparison as crisp Markdown."""
    meta = report.get("meta", {})
    policies = report.get("policies", [])

    lines: List[str] = []
    lines.append("# Zhushan UAV Bamboo-Sling Standardized Benchmark Report")
    lines.append("")
    lines.append(
        f"- **Airframe**: `{meta.get('airframe')}` | "
        f"**Backend**: `{meta.get('backend')}` | "
        f"**Sites**: `{meta.get('n_sites')}` | "
        f"**Wind**: `{meta.get('wind_ms')} m/s` | "
        f"**Elapsed**: `{meta.get('elapsed_s', 0.0):.2f} s` | "
        f"**Engine**: `{meta.get('engine_mode', 'native')}`"
    )
    lines.append("")
    lines.append("## 1. Policy Leaderboard")
    lines.append("")
    lines.append(
        "| Policy | Safety Pass % | Collisions | Low-SOC | Ton/hr | Yuan/ton | Cum Profit (¥) | "
        "Mean Laps | Emp Laps | Laps MAE | End SOC % | Swing P95 (°) | Clear P05 (m) |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for p in policies:
        emp_str = f"{p['mean_emp_laps']:.2f}" if not math.isnan(p.get("mean_emp_laps", float("nan"))) else "-"
        mae_str = f"{p['laps_mae_vs_emp']:.2f}" if not math.isnan(p.get("laps_mae_vs_emp", float("nan"))) else "-"
        lines.append(
            f"| **{p['policy_name']}** | {p['safety_pass_rate_pct']:.1f}% | "
            f"{p['total_collisions']} | {p['total_low_soc_events']} | "
            f"{p['mean_ton_per_hour']:.3f} | {p['mean_yuan_per_ton']:.2f} | "
            f"{p['mean_cum_profit_yuan']:.2f} | {p['mean_laps']:.2f} | "
            f"{emp_str} | {mae_str} | {p['mean_end_soc_pct']:.1f}% | "
            f"{p['max_swing_deg_p95']:.1f} | {p['min_clearance_m_p05']:.2f} |"
        )

    if policies:
        primary = policies[0]
        lines.append("")
        lines.append(f"## 2. Per-Site Empirical Comparison (`{primary['policy_name']}` vs Real Pilot `emp_mean_laps`)")
        lines.append("")
        lines.append(
            "| Site ID | Dist (m) | dH (m) | Slope (°) | Emp Laps | Sim Laps | Δ Laps | "
            "End SOC % | Ton/hr | Yuan/t | Profit (¥) | Swing (°) | Clear (m) | Safety |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
        )
        for r in primary.get("per_site", []):
            emp_v = r.get("emp_mean_laps", float("nan"))
            diff_v = r.get("laps_diff_vs_emp", float("nan"))
            emp_s = f"{emp_v:.2f}" if not math.isnan(emp_v) else "-"
            diff_s = f"{diff_v:+.2f}" if not math.isnan(diff_v) else "-"
            pass_s = "PASS" if r.get("safety_pass") else f"FAIL({r.get('failure_reason') or 'SAFETY'})"
            lines.append(
                f"| `{r['site_id']}` | {r['d_m']:.1f} | {r['dh_m']:.1f} | {r['slope_far_deg']:.1f} | "
                f"{emp_s} | {r['sim_laps']} | {diff_s} | {r['end_soc_pct']:.1f}% | "
                f"{r['ton_per_hour']:.3f} | {r['yuan_per_ton']:.2f} | {r['cum_profit_yuan']:.2f} | "
                f"{r['max_swing_deg']:.1f} | {r['min_clearance_m']:.2f} | {pass_s} |"
            )

    lines.append("")
    return "\n".join(lines)


def evaluate_policy(
    policy: Any,
    policy_name: str = "CustomPolicy",
    airframe: str = "T100S",
    backend: str = "reduced",
    sites: Union[str, int, Sequence[Union[str, Dict[str, Any]]]] = "all",
    wind_ms: float = 4.0,
    n_workers: int = 4,
    include_baselines: bool = True,
    out_json: Optional[Union[str, Path]] = None,
    out_md: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a policy (and optional V5/90DoD baselines) across Zhushan benchmark sites.

    Returns a structured dict containing `meta`, `leaderboard`, `policies`, and `markdown`.
    """
    t0 = time.perf_counter()
    site_list = load_benchmark_sites(sites)
    _, v5_cls, h90_cls, has_native_policy = _load_policy_classes()
    _, has_native_env = _load_env_class()

    eval_queue: List[Tuple[str, Any]] = []
    if policy is not None:
        eval_queue.append((policy_name, policy))

    existing_names = {name for name, _ in eval_queue}
    if include_baselines:
        if "V5BaselinePolicy" not in existing_names:
            eval_queue.append(("V5BaselinePolicy", "__v5_baseline__"))
        if "Heuristic90DoDPolicy" not in existing_names:
            eval_queue.append(("Heuristic90DoDPolicy", "__heuristic_90dod__"))

    policy_reports: List[Dict[str, Any]] = []
    for pname, pol_obj in eval_queue:
        per_site = _run_policy_across_sites(
            policy_or_tag=pol_obj,
            site_list=site_list,
            airframe=airframe,
            backend=backend,
            wind_ms=float(wind_ms),
            n_workers=int(n_workers),
        )
        policy_reports.append(_aggregate_policy_results(pname, per_site))

    elapsed_s = time.perf_counter() - t0
    leaderboard = [
        {k: v for k, v in p.items() if k != "per_site"}
        for p in policy_reports
    ]
    report: Dict[str, Any] = {
        "meta": {
            "airframe": airframe,
            "backend": backend,
            "wind_ms": float(wind_ms),
            "n_sites": len(site_list),
            "site_ids": [str(s.get("site_id")) for s in site_list],
            "n_workers": int(n_workers),
            "elapsed_s": round(elapsed_s, 3),
            "engine_mode": "native" if (has_native_env and has_native_policy) else "fallback_v5",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "leaderboard": leaderboard,
        "policies": policy_reports,
    }
    md_text = format_markdown_report(report)
    report["markdown"] = md_text

    if out_json is not None:
        p_json = Path(out_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        payload_json = {k: v for k, v in report.items() if k != "markdown"}
        p_json.write_text(
            json.dumps(payload_json, ensure_ascii=False, indent=2, allow_nan=True),
            encoding="utf-8",
        )

    if out_md is not None:
        p_md = Path(out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(md_text, encoding="utf-8")

    return report


def _resolve_cli_policy(spec: str) -> Tuple[Any, str]:
    """Resolve CLI --policy string: 'v5_baseline', 'heuristic_90dod', or 'pkg.mod:ClassName'."""
    key = spec.strip().lower()
    if key in ("v5", "v5_baseline", "v5baselinepolicy"):
        return "__v5_baseline__", "V5BaselinePolicy"
    if key in ("90dod", "heuristic_90dod", "heuristic90dodpolicy"):
        return "__heuristic_90dod__", "Heuristic90DoDPolicy"
    if ":" in spec:
        mod_name, cls_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        inst = cls()
        return inst, getattr(inst, "name", cls_name)
    raise ValueError(
        f"Unsupported --policy '{spec}'. Use 'v5_baseline', 'heuristic_90dod', or 'module.path:ClassName'."
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zhushan UAV Bamboo-Sling Standardized 20-Site Benchmark Evaluator"
    )
    parser.add_argument(
        "--policy",
        default="v5_baseline",
        help="Primary policy: 'v5_baseline', 'heuristic_90dod', or 'module:ClassName'",
    )
    parser.add_argument("--policy-name", default=None, help="Display name for primary policy")
    parser.add_argument(
        "--airframe",
        default="T100S",
        choices=["T100S", "T100", "T70", "Future120"],
        help="Target airframe",
    )
    parser.add_argument(
        "--backend",
        default="reduced",
        choices=["reduced", "mujoco"],
        help="Physics backend",
    )
    parser.add_argument(
        "--sites",
        default="all",
        help="'all', integer count (e.g. '5'), or comma-separated site_ids",
    )
    parser.add_argument("--wind-ms", type=float, default=4.0, help="Steady ambient wind speed (m/s)")
    parser.add_argument("--n-workers", type=int, default=4, help="ProcessPoolExecutor workers")
    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="Disable automatic V5BaselinePolicy & Heuristic90DoDPolicy comparison rows",
    )
    parser.add_argument("--out-json", default=None, help="Path to write JSON benchmark report")
    parser.add_argument("--out-md", default=None, help="Path to write Markdown benchmark report")

    args = parser.parse_args(argv)
    pol_obj, default_name = _resolve_cli_policy(args.policy)
    pname = args.policy_name or default_name

    report = evaluate_policy(
        policy=pol_obj,
        policy_name=pname,
        airframe=args.airframe,
        backend=args.backend,
        sites=args.sites,
        wind_ms=args.wind_ms,
        n_workers=args.n_workers,
        include_baselines=not args.no_baselines,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(report["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
