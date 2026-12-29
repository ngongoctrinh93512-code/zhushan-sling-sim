"""Multiprocessing batch simulation orchestrator for Zhushan Dataset v2.1.

Supports any callable `sim_fn(route_dict, sim_config_dict) -> dict` (mock proxy
in unit tests or the real MuJoCo simulator in Phase 2) and runs:
  - Exp 1: Empirical validation on 100 real Zhushan v2.1 KML tracks (Gates 1-4)
  - Exp 2: Slope x wind x payload x control_mode operational envelope (Gate 5)
  - Exp 3: Physics-adjusted economic threshold V* using table4_eng_params.csv (0.199 CRF+maint)
"""

from __future__ import annotations

import math
import multiprocessing as mp
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from contracts.schema import CONSTANTS, SimConfig
from src.data_eval.acceptance_gate import compute_controlled_slope_direction_stats
from src.data_eval.kml_track_utils import compute_cte_metrics, project_kml_to_enu

ZHUSHAN_100_PARQUET = "/data/bamboo_mujoco_sim/inputs/zhushan_v2/zhushan_v2_100_real_tracks.parquet"
ZHUSHAN_FULL_PARQUET = "/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet"
TABLE4_PARAMS_CSV = "/data/bamboo_mujoco_sim/inputs/zhushan_v2/table4_eng_params.csv"

WB_INTERCEPT_S = float(CONSTANTS["cycle_intercept_s"])     # 74.6 s
WB_CRUISE_MS = float(CONSTANTS["cruise_speed_ms"])         # 11.98 m/s
BATTERY_NOMINAL_WH = float(CONSTANTS["battery_kwh"]) * 1000.0  # 2132.0 Wh
BATTERY_USABLE_KWH = float(CONSTANTS["battery_usable_kwh"])    # 1.9188 kWh
EMPIRICAL_P_EFF_KW = float(CONSTANTS["p_eff_kw_median"])       # 11.0 kW
DEFAULT_PAYLOAD_KG = float(CONSTANTS["m_payload_kg"])          # 70.4 kg

DEFAULT_SLOPES = (5.0, 15.0, 25.0, 35.0)
DEFAULT_WINDS_MS = (0.0, 5.0, 9.0, 12.0)
DEFAULT_PAYLOADS_KG = (50.0, 70.4, 85.0)
DEFAULT_CONTROL_MODES = ("baseline", "anti_swing")
DEFAULT_TABLE4_KAPPAS = (44200.0, 100000.0, 200000.0, 350000.0)
DEFAULT_FEES = (0.0, 5000.0, 20000.0)

CRF_PLUS_M_V2 = 0.199  # table4_eng_params.csv B3-17 (8% 10y CRF=0.149 + 5% maint)
G_MAX_ROAD = 0.10      # Maximum longitudinal forest road grade

_GLOBAL_SIM_FN: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Any]] = None


def load_table4_econ_params(table4_csv: str = TABLE4_PARAMS_CSV) -> Dict[str, float]:
    """Load key engineering and economic parameters from table4_eng_params.csv."""
    defaults = {
        "crf_plus_m": CRF_PLUS_M_V2,
        "kappa_base_yuan_km": 44200.0,
        "uav_250m_yuan_t": 76.2,
        "payload_kg": DEFAULT_PAYLOAD_KG,
        "p_eff_kw": EMPIRICAL_P_EFF_KW,
        "battery_usable_kwh": BATTERY_USABLE_KWH,
    }
    p = Path(table4_csv)
    if not p.exists():
        return defaults
    t4 = pd.read_csv(p)
    by_id = t4.set_index("param_id")["point_val_num"].to_dict()
    return {
        "crf_plus_m": float(by_id.get("B3-17", defaults["crf_plus_m"])),
        "kappa_base_yuan_km": float(by_id.get("B3-18", defaults["kappa_base_yuan_km"])) * 10000.0,
        "uav_250m_yuan_t": float(by_id.get("B3-08", defaults["uav_250m_yuan_t"])),
        "payload_kg": float(by_id.get("B3-03", defaults["payload_kg"])),
        "p_eff_kw": float(by_id.get("B3-04", defaults["p_eff_kw"])),
        "battery_usable_kwh": float(by_id.get("B3-05", defaults["battery_usable_kwh"])),
    }


def load_zhushan_v2_tracks(
    parquet_path: str = ZHUSHAN_100_PARQUET,
    project_kml: bool = True,
    rdp_tol_m: float = 3.0,
) -> pd.DataFrame:
    """Load the 100 authoritative Zhushan v2.1 KML tracks and project into local AEQD ENU."""
    df = pd.read_parquet(parquet_path).copy()
    df["scene_id"] = df["record_id"].astype(str)
    df["lonA"] = df["base_lon"].astype(np.float64)
    df["latA"] = df["base_lat"].astype(np.float64)
    df["lonB"] = df["far_lon"].astype(np.float64)
    df["latB"] = df["far_lat"].astype(np.float64)
    df["zA"] = df["elev_base"].astype(np.float64)
    df["zB"] = df["elev_far"].astype(np.float64)
    # spec.yaml convention: dz_m = zA - zB = -dh_m (dh_m = elev_far - elev_base)
    df["dz_m"] = (df["elev_base"] - df["elev_far"]).astype(np.float64)
    df["slope_deg_mean"] = df["slope_eff"].astype(np.float64)
    df["slope_deg_max"] = np.maximum.reduce(
        [
            df["slope_base"].astype(np.float64),
            df["slope_far"].astype(np.float64),
            df["line_slope_deg"].astype(np.float64),
        ]
    )
    df["t_obs_lap_s"] = (df["flight_s"] / df["platform_laps"]).astype(np.float64)
    df["t_obs_s"] = df["t_obs_lap_s"]
    df["dq_obs_lap_pp"] = (df["battery_used_pct"] / df["platform_laps"]).astype(np.float64)
    df["obs_lap_dist_m"] = (df["trajectory_length_m"] / df["platform_laps"]).astype(np.float64)
    df["kg_obs"] = df["payload_per_lap_kg"].astype(np.float64)
    df["t_whitebox_v2_s"] = WB_INTERCEPT_S + 2.0 * df["range_m"] / WB_CRUISE_MS

    if project_kml:
        d_m_list: List[float] = []
        diff_list: List[float] = []
        wp_b_list: List[np.ndarray] = []
        wp_a_list: List[np.ndarray] = []
        segs_xy_list: List[List[np.ndarray]] = []
        pts_xy_list: List[np.ndarray] = []
        kml_lap_len_list: List[float] = []
        kml_rt_len_list: List[float] = []

        for r in df.itertuples(index=False):
            proj = project_kml_to_enu(
                r.kml_segments_lonlat,
                r.base_lon,
                r.base_lat,
                r.far_lon,
                r.far_lat,
                rdp_tol_m=rdp_tol_m,
                range_m=r.range_m,
            )
            d_m_list.append(proj["d_m"])
            diff_list.append(proj["enu_range_diff_m"])
            wp_b_list.append(proj["waypoints_to_B"])
            wp_a_list.append(proj["waypoints_to_A"])
            segs_xy_list.append(proj["kml_segments_xy"])
            pts_xy_list.append(proj["kml_points_xy"])
            kml_lap_len_list.append(proj["kml_single_lap_len_m"])
            kml_rt_len_list.append(proj["kml_roundtrip_len_m"])

        df["d_m"] = np.asarray(d_m_list, dtype=np.float64)
        df["enu_range_diff_m"] = np.asarray(diff_list, dtype=np.float64)
        df["waypoints_to_B"] = wp_b_list
        df["waypoints_to_A"] = wp_a_list
        df["kml_segments_xy"] = segs_xy_list
        df["kml_points_xy"] = pts_xy_list
        df["kml_single_lap_len_m"] = np.asarray(kml_lap_len_list, dtype=np.float64)
        df["kml_roundtrip_len_m"] = np.asarray(kml_rt_len_list, dtype=np.float64)
    else:
        df["d_m"] = df["range_m"].astype(np.float64)
        df["enu_range_diff_m"] = 0.0

    return df.reset_index(drop=True)


def compute_full_v2_gate4_stats(
    full_parquet_path: str = ZHUSHAN_FULL_PARQUET,
) -> Dict[str, Any]:
    """Compute range- and |dh|-controlled Gate 4 directional stats on 02_竹山架次.parquet."""
    p = Path(full_parquet_path)
    if not p.exists():
        return {"upslope_gt_downslope": False, "error": f"missing {full_parquet_path}"}

    cols = ["dh_m", "dh_dir", "battery_used_pct", "platform_laps", "flight_s", "range_m", "payload_per_lap_kg"]
    df = pd.read_parquet(p, columns=cols)
    df = df[
        (df["battery_used_pct"] > 0)
        & (df["platform_laps"] > 0)
        & (df["flight_s"] > 0)
        & (df["range_m"].between(30.0, 1500.0))
    ].copy()
    df["dq_lap"] = df["battery_used_pct"] / df["platform_laps"]
    df = df[df["dq_lap"].between(1.0, 60.0)].copy()

    stats = compute_controlled_slope_direction_stats(
        df,
        energy_col="dq_lap",
        range_col="range_m",
        dh_col="dh_m",
        range_window=(200.0, 300.0),
        abs_dh_window=(30.0, 80.0),
    )
    stats["source_parquet"] = str(p)
    stats["n_valid_records"] = int(len(df))
    return stats


def _extract_sim_xy(res: Dict[str, Any]) -> Optional[np.ndarray]:
    """Extract simulated (N, 2) XY trajectory from sim_xy or telemetry."""
    if "sim_xy" in res and res["sim_xy"] is not None:
        arr = np.asarray(res["sim_xy"], dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
            return arr[:, :2]

    telem = res.get("telemetry")
    if not telem:
        return None
    pts: List[List[float]] = []
    for item in telem:
        d = asdict(item) if is_dataclass(item) else item
        if "uav_pos" in d and d["uav_pos"] is not None:
            pos = d["uav_pos"]
            pts.append([float(pos[0]), float(pos[1])])
        elif "x" in d and "y" in d:
            pts.append([float(d["x"]), float(d["y"])])
    if len(pts) < 2:
        return None
    return np.asarray(pts, dtype=np.float64)


def _normalize_sim_output(raw: Any, route: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize SimResult dataclass or dict and compute CTE + battery pp if needed."""
    if is_dataclass(raw):
        res = asdict(raw)
    elif isinstance(raw, dict):
        res = dict(raw)
    else:
        raise TypeError(f"sim_fn must return dict or dataclass, got {type(raw)}")

    res.setdefault("scene_id", str(route.get("scene_id", route.get("record_id", "unknown"))))
    res.setdefault("control_mode", str(cfg.get("control_mode", "anti_swing")))
    res.setdefault("success", True)
    res.setdefault("failure_reason", "")
    res.setdefault("collision_count", 0)
    res.setdefault("min_bundle_clearance_m", 5.0)
    res.setdefault("delivery_error_m", 0.0)
    res.setdefault("rms_swing_deg", float(res.get("max_swing_deg", 0.0)) * 0.5)
    res.setdefault("loaded_max_swing_deg", float(res.get("max_swing_deg", 0.0)))
    res.setdefault("hook_time_s", float(cfg.get("hook_dwell_s", 8.0)) + float(cfg.get("release_dwell_s", 6.0)))
    if "flight_time_s" not in res:
        res["flight_time_s"] = max(0.0, float(res.get("cycle_time_s", 0.0)) - float(res["hook_time_s"]))
    if "total_energy_Wh" not in res and "mean_power_kW" in res and "cycle_time_s" in res:
        res["total_energy_Wh"] = float(res["mean_power_kW"]) * 1000.0 * (float(res["cycle_time_s"]) / 3600.0)

    e_wh = float(res.get("total_energy_Wh", float("nan")))
    if "battery_used_pp_lap" not in res:
        res["battery_used_pp_lap"] = (e_wh / BATTERY_NOMINAL_WH) * 100.0 if np.isfinite(e_wh) else float("nan")
    if "laps_per_battery" not in res:
        e_kwh = e_wh / 1000.0 if np.isfinite(e_wh) else 0.0
        res["laps_per_battery"] = (BATTERY_USABLE_KWH / e_kwh) if e_kwh > 1e-6 else 0.0

    # Compute CTE metrics from sim_xy / telemetry against real kml_segments_xy
    sim_xy = _extract_sim_xy(res)
    kml_segs = route.get("kml_segments_xy")
    if sim_xy is not None and kml_segs is not None and "cte_median_m" not in res:
        cte = compute_cte_metrics(sim_xy, kml_segs)
        res["cte_median_m"] = cte["cte_median_m"]
        res["cte_p90_m"] = cte["cte_p90_m"]
        res["cte_max_m"] = cte["cte_max_m"]
        res.setdefault("sim_lap_dist_m", cte["sim_path_len_m"])
    elif sim_xy is not None and "sim_lap_dist_m" not in res:
        diffs = np.diff(sim_xy, axis=0)
        res["sim_lap_dist_m"] = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())

    res.setdefault("cte_median_m", float("nan"))
    res.setdefault("cte_p90_m", float("nan"))
    res.setdefault("cte_max_m", float("nan"))
    res.setdefault("sim_lap_dist_m", float(route.get("kml_roundtrip_len_m", 2.0 * float(route.get("d_m", 0.0)))))

    # Keep lightweight sim_xy preview only for small track plots if requested, strip heavy telemetry
    if sim_xy is not None and bool(cfg.get("keep_sim_xy", False)):
        res["_sim_xy_preview"] = sim_xy
    res.pop("telemetry", None)
    res.pop("sim_xy", None)
    return res


def _init_worker(sim_fn: Callable[[Dict[str, Any], Dict[str, Any]], Any]) -> None:
    """Pool worker initializer storing sim_fn in module global."""
    global _GLOBAL_SIM_FN
    _GLOBAL_SIM_FN = sim_fn


def _worker_call(task: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    """Execute one simulation task safely in a worker process."""
    route, cfg = task
    if _GLOBAL_SIM_FN is None:
        raise RuntimeError("Worker sim_fn not initialized")
    try:
        raw = _GLOBAL_SIM_FN(route, cfg)
        return _normalize_sim_output(raw, route, cfg)
    except Exception as exc:  # pragma: no cover
        return {
            "scene_id": str(route.get("scene_id", route.get("record_id", "unknown"))),
            "success": False,
            "failure_reason": f"exception: {exc}",
            "control_mode": str(cfg.get("control_mode", "anti_swing")),
            "cycle_time_s": float("nan"),
            "flight_time_s": float("nan"),
            "hook_time_s": float("nan"),
            "max_swing_deg": float("nan"),
            "rms_swing_deg": float("nan"),
            "loaded_max_swing_deg": float("nan"),
            "max_tension_N": float("nan"),
            "mean_power_kW": float("nan"),
            "total_energy_Wh": float("nan"),
            "battery_used_pp_lap": float("nan"),
            "laps_per_battery": 0.0,
            "min_bundle_clearance_m": 0.0,
            "collision_count": 1,
            "delivery_error_m": float("nan"),
            "cte_median_m": float("nan"),
            "cte_p90_m": float("nan"),
            "cte_max_m": float("nan"),
            "sim_lap_dist_m": float("nan"),
        }


def run_parallel_sims(
    tasks: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    sim_fn: Callable[[Dict[str, Any], Dict[str, Any]], Any],
    n_workers: int = 48,
) -> List[Dict[str, Any]]:
    """Run (route_dict, sim_config_dict) tasks in parallel via multiprocessing.Pool."""
    if not tasks:
        return []
    eff_workers = max(1, min(int(n_workers), len(tasks)))
    if eff_workers == 1:
        _init_worker(sim_fn)
        return [_worker_call(t) for t in tasks]

    ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(ctx_name)
    with ctx.Pool(processes=eff_workers, initializer=_init_worker, initargs=(sim_fn,)) as pool:
        results = pool.map(_worker_call, tasks)
    return results


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MdAPE, RMSE, R^2, Pearson r, and median bias on finite pairs."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) == 0:
        return {"n": 0, "mae": float("nan"), "mdape_pct": float("nan"), "rmse": float("nan"), "r2": float("nan"), "pearson_r": float("nan"), "median_bias": float("nan")}
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    mdape = float(np.median(np.abs(err) / np.maximum(np.abs(yt), 1e-6) * 100.0))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    pearson_r = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else float("nan")
    return {
        "n": int(len(yt)),
        "mae": round(mae, 4),
        "mdape_pct": round(mdape, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4) if math.isfinite(r2) else r2,
        "pearson_r": round(pearson_r, 4) if math.isfinite(pearson_r) else pearson_r,
        "median_bias": round(float(np.median(err)), 4),
    }


def run_exp1_empirical_validation(
    routes_df: pd.DataFrame,
    sim_fn: Callable[[Dict[str, Any], Dict[str, Any]], Any],
    n_workers: int = 48,
    sim_config_base: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Exp 1: Validate simulated tracking, duration, and battery energy on 100 real tracks."""
    base_cfg = SimConfig(control_mode="anti_swing").to_dict()
    if sim_config_base:
        base_cfg.update(sim_config_base)

    # Pick up to 6 diverse routes to retain sim_xy previews for fig1 overlay
    preview_idx = set()
    if len(routes_df) > 0:
        for b in ("<150", "150-350", ">350"):
            if "dist_bin" in routes_df.columns:
                sub_idx = routes_df.index[routes_df["dist_bin"] == b].tolist()
                if sub_idx:
                    preview_idx.add(sub_idx[0])
                    preview_idx.add(sub_idx[-1])

    routes = routes_df.to_dict(orient="records")
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for idx, r in enumerate(routes):
        cfg = dict(base_cfg)
        kg = float(r.get("payload_per_lap_kg", r.get("kg_obs", DEFAULT_PAYLOAD_KG)))
        if np.isfinite(kg) and 20.0 <= kg <= 140.0:
            cfg["m_payload_kg"] = kg
        if "wind_ms" in r and np.isfinite(r["wind_ms"]) and "wind_speed_ms" not in (sim_config_base or {}):
            cfg["wind_speed_ms"] = float(r["wind_ms"])
        d_m = float(r.get("d_m", r.get("range_m", 250.0)))
        t_wb = WB_INTERCEPT_S + 2.0 * d_m / WB_CRUISE_MS
        cfg["max_time_s"] = float(max(float(cfg.get("max_time_s", 420.0)), t_wb * 1.8))
        cfg["seed"] = int(base_cfg.get("seed", 42)) + idx
        cfg["keep_sim_xy"] = idx in preview_idx
        tasks.append((r, cfg))

    raw_results = run_parallel_sims(tasks, sim_fn, n_workers=n_workers)
    sample_trajectories: List[Dict[str, Any]] = []
    clean_rows: List[Dict[str, Any]] = []
    for idx, (r, res) in enumerate(zip(routes, raw_results)):
        xy_prev = res.pop("_sim_xy_preview", None)
        if xy_prev is not None:
            sample_trajectories.append(
                {
                    "scene_id": str(res["scene_id"]),
                    "dist_bin": str(r.get("dist_bin", "")),
                    "slope_bin": str(r.get("slope_bin", "")),
                    "d_m": float(r.get("d_m", r.get("range_m", 0.0))),
                    "cte_median_m": float(res.get("cte_median_m", float("nan"))),
                    "sim_xy": xy_prev,
                    "kml_segments_xy": r.get("kml_segments_xy"),
                    "waypoints_to_B": r.get("waypoints_to_B"),
                    "waypoints_to_A": r.get("waypoints_to_A"),
                }
            )
        clean_rows.append(res)

    sim_df = pd.DataFrame(clean_rows)
    merged = routes_df.reset_index(drop=True).copy()
    for col in sim_df.columns:
        if col == "scene_id":
            continue
        merged[f"sim_{col}" if col in merged.columns else col] = sim_df[col].values

    # Ensure standard column aliases exist
    if "t_obs_lap_s" not in merged.columns and "t_obs_s" in merged.columns:
        merged["t_obs_lap_s"] = merged["t_obs_s"]
    if "dq_obs_lap_pp" not in merged.columns and "battery_used_pct" in merged.columns and "platform_laps" in merged.columns:
        merged["dq_obs_lap_pp"] = merged["battery_used_pct"] / merged["platform_laps"]
    if "obs_lap_dist_m" not in merged.columns and "trajectory_length_m" in merged.columns and "platform_laps" in merged.columns:
        merged["obs_lap_dist_m"] = merged["trajectory_length_m"] / merged["platform_laps"]
    if "range_m" not in merged.columns:
        merged["range_m"] = merged["d_m"]

    succ = merged[merged["success"].astype(bool)].copy()
    dur_metrics = _regression_metrics(succ["t_obs_lap_s"].to_numpy(float), succ["cycle_time_s"].to_numpy(float))
    wb_metrics = _regression_metrics(succ["t_whitebox_v2_s"].to_numpy(float), succ["cycle_time_s"].to_numpy(float))
    bat_metrics = (
        _regression_metrics(succ["dq_obs_lap_pp"].to_numpy(float), succ["battery_used_pp_lap"].to_numpy(float))
        if "dq_obs_lap_pp" in succ.columns
        else {}
    )

    dir_stats = (
        compute_controlled_slope_direction_stats(succ, energy_col="battery_used_pp_lap")
        if "dh_m" in succ.columns
        else {}
    )

    def _agg_bins(df_in: pd.DataFrame, col: str) -> pd.DataFrame:
        if col not in df_in.columns or len(df_in) == 0:
            return pd.DataFrame()
        g = df_in.groupby(col, observed=True).agg(
            n=("scene_id", "size"),
            range_m_med=("range_m", "median"),
            t_obs_mean=("t_obs_lap_s", "mean"),
            t_obs_med=("t_obs_lap_s", "median"),
            t_sim_mean=("cycle_time_s", "mean"),
            t_sim_med=("cycle_time_s", "median"),
            t_wb_med=("t_whitebox_v2_s", "median"),
            dq_obs_med=("dq_obs_lap_pp", "median"),
            dq_sim_med=("battery_used_pp_lap", "median"),
            cte_med=("cte_median_m", "median"),
            cte_p90=("cte_p90_m", "median"),
        ).reset_index()
        g["mean_rel_err_pct"] = (
            np.abs(g["t_sim_mean"] - g["t_obs_mean"]) / np.maximum(g["t_obs_mean"], 1.0) * 100.0
        )
        return g

    binned_dist = _agg_bins(succ, "dist_bin")
    binned_slope = _agg_bins(succ, "slope_bin")

    lap_dist_rel_err = (
        float(
            np.nanmedian(
                np.abs(succ["sim_lap_dist_m"] - succ["obs_lap_dist_m"])
                / np.maximum(succ["obs_lap_dist_m"], 1.0)
                * 100.0
            )
        )
        if ("obs_lap_dist_m" in succ.columns and len(succ))
        else float("nan")
    )

    metrics = {
        "n_total_routes": int(len(merged)),
        "n_success": int(len(succ)),
        "mission_success_rate_pct": round(float(len(succ) / max(len(merged), 1) * 100.0), 2),
        "enu_range_diff_median_m": round(float(np.nanmedian(merged["enu_range_diff_m"])), 6) if "enu_range_diff_m" in merged.columns else 0.0,
        "cte_median_m": round(float(np.nanmedian(succ["cte_median_m"])), 3) if len(succ) else float("nan"),
        "cte_p90_m": round(float(np.nanmedian(succ["cte_p90_m"])), 3) if len(succ) else float("nan"),
        "lap_distance_rel_err_median_pct": round(lap_dist_rel_err, 3),
        "duration_sim_vs_obs": dur_metrics,
        "duration_sim_vs_whitebox_v2": wb_metrics,
        "dist_bin_mean_rel_err_max_pct": round(float(binned_dist["mean_rel_err_pct"].max()), 3) if len(binned_dist) else float("nan"),
        "battery_sim_vs_obs_pp": bat_metrics,
        "upslope_direction_controlled": dir_stats,
        "power_kw_sim_median": round(float(succ["mean_power_kW"].median()), 3) if len(succ) else float("nan"),
    }

    return {
        "results_df": merged,
        "metrics": metrics,
        "binned_by_dist": binned_dist,
        "binned_by_slope": binned_slope,
        "sample_trajectories": sample_trajectories,
    }


def select_representative_routes(
    routes_df: pd.DataFrame,
    target_slopes: Sequence[float] = DEFAULT_SLOPES,
) -> pd.DataFrame:
    """Select one representative real route per target slope (5/15/25/35 deg)."""
    pool = routes_df.copy()
    d_col = "d_m" if "d_m" in pool.columns else "range_m"
    s_col = "slope_deg_mean" if "slope_deg_mean" in pool.columns else "slope_eff"

    med_pool = pool[pool[d_col].between(150.0, 350.0)]
    if len(med_pool) < len(target_slopes):
        med_pool = pool

    chosen_rows: List[Dict[str, Any]] = []
    used_ids = set()
    id_col = "scene_id" if "scene_id" in pool.columns else "record_id"
    for target in target_slopes:
        avail = med_pool[~med_pool[id_col].isin(used_ids)]
        if len(avail) == 0:
            avail = pool[~pool[id_col].isin(used_ids)]
        if len(avail) == 0:
            avail = pool
        idx = (avail[s_col] - float(target)).abs().idxmin()
        row = avail.loc[idx].to_dict()
        row["target_slope_deg"] = float(target)
        used_ids.add(row[id_col])
        chosen_rows.append(row)

    return pd.DataFrame(chosen_rows).reset_index(drop=True)


def run_exp2_envelope_ablation(
    rep_routes: pd.DataFrame,
    sim_fn: Callable[[Dict[str, Any], Dict[str, Any]], Any],
    n_workers: int = 48,
    wind_speeds: Sequence[float] = DEFAULT_WINDS_MS,
    payloads: Sequence[float] = DEFAULT_PAYLOADS_KG,
    control_modes: Sequence[str] = DEFAULT_CONTROL_MODES,
    sim_config_base: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Exp 2: Operational envelope grid over slope x wind x payload x control_mode."""
    base_cfg = SimConfig().to_dict()
    if sim_config_base:
        base_cfg.update(sim_config_base)

    routes = rep_routes.to_dict(orient="records")
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    meta_rows: List[Dict[str, Any]] = []

    seed_base = int(base_cfg.get("seed", 42))
    run_idx = 0
    for r in routes:
        d_val = float(r.get("d_m", r.get("range_m", 250.0)))
        s_val = float(r.get("slope_deg_mean", r.get("slope_eff", 15.0)))
        target_slope = float(r.get("target_slope_deg", s_val))
        for wind in wind_speeds:
            for payload in payloads:
                for mode in control_modes:
                    cfg = dict(base_cfg)
                    cfg["wind_speed_ms"] = float(wind)
                    cfg["gust_amp_ms"] = float(0.25 * wind) if wind > 0.0 else 0.0
                    cfg["m_payload_kg"] = float(payload)
                    cfg["control_mode"] = str(mode)
                    cfg["seed"] = seed_base + run_idx
                    t_wb = WB_INTERCEPT_S + 2.0 * d_val / WB_CRUISE_MS
                    cfg["max_time_s"] = float(max(float(cfg.get("max_time_s", 420.0)), t_wb * 1.8))
                    tasks.append((r, cfg))
                    meta_rows.append(
                        {
                            "scene_id": str(r.get("scene_id", r.get("record_id", "unknown"))),
                            "d_m": d_val,
                            "dz_m": float(r.get("dz_m", -float(r.get("dh_m", 0.0)))),
                            "slope_deg_mean": s_val,
                            "slope_deg_max": float(r.get("slope_deg_max", s_val)),
                            "target_slope_deg": target_slope,
                            "wind_speed_ms": float(wind),
                            "m_payload_kg": float(payload),
                            "control_mode": str(mode),
                        }
                    )
                    run_idx += 1

    raw_results = run_parallel_sims(tasks, sim_fn, n_workers=n_workers)
    out_rows: List[Dict[str, Any]] = []
    for meta, res in zip(meta_rows, raw_results):
        succ = bool(res.get("success", False))
        cyc = float(res.get("cycle_time_s", float("nan")))
        col_cnt = int(res.get("collision_count", 0))
        fail_reason = str(res.get("failure_reason", ""))
        collision_flag = col_cnt > 0 or ("collision" in fail_reason.lower()) or ("ground" in fail_reason.lower())

        gross_th = (
            (3600.0 / cyc) * (meta["m_payload_kg"] / 1000.0)
            if (np.isfinite(cyc) and cyc > 0.0)
            else 0.0
        )
        eff_th = gross_th if succ else 0.0
        energy_wh = float(res.get("total_energy_Wh", float("nan")))

        out_rows.append(
            {
                **meta,
                "success": succ,
                "success_rate": 1.0 if succ else 0.0,
                "failure_reason": fail_reason,
                "cycle_time_s": cyc,
                "flight_time_s": float(res.get("flight_time_s", float("nan"))),
                "hook_time_s": float(res.get("hook_time_s", float("nan"))),
                "max_swing_deg": float(res.get("max_swing_deg", float("nan"))),
                "rms_swing_deg": float(res.get("rms_swing_deg", float("nan"))),
                "loaded_max_swing_deg": float(res.get("loaded_max_swing_deg", float("nan"))),
                "max_tension_N": float(res.get("max_tension_N", float("nan"))),
                "mean_power_kW": float(res.get("mean_power_kW", float("nan"))),
                "total_energy_Wh": energy_wh,
                "battery_used_pp_lap": float(res.get("battery_used_pp_lap", float("nan"))),
                "energy_kwh_per_cycle": energy_wh / 1000.0 if np.isfinite(energy_wh) else float("nan"),
                "laps_per_battery": float(res.get("laps_per_battery", 0.0)),
                "min_bundle_clearance_m": float(res.get("min_bundle_clearance_m", float("nan"))),
                "collision_count": col_cnt,
                "collision_rate": 1.0 if collision_flag else 0.0,
                "delivery_error_m": float(res.get("delivery_error_m", float("nan"))),
                "gross_throughput_th": gross_th,
                "effective_throughput_th": eff_th,
            }
        )

    return pd.DataFrame(out_rows)


def summarize_exp2_envelope(exp2_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Exp 2 ablation table by slope x wind x control_mode."""
    return (
        exp2_df.groupby(["target_slope_deg", "wind_speed_ms", "control_mode"], as_index=False)
        .agg(
            n_runs=("scene_id", "size"),
            success_rate=("success_rate", "mean"),
            collision_rate=("collision_rate", "mean"),
            max_swing_deg=("max_swing_deg", "mean"),
            rms_swing_deg=("rms_swing_deg", "mean"),
            cycle_time_s=("cycle_time_s", "mean"),
            mean_power_kW=("mean_power_kW", "mean"),
            total_energy_Wh=("total_energy_Wh", "mean"),
            effective_throughput_th=("effective_throughput_th", "mean"),
        )
        .sort_values(["control_mode", "target_slope_deg", "wind_speed_ms"])
        .reset_index(drop=True)
    )


def run_exp3_econ_vstar(
    exp2_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    table4_csv: str = TABLE4_PARAMS_CSV,
    kappas: Sequence[float] = DEFAULT_TABLE4_KAPPAS,
    fees: Sequence[float] = DEFAULT_FEES,
    crf_plus_m: Optional[float] = None,
    c_vehicle_yuan_t: float = 20.0,
    hourly_fixed_yuan_h: float = 67.5,
    energy_yuan_kwh: float = 5.46,
) -> pd.DataFrame:
    """Exp 3: Physics-adjusted economic threshold V* using Zhushan v2.1 table4_eng_params.

    V* = (kappa * crf_plus_m * L_km + F) / (c_uav - c_vehicle)
    with crf_plus_m = 0.199 (table4 B3-17) and road capex levels from table4 B3-18.
    """
    t4 = load_table4_econ_params(table4_csv)
    ann_coeff = float(crf_plus_m) if crf_plus_m is not None else float(t4["crf_plus_m"])

    work_df = exp2_df.copy()
    if (np.isclose(work_df["m_payload_kg"], DEFAULT_PAYLOAD_KG)).any():
        work_df = work_df[np.isclose(work_df["m_payload_kg"], DEFAULT_PAYLOAD_KG)].copy()

    d_col = "d_m" if "d_m" in routes_df.columns else "range_m"
    d_m_global = float(routes_df[d_col].median())

    t_wb = WB_INTERCEPT_S + 2.0 * d_m_global / WB_CRUISE_MS
    e_wb_kwh = EMPIRICAL_P_EFF_KW * (t_wb / 3600.0)
    payload_t_nom = DEFAULT_PAYLOAD_KG / 1000.0
    c_uav_wb = (hourly_fixed_yuan_h * (t_wb / 3600.0) + e_wb_kwh * energy_yuan_kwh) / payload_t_nom
    c_uav_table4_curve = 54.26 + 0.08787 * d_m_global

    grouped = work_df.groupby(["target_slope_deg", "wind_speed_ms", "control_mode"], as_index=False)
    econ_rows: List[Dict[str, Any]] = []

    for (slope_deg, wind_ms, mode), grp in grouped:
        succ_grp = grp[grp["success"].astype(bool)]
        succ_rate = float(grp["success_rate"].mean())
        eff_th = float(grp["effective_throughput_th"].mean())
        d_m_cell = float(grp["d_m"].median())

        if len(succ_grp) > 0 and succ_rate > 0.0:
            cyc_s = float(succ_grp["cycle_time_s"].mean())
            e_kwh = float(succ_grp["total_energy_Wh"].mean()) / 1000.0
            p_kw = float(succ_grp["mean_power_kW"].mean())
            payload_t = float(succ_grp["m_payload_kg"].mean()) / 1000.0
            cost_cycle = hourly_fixed_yuan_h * (cyc_s / 3600.0) + e_kwh * energy_yuan_kwh
            c_uav_gross = cost_cycle / max(payload_t, 1e-6)
            c_uav_eff = c_uav_gross / succ_rate
            uav_feasible = True
        else:
            cyc_s = float("nan")
            e_kwh = float("nan")
            p_kw = float("nan")
            c_uav_gross = float("inf")
            c_uav_eff = float("inf")
            uav_feasible = False

        tan_s = math.tan(math.radians(min(float(slope_deg), 80.0)))
        mu_road = max(1.0, tan_s / G_MAX_ROAD)
        l_route_km = (d_m_global / 1000.0) * mu_road

        delta_c = (c_uav_eff - c_vehicle_yuan_t) if uav_feasible else float("inf")
        delta_c_wb = c_uav_wb - c_vehicle_yuan_t

        for kappa in kappas:
            for fee in fees:
                ann_cost_1km = float(kappa) * ann_coeff * 1.0 + float(fee)
                ann_cost_route = float(kappa) * ann_coeff * l_route_km + float(fee)

                if not uav_feasible:
                    vstar_1km = 0.0
                    vstar_route = 0.0
                elif delta_c <= 0.0:
                    vstar_1km = float("inf")
                    vstar_route = float("inf")
                else:
                    vstar_1km = ann_cost_1km / delta_c
                    vstar_route = ann_cost_route / delta_c

                vstar_wb_1km = ann_cost_1km / max(delta_c_wb, 1e-6)

                econ_rows.append(
                    {
                        "target_slope_deg": float(slope_deg),
                        "wind_speed_ms": float(wind_ms),
                        "control_mode": str(mode),
                        "kappa_yuan_km": float(kappa),
                        "F_yuan": float(fee),
                        "crf_plus_m": ann_coeff,
                        "uav_feasible": uav_feasible,
                        "success_rate": round(succ_rate, 4),
                        "cycle_time_s": cyc_s,
                        "mean_power_kW": p_kw,
                        "energy_kwh_per_cycle": e_kwh,
                        "effective_throughput_th": round(eff_th, 4),
                        "c_uav_gross_yuan_t": round(c_uav_gross, 2) if math.isfinite(c_uav_gross) else float("inf"),
                        "c_uav_yuan_t": round(c_uav_eff, 2) if math.isfinite(c_uav_eff) else float("inf"),
                        "c_uav_whitebox_yuan_t": round(c_uav_wb, 2),
                        "c_uav_table4_yuan_t": round(c_uav_table4_curve, 2),
                        "c_vehicle_yuan_t": float(c_vehicle_yuan_t),
                        "delta_c_yuan_t": round(delta_c, 2) if math.isfinite(delta_c) else float("inf"),
                        "d_m_ref": round(d_m_global, 2),
                        "d_m_cell": round(d_m_cell, 2),
                        "mu_road": round(mu_road, 3),
                        "L_route_km": round(l_route_km, 4),
                        "Vstar_1km_t_yr": round(vstar_1km, 2) if math.isfinite(vstar_1km) else float("inf"),
                        "Vstar_route_t_yr": round(vstar_route, 2) if math.isfinite(vstar_route) else float("inf"),
                        "Vstar_whitebox_1km_t_yr": round(vstar_wb_1km, 2),
                    }
                )

    return pd.DataFrame(econ_rows)
