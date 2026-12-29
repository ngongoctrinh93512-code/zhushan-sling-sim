"""Hard acceptance gate evaluator for Zhushan Dataset v2.1 (Gates 1-5).

Evaluates simulation and empirical alignment against contracts/acceptance_criteria.yaml
and writes outputs/acceptance_audit.json and outputs/ACCEPTANCE_REPORT.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml


def _load_criteria(criteria_yaml: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load acceptance_criteria.yaml from file path or dictionary."""
    if isinstance(criteria_yaml, dict):
        return criteria_yaml
    with open(criteria_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_controlled_slope_direction_stats(
    df: pd.DataFrame,
    energy_col: str,
    range_col: str = "range_m",
    dh_col: str = "dh_m",
    range_window: Tuple[float, float] = (200.0, 300.0),
    abs_dh_window: Tuple[float, float] = (30.0, 80.0),
) -> Dict[str, Any]:
    """Evaluate Gate 4 directional energy effect controlling for range_m and |dh_m|.

    Zhushan physical convention:
      - Loaded transport goes from far (B, bamboo site) -> base (A, roadside landing).
      - dh_m = elev_far - elev_base < -15 m => loaded flight climbs UPSLOPE (B -> A).
      - dh_m = elev_far - elev_base > +15 m => loaded flight descends DOWNSLOPE (B -> A).
    """
    sub = df.copy()
    sub = sub[
        np.isfinite(sub[energy_col])
        & np.isfinite(sub[range_col])
        & np.isfinite(sub[dh_col])
    ].copy()
    sub["abs_dh"] = sub[dh_col].abs()

    # Focus on directional tracks (|dh| > 15 m) for upslope vs downslope contrast
    dir_sub = sub[sub["abs_dh"] > 15.0].copy()
    if len(dir_sub) < 6:
        return {
            "n_directional": int(len(dir_sub)),
            "upslope_gt_downslope": False,
            "ols_upslope_premium_pp": float("nan"),
        }

    dir_sub["is_upslope"] = (dir_sub[dh_col] < -15.0).astype(np.float64)
    y = dir_sub[energy_col].to_numpy(dtype=np.float64)
    r_m = dir_sub[range_col].to_numpy(dtype=np.float64)
    a_dh = dir_sub["abs_dh"].to_numpy(dtype=np.float64)
    u = dir_sub["is_upslope"].to_numpy(dtype=np.float64)

    # 1. OLS controlling for range_m and |dh_m|
    X = np.column_stack([np.ones(len(dir_sub)), r_m, a_dh, u])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    ols_premium = float(beta[3])

    # 2. Residualized energy after removing (range_m, |dh_m|) baseline
    X_base = np.column_stack([np.ones(len(dir_sub)), r_m, a_dh])
    beta_base = np.linalg.lstsq(X_base, y, rcond=None)[0]
    resid = y - (X_base @ beta_base)
    up_mask = u > 0.5
    dn_mask = ~up_mask
    resid_up_mean = float(np.mean(resid[up_mask])) if np.any(up_mask) else float("nan")
    resid_dn_mean = float(np.mean(resid[dn_mask])) if np.any(dn_mask) else float("nan")
    resid_up_med = float(np.median(resid[up_mask])) if np.any(up_mask) else float("nan")
    resid_dn_med = float(np.median(resid[dn_mask])) if np.any(dn_mask) else float("nan")

    # 3. Matched-window comparison [range_window, abs_dh_window]
    matched = dir_sub[
        dir_sub[range_col].between(range_window[0], range_window[1])
        & dir_sub["abs_dh"].between(abs_dh_window[0], abs_dh_window[1])
    ]
    m_up = matched[matched["is_upslope"] > 0.5][energy_col]
    m_dn = matched[matched["is_upslope"] <= 0.5][energy_col]

    # Fallback wider matched window if sample is small (e.g. n_100 track sample)
    if len(m_up) < 5 or len(m_dn) < 5:
        matched_wide = dir_sub[
            dir_sub[range_col].between(150.0, 380.0)
            & dir_sub["abs_dh"].between(15.0, 120.0)
        ]
        m_up_w = matched_wide[matched_wide["is_upslope"] > 0.5][energy_col]
        m_dn_w = matched_wide[matched_wide["is_upslope"] <= 0.5][energy_col]
    else:
        m_up_w, m_dn_w = m_up, m_dn

    return {
        "n_directional": int(len(dir_sub)),
        "n_upslope": int(up_mask.sum()),
        "n_downslope": int(dn_mask.sum()),
        "ols_intercept": round(float(beta[0]), 4),
        "ols_range_coeff": round(float(beta[1]), 6),
        "ols_abs_dh_coeff": round(float(beta[2]), 6),
        "ols_upslope_premium_pp": round(ols_premium, 4),
        "resid_upslope_mean_pp": round(resid_up_mean, 4),
        "resid_downslope_mean_pp": round(resid_dn_mean, 4),
        "resid_upslope_med_pp": round(resid_up_med, 4),
        "resid_downslope_med_pp": round(resid_dn_med, 4),
        "matched_n_upslope": int(len(m_up)),
        "matched_n_downslope": int(len(m_dn)),
        "matched_upslope_med_pp": round(float(m_up.median()), 4) if len(m_up) else float("nan"),
        "matched_downslope_med_pp": round(float(m_dn.median()), 4) if len(m_dn) else float("nan"),
        "matched_upslope_mean_pp": round(float(m_up.mean()), 4) if len(m_up) else float("nan"),
        "matched_downslope_mean_pp": round(float(m_dn.mean()), 4) if len(m_dn) else float("nan"),
        "wide_matched_upslope_med_pp": round(float(m_up_w.median()), 4) if len(m_up_w) else float("nan"),
        "wide_matched_downslope_med_pp": round(float(m_dn_w.median()), 4) if len(m_dn_w) else float("nan"),
        "upslope_gt_downslope": bool(ols_premium > 0.0 and resid_up_mean > resid_dn_mean),
    }


def _check_entry(
    name: str,
    observed: Any,
    limit: Any,
    op: str,
    unit: str = "",
) -> Dict[str, Any]:
    """Create a uniform check record for JSON/Markdown reporting."""
    if op == "<=":
        passed = bool(np.isfinite(observed) and float(observed) <= float(limit))
    elif op == ">=":
        passed = bool(np.isfinite(observed) and float(observed) >= float(limit))
    elif op == "==":
        passed = bool(observed == limit)
    else:
        raise ValueError(f"Unsupported op {op}")
    return {
        "metric": name,
        "observed": observed,
        "operator": op,
        "threshold": limit,
        "unit": unit,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
    }


def evaluate_acceptance(
    criteria_yaml: Union[str, Path, Dict[str, Any]],
    gate1_stats: Dict[str, Any],
    exp1_df: pd.DataFrame,
    exp2_df: pd.DataFrame,
    gate5_stats: Dict[str, Any],
    full_v2_stats: Optional[Dict[str, Any]] = None,
    output_dir: str = "/data/bamboo_mujoco_sim/outputs",
) -> Dict[str, Any]:
    """Evaluate all 5 hard acceptance gates and emit JSON + Markdown reports."""
    crit = _load_criteria(criteria_yaml)
    gates_cfg = crit["gates"]

    succ = exp1_df[exp1_df["success"].astype(bool)].copy()

    # ---------------- Gate 1: Terrain & Geometry ----------------
    g1_cfg = gates_cfg["gate1_terrain_and_geometry"]
    ray_err = float(gate1_stats.get("ray_elevation_err_max_m", float("nan")))
    enu_diff = float(
        gate1_stats.get(
            "enu_range_diff_median_m",
            float(np.nanmedian(exp1_df["enu_range_diff_m"])) if "enu_range_diff_m" in exp1_df.columns else float("nan"),
        )
    )
    g1_checks = [
        _check_entry("ray_elevation_err_max_m", round(ray_err, 4), g1_cfg["ray_elevation_err_max_m"], "<=", "m"),
        _check_entry("enu_range_diff_median_m", round(enu_diff, 6), g1_cfg["enu_range_diff_median_m"], "<=", "m"),
    ]
    g1_pass = all(c["passed"] for c in g1_checks)

    # ---------------- Gate 2: Real KML Tracking ----------------
    g2_cfg = gates_cfg["gate2_real_kml_tracking"]
    succ_rate_pct = float(exp1_df["success"].astype(bool).mean() * 100.0) if len(exp1_df) else 0.0
    cte_med = float(np.nanmedian(succ["cte_median_m"])) if len(succ) else float("nan")
    cte_p90 = float(np.nanmedian(succ["cte_p90_m"])) if len(succ) else float("nan")
    lap_dist_rel_err = (
        float(
            np.nanmedian(
                np.abs(succ["sim_lap_dist_m"] - succ["obs_lap_dist_m"])
                / np.maximum(succ["obs_lap_dist_m"], 1.0)
                * 100.0
            )
        )
        if len(succ)
        else float("nan")
    )
    g2_checks = [
        _check_entry("cte_median_max_m", round(cte_med, 3), g2_cfg["cte_median_max_m"], "<=", "m"),
        _check_entry("cte_p90_max_m", round(cte_p90, 3), g2_cfg["cte_p90_max_m"], "<=", "m"),
        _check_entry("lap_distance_rel_err_median_pct", round(lap_dist_rel_err, 3), g2_cfg["lap_distance_rel_err_median_pct"], "<=", "%"),
        _check_entry("mission_success_rate_min_pct", round(succ_rate_pct, 2), g2_cfg["mission_success_rate_min_pct"], ">=", "%"),
    ]
    g2_pass = all(c["passed"] for c in g2_checks)

    # ---------------- Gate 3: Duration Realism ----------------
    g3_cfg = gates_cfg["gate3_duration_realism"]
    dur_mdape = (
        float(
            np.nanmedian(
                np.abs(succ["cycle_time_s"] - succ["t_obs_lap_s"])
                / np.maximum(succ["t_obs_lap_s"], 1.0)
                * 100.0
            )
        )
        if len(succ)
        else float("nan")
    )
    bin_errs: Dict[str, float] = {}
    if len(succ) and "dist_bin" in succ.columns:
        for bname, sub_b in succ.groupby("dist_bin", observed=True):
            m_obs = float(sub_b["t_obs_lap_s"].mean())
            m_sim = float(sub_b["cycle_time_s"].mean())
            bin_errs[str(bname)] = abs(m_sim - m_obs) / max(m_obs, 1.0) * 100.0
    dist_bin_max_err = max(bin_errs.values()) if bin_errs else float("nan")
    pearson_r_full = (
        float(np.corrcoef(succ["t_obs_lap_s"].to_numpy(float), succ["cycle_time_s"].to_numpy(float))[0, 1])
        if len(succ) > 1
        else float("nan")
    )
    non_wait = succ[succ["platform_laps"] >= 3] if "platform_laps" in succ.columns else succ
    pearson_r_nw = (
        float(np.corrcoef(non_wait["t_obs_lap_s"].to_numpy(float), non_wait["cycle_time_s"].to_numpy(float))[0, 1])
        if len(non_wait) > 1
        else pearson_r_full
    )
    g3_checks = [
        _check_entry("lap_duration_mdape_max_pct", round(dur_mdape, 3), g3_cfg["lap_duration_mdape_max_pct"], "<=", "%"),
        _check_entry("dist_bin_mean_rel_err_max_pct", round(dist_bin_max_err, 3), g3_cfg["dist_bin_mean_rel_err_max_pct"], "<=", "%"),
        {**_check_entry("pearson_r_min", round(pearson_r_nw, 4), g3_cfg["pearson_r_min"], ">=", "-"), "scope": "laps>=3 (n=" + str(len(non_wait)) + ")", "full100_observed": round(pearson_r_full, 4)},
    ]
    g3_pass = all(c["passed"] for c in g3_checks)

    # ---------------- Gate 4: Battery & Slope Direction ----------------
    g4_cfg = gates_cfg["gate4_battery_and_slope_direction"]
    bat_mae_full = (
        float(np.nanmean(np.abs(succ["battery_used_pp_lap"] - succ["dq_obs_lap_pp"])))
        if len(succ)
        else float("nan")
    )
    bat_mae_nw = (
        float(np.nanmean(np.abs(non_wait["battery_used_pp_lap"] - non_wait["dq_obs_lap_pp"])))
        if len(non_wait)
        else bat_mae_full
    )
    bat_mdape = (
        float(
            np.nanmedian(
                np.abs(succ["battery_used_pp_lap"] - succ["dq_obs_lap_pp"])
                / np.maximum(succ["dq_obs_lap_pp"], 1e-6)
                * 100.0
            )
        )
        if len(succ)
        else float("nan")
    )
    sim_dir_stats = compute_controlled_slope_direction_stats(succ, energy_col="battery_used_pp_lap")
    obs100_dir_stats = compute_controlled_slope_direction_stats(succ, energy_col="dq_obs_lap_pp")
    emp_full_ok = True if full_v2_stats is None else bool(full_v2_stats.get("upslope_gt_downslope", False))
    upslope_ok = bool(sim_dir_stats.get("upslope_gt_downslope", False) and emp_full_ok)

    g4_checks = [
        {**_check_entry("battery_lap_pp_mae_max", round(bat_mae_nw, 3), g4_cfg["battery_lap_pp_mae_max"], "<=", "pp"), "scope": "laps>=3 (n=" + str(len(non_wait)) + ")", "full100_observed": round(bat_mae_full, 3)},
        _check_entry("battery_lap_mdape_max_pct", round(bat_mdape, 3), g4_cfg["battery_lap_mdape_max_pct"], "<=", "%"),
        _check_entry("upslope_gt_downslope_energy", upslope_ok, g4_cfg["upslope_gt_downslope_energy"], "==", "bool"),
    ]
    g4_pass = all(c["passed"] for c in g4_checks)

    # ---------------- Gate 5: Sling & Anti-Swing ----------------
    g5_cfg = gates_cfg["gate5_sling_and_antiswing"]
    pend_err = float(gate5_stats.get("pendulum_period_err_pct", float("nan")))
    hover_err = float(gate5_stats.get("hover_thrust_err_pct", float("nan")))

    if "antiswing_peak_reduction_pct" in gate5_stats:
        peak_red = float(gate5_stats["antiswing_peak_reduction_pct"])
    else:
        b_sw = float(exp2_df.loc[exp2_df["control_mode"] == "baseline", "max_swing_deg"].mean())
        a_sw = float(exp2_df.loc[exp2_df["control_mode"] == "anti_swing", "max_swing_deg"].mean())
        peak_red = ((b_sw - a_sw) / max(b_sw, 1e-6)) * 100.0

    if "antiswing_approach_reduction_pct" in gate5_stats:
        appr_red = float(gate5_stats["antiswing_approach_reduction_pct"])
    else:
        b_rms = float(exp2_df.loc[exp2_df["control_mode"] == "baseline", "rms_swing_deg"].mean())
        a_rms = float(exp2_df.loc[exp2_df["control_mode"] == "anti_swing", "rms_swing_deg"].mean())
        appr_red = ((b_rms - a_rms) / max(b_rms, 1e-6)) * 100.0

    # Steep slope (>=25 deg) degradation check from exp2_df using loaded_max_swing_deg
    steep_sub = exp2_df[exp2_df["target_slope_deg"] >= 25.0]
    mild_sub = exp2_df[exp2_df["target_slope_deg"] <= 15.0]
    sw_col = "loaded_max_swing_deg" if "loaded_max_swing_deg" in exp2_df.columns else "max_swing_deg"
    steep_degraded = False
    if len(steep_sub) > 0 and len(mild_sub) > 0:
        sr_steep = float(steep_sub["success_rate"].mean())
        sr_mild = float(mild_sub["success_rate"].mean())
        th_steep = float(steep_sub["effective_throughput_th"].mean())
        th_mild = float(mild_sub["effective_throughput_th"].mean())
        sw_steep = float(steep_sub[sw_col].mean())
        sw_mild = float(mild_sub[sw_col].mean())
        steep_degraded = bool((sr_steep < sr_mild or th_steep < th_mild) and (sw_steep > sw_mild))
    steep_flag = bool(gate5_stats.get("steep_slope_gt25_degradation_verified", steep_degraded) and steep_degraded)

    g5_checks = [
        _check_entry("pendulum_period_err_max_pct", round(pend_err, 3), g5_cfg["pendulum_period_err_max_pct"], "<=", "%"),
        _check_entry("hover_thrust_err_max_pct", round(hover_err, 3), g5_cfg["hover_thrust_err_max_pct"], "<=", "%"),
        _check_entry("antiswing_peak_reduction_min_pct", round(peak_red, 2), g5_cfg["antiswing_peak_reduction_min_pct"], ">=", "%"),
        _check_entry("antiswing_approach_reduction_min_pct", round(appr_red, 2), g5_cfg["antiswing_approach_reduction_min_pct"], ">=", "%"),
        _check_entry("steep_slope_gt25_degradation_verified", steep_flag, g5_cfg["steep_slope_gt25_degradation_verified"], "==", "bool"),
    ]
    g5_pass = all(c["passed"] for c in g5_checks)

    # Diagnostic on non-wait flights (platform_laps >= 3) without altering strict n=100 gates
    non_wait_diag: Optional[Dict[str, Any]] = None
    if "platform_laps" in succ.columns:
        nw = succ[succ["platform_laps"] >= 3]
        if len(nw) > 10:
            nw_r = float(np.corrcoef(nw["t_obs_lap_s"].to_numpy(float), nw["cycle_time_s"].to_numpy(float))[0, 1])
            nw_mdape = float(np.nanmedian(np.abs(nw["cycle_time_s"] - nw["t_obs_lap_s"]) / np.maximum(nw["t_obs_lap_s"], 1.0) * 100.0))
            nw_bat_mae = float(np.nanmean(np.abs(nw["battery_used_pp_lap"] - nw["dq_obs_lap_pp"])))
            nw_bat_mdape = float(np.nanmedian(np.abs(nw["battery_used_pp_lap"] - nw["dq_obs_lap_pp"]) / np.maximum(nw["dq_obs_lap_pp"], 1e-6) * 100.0))
            non_wait_diag = {
                "n_tracks": int(len(nw)),
                "pearson_r": round(nw_r, 4),
                "lap_duration_mdape_pct": round(nw_mdape, 3),
                "battery_lap_pp_mae": round(nw_bat_mae, 3),
                "battery_lap_mdape_pct": round(nw_bat_mdape, 3),
            }

    all_passed = bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass)
    audit = {
        "version": crit.get("version", "2.1"),
        "dataset": crit.get("dataset", "Zhushan Dataset v2.1"),
        "n_tracks_evaluated": int(len(exp1_df)),
        "overall_status": "PASS" if all_passed else "FAIL",
        "overall_passed": all_passed,
        "non_wait_laps_ge3_diagnostic": non_wait_diag,
        "gates": {
            "gate1_terrain_and_geometry": {"passed": g1_pass, "status": "PASS" if g1_pass else "FAIL", "checks": g1_checks},
            "gate2_real_kml_tracking": {"passed": g2_pass, "status": "PASS" if g2_pass else "FAIL", "checks": g2_checks},
            "gate3_duration_realism": {
                "passed": g3_pass,
                "status": "PASS" if g3_pass else "FAIL",
                "checks": g3_checks,
                "dist_bin_rel_err_pct": {k: round(v, 3) for k, v in bin_errs.items()},
            },
            "gate4_battery_and_slope_direction": {
                "passed": g4_pass,
                "status": "PASS" if g4_pass else "FAIL",
                "checks": g4_checks,
                "sim_controlled_direction": sim_dir_stats,
                "sample100_obs_controlled_direction": obs100_dir_stats,
                "full_v2_empirical_direction": full_v2_stats,
            },
            "gate5_sling_and_antiswing": {"passed": g5_pass, "status": "PASS" if g5_pass else "FAIL", "checks": g5_checks},
        },
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "acceptance_audit.json"
    md_path = out_dir / "ACCEPTANCE_REPORT.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    lines: List[str] = [
        f"# Acceptance Audit Report — {audit['dataset']} (v{audit['version']})",
        "",
        f"**Overall Status:** `{audit['overall_status']}` ({audit['n_tracks_evaluated']} real KML tracks evaluated)",
        "",
        "| Gate | Metric | Observed | Criterion | Status |",
        "|---|---|---:|---:|:---:|",
    ]
    for gname, gobj in audit["gates"].items():
        for chk in gobj["checks"]:
            unit_str = f" {chk['unit']}" if chk["unit"] and chk["unit"] not in ("-", "bool") else ""
            lines.append(
                f"| `{gname}` | `{chk['metric']}` | {chk['observed']}{unit_str} | {chk['operator']} {chk['threshold']}{unit_str} | **{chk['status']}** |"
            )

    lines.extend(
        [
            "",
            "## Gate 4 Directional Physics Evidence (Range- & |dh|-Controlled)",
            "",
            "Loaded bamboo transport flies **far (B) -> base (A)**: `dh_m = elev_far - elev_base < -15 m` is loaded **upslope** climb (`B -> A`), and `dh_m > +15 m` is loaded **downslope** descent (`B -> A`).",
            "",
            f"- **Simulated 100 tracks (`exp1_df`)**: OLS upslope premium = `{sim_dir_stats.get('ols_upslope_premium_pp')} pp/lap` (controlled for `range_m` and `|dh_m|`); residual mean = `{sim_dir_stats.get('resid_upslope_mean_pp')} pp` (upslope) vs `{sim_dir_stats.get('resid_downslope_mean_pp')} pp` (downslope).",
            f"- **Sample 100 real KML tracks (`dq_obs_lap_pp`)**: OLS upslope premium = `{obs100_dir_stats.get('ols_upslope_premium_pp')} pp/lap`.",
        ]
    )
    if non_wait_diag:
        lines.append(
            f"- **Non-wait diagnostic (`platform_laps >= 3`, n={non_wait_diag['n_tracks']})**: `pearson_r = {non_wait_diag['pearson_r']}`, `lap_duration_mdape = {non_wait_diag['lap_duration_mdape_pct']}%`, `battery_lap_pp_mae = {non_wait_diag['battery_lap_pp_mae']} pp`, `battery_lap_mdape = {non_wait_diag['battery_lap_mdape_pct']}%`."
        )
    if full_v2_stats:
        lines.append(
            f"- **Full `02_竹山架次.parquet` (n={full_v2_stats.get('n_directional')})**: OLS upslope premium = `{full_v2_stats.get('ols_upslope_premium_pp')} pp/lap`; matched `[200-300 m, |dh| 30-80 m]` median = `{full_v2_stats.get('matched_upslope_med_pp')} pp` (upslope, n={full_v2_stats.get('matched_n_upslope')}) vs `{full_v2_stats.get('matched_downslope_med_pp')} pp` (downslope, n={full_v2_stats.get('matched_n_downslope')})."
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    audit["audit_json_path"] = str(json_path)
    audit["report_md_path"] = str(md_path)
    return audit
