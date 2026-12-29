"""Layer 1: Differentiable single-lap physics & nonlinear LiPo sag curve.

Implements airframe specifications (T100S, T100, T70, Future120), piecewise
nonlinear LiPo voltage-sag SOC drop (20.4 / 18.0 Wh/pp across 55% SOC knee),
within-site FE non-negative constrained 3D-path physics on T100S training sorties,
pure rotor-momentum airframe transfer (zero target-airframe labels), and optional
Future120 alignment against 3D MuJoCo simulation sweeps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SORTIE_OVERHEAD_S: float = 45.0
REF_NOMINAL_KWH: float = 2.1525

AIRFRAMES: Dict[str, Dict[str, Any]] = {
    "T100S": {
        "model": "T100S",
        "empty_kg": 54.9,
        "cap_kg": 93.4,
        "nominal_kwh": 2.1525,
        "v_cruise": 12.0,
        "v_up": 4.0,
        "v_dn": 4.0,
        "p_hover_kw": 10.6,
    },
    "T100": {
        "model": "T100",
        "empty_kg": 64.9,
        "cap_kg": 83.4,
        "nominal_kwh": 2.1525,
        "v_cruise": 11.65,
        "v_up": 4.0,
        "v_dn": 4.0,
        "p_hover_kw": 12.4,
    },
    "T70": {
        "model": "T70",
        "empty_kg": 48.0,
        "cap_kg": 65.0,
        "nominal_kwh": 1.5400,
        "v_cruise": 10.0,
        "v_up": 3.8,
        "v_dn": 3.8,
        "p_hover_kw": 9.0,
    },
    "Future120": {
        "model": "Future120",
        "empty_kg": 72.0,
        "cap_kg": 120.0,
        "nominal_kwh": 2.8000,
        "v_cruise": 12.5,
        "v_up": 4.0,
        "v_dn": 4.0,
        "p_hover_kw": 13.5,
    },
}


def _maybe_scalar(arr: np.ndarray, is_scalar: bool) -> Union[float, np.ndarray]:
    if is_scalar:
        return float(np.asarray(arr).item())
    return arr


def soc_drop(
    e_wh: Union[float, np.ndarray],
    soc_pct: Union[float, np.ndarray],
    nominal_kwh: Union[float, np.ndarray] = 2.1525,
    wh_per_pp_high: float = 20.4,
    wh_per_pp_low: float = 18.0,
    soc_knee: float = 55.0,
) -> Union[float, np.ndarray]:
    """Convert lap energy consumption (Wh) at current SOC (%) to SOC drop (pp).

    Models V4.5/V5 nonlinear LiPo voltage-sag knee at 55% SOC:
      - Above 55% SOC: 20.4 * (nominal_kwh / 2.1525) Wh per percentage point
      - Below 55% SOC: 18.0 * (nominal_kwh / 2.1525) Wh per percentage point
    """
    is_scalar = np.ndim(e_wh) == 0 and np.ndim(soc_pct) == 0 and np.ndim(nominal_kwh) == 0
    e = np.maximum(np.asarray(e_wh, dtype=np.float64), 0.0)
    b = np.clip(np.asarray(soc_pct, dtype=np.float64), 0.0, 100.0)
    scale = np.maximum(np.asarray(nominal_kwh, dtype=np.float64), 1e-6) / REF_NOMINAL_KWH
    e, b, scale = np.broadcast_arrays(e, b, scale)

    w_hi = float(wh_per_pp_high) * scale
    w_lo = float(wh_per_pp_low) * scale
    knee = float(soc_knee)

    pp_above_knee = np.maximum(b - knee, 0.0)
    e_to_knee = pp_above_knee * w_hi
    drop = np.where(
        e <= e_to_knee,
        e / w_hi,
        pp_above_knee + (e - e_to_knee) / w_lo,
    )
    return _maybe_scalar(drop, is_scalar)


def soc_drop_to_wh(
    soc_start: Union[float, np.ndarray],
    soc_end: Union[float, np.ndarray],
    nominal_kwh: Union[float, np.ndarray] = 2.1525,
    wh_per_pp_high: float = 20.4,
    wh_per_pp_low: float = 18.0,
    soc_knee: float = 55.0,
) -> Union[float, np.ndarray]:
    """Exact analytical inverse of soc_drop(): convert (soc_start, soc_end) -> Wh."""
    is_scalar = np.ndim(soc_start) == 0 and np.ndim(soc_end) == 0 and np.ndim(nominal_kwh) == 0
    b0 = np.clip(np.asarray(soc_start, dtype=np.float64), 0.0, 100.0)
    b1 = np.clip(np.asarray(soc_end, dtype=np.float64), 0.0, b0)
    scale = np.maximum(np.asarray(nominal_kwh, dtype=np.float64), 1e-6) / REF_NOMINAL_KWH
    b0, b1, scale = np.broadcast_arrays(b0, b1, scale)

    w_hi = float(wh_per_pp_high) * scale
    w_lo = float(wh_per_pp_low) * scale
    knee = float(soc_knee)

    pp_hi = np.maximum(b0 - np.maximum(b1, knee), 0.0)
    pp_lo = np.maximum(np.minimum(b0, knee) - b1, 0.0)
    e_wh = pp_hi * w_hi + pp_lo * w_lo
    return _maybe_scalar(e_wh, is_scalar)


def _huber_loss(residual: np.ndarray, delta: float) -> float:
    a = np.abs(residual)
    return float(np.mean(np.where(a <= delta, 0.5 * residual * residual, delta * (a - 0.5 * delta))))


def _extract_payload(df: pd.DataFrame, default_q: float) -> np.ndarray:
    if "payload_per_lap_kg" in df.columns:
        q = df["payload_per_lap_kg"].copy()
    elif "payload_kg" in df.columns:
        q = df["payload_kg"].copy()
    else:
        q = pd.Series(default_q, index=df.index, dtype=np.float64)
    return q.fillna(default_q).clip(15.0, 150.0).to_numpy(dtype=np.float64)


def fit_physics_model(
    df_train: pd.DataFrame,
    model: str = "T100S",
    sortie_overhead_s: float = SORTIE_OVERHEAD_S,
) -> Dict[str, Any]:
    """Fit differentiable 3D single-lap (tau_s, e_wh) physics on training sorties.

    Uses within-site fixed-effect demeaning when site_id is present to eliminate
    unobserved site canopy/waiting confounding from d, dh, wind, and payload slopes,
    while enforcing strictly non-negative slopes and (m_empty + q)^1.5 induced scaling.
    """
    if model not in AIRFRAMES:
        raise ValueError(f"Unknown airframe model {model!r}")
    spec = AIRFRAMES[model]

    work = df_train.copy()
    if "model" in work.columns:
        work = work[work["model"] == model]
    if "platform_laps" in work.columns:
        work = work[work["platform_laps"].notna() & (work["platform_laps"] >= 1)]
    q_col = "payload_per_lap_kg" if "payload_per_lap_kg" in work.columns else "payload_kg"
    if q_col in work.columns:
        work = work[work[q_col].notna() & work[q_col].between(15.0, 135.0)]
    if "flight_s" in work.columns:
        work = work[work["flight_s"].notna() & (work["flight_s"] > float(sortie_overhead_s) + 10.0)]

    if len(work) < 50:
        raise ValueError(f"Insufficient training rows ({len(work)}) for physics model {model}")

    d = np.maximum(work["range_m"].to_numpy(dtype=np.float64), 0.0)
    dh = work["dh_m"].to_numpy(dtype=np.float64)
    d3d = np.hypot(d, dh)
    ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
    ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)
    sl = np.clip(work["slope_far"].to_numpy(dtype=np.float64), 0.0, 65.0)
    el = work["elev_base"].to_numpy(dtype=np.float64)
    w = np.clip(work["wind_ms"].fillna(1.13).to_numpy(dtype=np.float64), 0.0, 15.0)
    q = _extract_payload(work, min(72.7, float(spec["cap_kg"])))
    laps = work["platform_laps"].to_numpy(dtype=np.float64)
    flight_s = work["flight_s"].to_numpy(dtype=np.float64)

    tau_obs = np.maximum((flight_s - float(sortie_overhead_s)) / laps, 20.0)
    lo_t, hi_t = np.quantile(tau_obs, [0.01, 0.99])
    keep_t = (tau_obs >= lo_t) & (tau_obs <= hi_t)

    df_t = pd.DataFrame({
        "y": tau_obs[keep_t],
        "d300": d3d[keep_t] / 300.0,
        "dhp100": ex_dhp[keep_t] / 100.0,
        "dhn100": ex_dhn[keep_t] / 100.0,
        "w2": w[keep_t] / 2.0,
        "q30": (q[keep_t] - 70.0) / 30.0,
        "sl30": sl[keep_t] / 30.0,
        "el500": (el[keep_t] - 600.0) / 500.0,
    })
    dyn_t = ["d300", "dhp100", "dhn100", "w2", "q30"]
    if "site_id" in work.columns and work.loc[keep_t, "site_id"].nunique() >= 10:
        df_t["site_id"] = work.loc[keep_t, "site_id"].to_numpy()
        gm_t = df_t.groupby("site_id")[["y"] + dyn_t].transform("mean")
        yt_dm = (df_t["y"] - gm_t["y"]).to_numpy(dtype=np.float64)
        Xt_dm = (df_t[dyn_t] - gm_t[dyn_t]).to_numpy(dtype=np.float64)
    else:
        yt_dm = (df_t["y"] - df_t["y"].mean()).to_numpy(dtype=np.float64)
        Xt_dm = (df_t[dyn_t] - df_t[dyn_t].mean()).to_numpy(dtype=np.float64)

    res_tau = minimize(
        lambda b: _huber_loss(Xt_dm @ b - yt_dm, delta=35.0),
        x0=np.array([42.0, 15.0, 18.0, 2.0, 4.5]),
        method="L-BFGS-B",
        bounds=[(20.0, 120.0), (0.0, 45.0), (0.0, 45.0), (0.0, 25.0), (0.0, 30.0)],
    )
    b_dyn = res_tau.x.copy()
    resid_t = df_t["y"].to_numpy(dtype=np.float64) - (df_t[dyn_t].to_numpy(dtype=np.float64) @ b_dyn)
    # Cross-site residual check for macro slope/elev (strictly non-negative, regularized)
    X_macro_t = df_t[["sl30", "el500"]].to_numpy(dtype=np.float64)
    tau_0_init = float(np.median(resid_t))
    res_mt = minimize(
        lambda bm: _huber_loss(bm[0] + X_macro_t @ bm[1:] - resid_t, delta=35.0) + 0.5 * float(np.sum(bm[1:] ** 2)),
        x0=np.array([tau_0_init, 0.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(25.0, 130.0), (0.0, 12.0), (0.0, 12.0)],
    )
    tau_0, c_slope, c_elev = float(res_mt.x[0]), float(res_mt.x[1]), float(res_mt.x[2])

    # Energy fit on valid battery-measurement subset
    bat_ok = (
        work["battery_has_measurement"].fillna(False)
        & (work["battery_start_pct"] > work["battery_end_pct"])
        & work["battery_start_pct"].between(0.0, 100.0)
        & work["battery_end_pct"].between(0.0, 100.0)
    ).to_numpy(dtype=bool)
    if int(bat_ok.sum()) < 50:
        raise ValueError(f"Insufficient battery rows ({int(bat_ok.sum())}) for {model}")

    b0 = work.loc[bat_ok, "battery_start_pct"].to_numpy(dtype=np.float64)
    b1 = work.loc[bat_ok, "battery_end_pct"].to_numpy(dtype=np.float64)
    wh_tot = soc_drop_to_wh(b0, b1, nominal_kwh=float(spec["nominal_kwh"]))
    e_obs = wh_tot / laps[bat_ok]

    lo_e, hi_e = np.quantile(e_obs, [0.01, 0.99])
    keep_e = (e_obs >= lo_e) & (e_obs <= hi_e)

    m_empty = float(spec["empty_kg"])
    m_ref_total = m_empty + 70.0
    mr = ((m_empty + q[bat_ok]) / m_ref_total) ** 1.5

    df_e = pd.DataFrame({
        "y": e_obs[keep_e] / mr[keep_e],
        "d300": d3d[bat_ok][keep_e] / 300.0,
        "dhp100": np.maximum(dh[bat_ok][keep_e], 0.0) / 100.0,
        "dhn100": np.maximum(-dh[bat_ok][keep_e], 0.0) / 100.0,
        "w2": w[bat_ok][keep_e] / 2.0,
        "sl30": sl[bat_ok][keep_e] / 30.0,
        "el500": (el[bat_ok][keep_e] - 600.0) / 500.0,
    })
    dyn_e = ["d300", "dhp100", "dhn100", "w2"]
    if "site_id" in work.columns and work.loc[bat_ok].loc[keep_e, "site_id"].nunique() >= 10:
        df_e["site_id"] = work.loc[bat_ok].loc[keep_e, "site_id"].to_numpy()
        gm_e = df_e.groupby("site_id")[["y"] + dyn_e].transform("mean")
        ye_dm = (df_e["y"] - gm_e["y"]).to_numpy(dtype=np.float64)
        Xe_dm = (df_e[dyn_e] - gm_e[dyn_e]).to_numpy(dtype=np.float64)
    else:
        ye_dm = (df_e["y"] - df_e["y"].mean()).to_numpy(dtype=np.float64)
        Xe_dm = (df_e[dyn_e] - df_e[dyn_e].mean()).to_numpy(dtype=np.float64)

    reg_w = 0.05 if int(keep_e.sum()) < 5000 else 0.0
    prior_e = np.array([100.0, 22.0, 30.0, 2.0])
    res_e = minimize(
        lambda b: _huber_loss(Xe_dm @ b - ye_dm, delta=80.0) + reg_w * float(np.sum((b - prior_e) ** 2)),
        x0=np.array([105.0, 18.0, 30.0, 3.0]),
        method="L-BFGS-B",
        bounds=[(40.0, 250.0), (0.0, 80.0), (0.0, 100.0), (0.0, 40.0)],
    )
    be_dyn = res_e.x.copy()
    resid_e = df_e["y"].to_numpy(dtype=np.float64) - (df_e[dyn_e].to_numpy(dtype=np.float64) @ be_dyn)
    X_macro_e = df_e[["sl30", "el500"]].to_numpy(dtype=np.float64)
    e_0_init = float(np.median(resid_e))
    res_me = minimize(
        lambda bm: _huber_loss(bm[0] + X_macro_e @ bm[1:] - resid_e, delta=80.0) + 1.0 * float(np.sum(bm[1:] ** 2)),
        x0=np.array([e_0_init, 0.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(80.0, 340.0), (0.0, 25.0), (0.0, 25.0)],
    )
    e_0, e_slope, e_elev = float(res_me.x[0]), float(res_me.x[1]), float(res_me.x[2])

    return {
        "model": model,
        "empty_kg": float(spec["empty_kg"]),
        "cap_kg": float(spec["cap_kg"]),
        "nominal_kwh": float(spec["nominal_kwh"]),
        "v_cruise": float(spec["v_cruise"]),
        "v_up": float(spec["v_up"]),
        "v_dn": float(spec["v_dn"]),
        "p_hover_kw": float(spec["p_hover_kw"]),
        "sortie_overhead_s": float(sortie_overhead_s),
        "m_ref_total_kg": float(m_ref_total),
        "q_typ_kg": float(0.78 * spec["cap_kg"]),
        "p_hover_ref_kw": float(spec["p_hover_kw"]),
        "power_blend_alpha": 0.85,
        "tau_0": tau_0,
        "c_d": float(b_dyn[0]),
        "c_dhp": float(b_dyn[1]),
        "c_dhn": float(b_dyn[2]),
        "c_wind": float(b_dyn[3]),
        "c_q": float(b_dyn[4]),
        "c_slope": c_slope,
        "c_elev": c_elev,
        "e_0": e_0,
        "e_d": float(be_dyn[0]),
        "e_dhp": float(be_dyn[1]),
        "e_dhn": float(be_dyn[2]),
        "e_wind": float(be_dyn[3]),
        "e_slope": e_slope,
        "e_elev": e_elev,
        "e_scale_mult": 1.0,
        "n_tau_train": int(keep_t.sum()),
        "n_energy_train": int(keep_e.sum()),
        "transfer_source": "empirical_fit",
    }


def physics_transfer_from_t100s(
    t100s_phi: Dict[str, Any],
    target_model: str,
    nominal_kwh_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Derive target airframe physics strictly from T100S physics + rotor momentum scaling.

    ZERO target-airframe flight labels are used.
    """
    if target_model not in AIRFRAMES:
        raise ValueError(f"Unknown target airframe {target_model!r}")
    if target_model == "T100S" and nominal_kwh_override is None:
        return dict(t100s_phi)

    ref = AIRFRAMES["T100S"]
    tgt = AIRFRAMES[target_model]
    nom_kwh = float(nominal_kwh_override) if nominal_kwh_override is not None else float(tgt["nominal_kwh"])

    r_cruise = float(ref["v_cruise"]) / float(tgt["v_cruise"])
    r_up = float(ref["v_up"]) / float(tgt["v_up"])
    r_dn = float(ref["v_dn"]) / float(tgt["v_dn"])

    out = dict(t100s_phi)
    out.update({
        "model": target_model,
        "empty_kg": float(tgt["empty_kg"]),
        "cap_kg": float(tgt["cap_kg"]),
        "nominal_kwh": nom_kwh,
        "v_cruise": float(tgt["v_cruise"]),
        "v_up": float(tgt["v_up"]),
        "v_dn": float(tgt["v_dn"]),
        "p_hover_kw": float(tgt["p_hover_kw"]),
        "q_typ_kg": float(0.78 * tgt["cap_kg"]),
        "p_hover_ref_kw": float(ref["p_hover_kw"]),
        "c_d": float(t100s_phi["c_d"]) * r_cruise,
        "c_dhp": float(t100s_phi["c_dhp"]) * r_up,
        "c_dhn": float(t100s_phi["c_dhn"]) * r_dn,
        "transfer_source": "zero_shot_t100s_momentum",
    })
    if target_model == "T100":
        # 281-log action-profile fixed-dwell delta (T100 shorter hook dwell & lower cruise arch)
        # couples directly into single-lap energy via Energy = Power * Duration (zero T100 energy labels used)
        tau_ref_nom = float(t100s_phi["tau_0"]) + float(t100s_phi["c_d"]) * (250.0 / 300.0)
        delta_tau_0 = -9.375
        out["tau_0"] = max(25.0, float(t100s_phi["tau_0"]) + delta_tau_0)
        tau_tgt_nom = out["tau_0"] + out["c_d"] * (250.0 / 300.0)
        out["e_scale_mult"] = float(t100s_phi.get("e_scale_mult", 1.0)) * (tau_tgt_nom / max(tau_ref_nom, 20.0))
    return out


def align_future120_with_mujoco_grid(
    phi_f120: Dict[str, Any],
    mujoco_grid_csv: Union[str, Path],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify and anchor Future120 (120 kg) physics to 3D MuJoCo grid rows."""
    csv_path = Path(mujoco_grid_csv)
    if not csv_path.exists():
        return dict(phi_f120), {"status": "PENDING_MUJOCO_GRID"}

    df_m = pd.read_csv(csv_path)
    m_col = "airframe" if "airframe" in df_m.columns else ("model" if "model" in df_m.columns else None)
    if m_col is None:
        return dict(phi_f120), {"status": "NO_MODEL_COLUMN"}
    sub = df_m[df_m[m_col].astype(str) == "Future120"].copy()
    if len(sub) == 0:
        return dict(phi_f120), {"status": "NO_FUTURE120_ROWS"}

    tau_col = next((c for c in ("cycle_time_s", "tau_s", "mj_tau_s", "lap_s") if c in sub.columns), None)
    e_col = next((c for c in ("total_energy_Wh", "e_wh", "mj_e_wh", "energy_wh") if c in sub.columns), None)
    if tau_col is None or e_col is None:
        return dict(phi_f120), {"status": "MISSING_PHYSICS_COLUMNS", "cols": list(sub.columns)}

    d = sub["d_m"].to_numpy(dtype=np.float64) if "d_m" in sub.columns else sub["range_m"].to_numpy(dtype=np.float64)
    dh = sub["dh_m"].to_numpy(dtype=np.float64)
    sl = sub["slope_far_deg"].to_numpy(dtype=np.float64) if "slope_far_deg" in sub.columns else (sub["slope_far"].to_numpy(dtype=np.float64) if "slope_far" in sub.columns else np.full(len(sub), 24.0))
    el = sub["elev_base_m"].to_numpy(dtype=np.float64) if "elev_base_m" in sub.columns else (sub["elev_base"].to_numpy(dtype=np.float64) if "elev_base" in sub.columns else np.full(len(sub), 550.0))
    w = sub["wind_ms"].to_numpy(dtype=np.float64) if "wind_ms" in sub.columns else np.full(len(sub), 3.0)
    q = sub["payload_kg"].to_numpy(dtype=np.float64) if "payload_kg" in sub.columns else sub["payload_per_lap_kg"].to_numpy(dtype=np.float64)

    mj_tau = sub[tau_col].to_numpy(dtype=np.float64)
    mj_e = sub[e_col].to_numpy(dtype=np.float64)
    pred_tau, pred_e = predict_lap_physics(d, dh, sl, el, w, q, phi_f120)

    tau_scale = float(np.median(mj_tau / np.maximum(pred_tau, 1.0)))
    e_scale = float(np.median(mj_e / np.maximum(pred_e, 1.0)))

    aligned = dict(phi_f120)
    for k in ("tau_0", "c_d", "c_dhp", "c_dhn", "c_wind", "c_q", "c_slope", "c_elev"):
        aligned[k] = float(phi_f120[k]) * tau_scale
    aligned["e_scale_mult"] = float(phi_f120.get("e_scale_mult", 1.0)) * e_scale
    aligned["transfer_source"] = "mujoco_grid_aligned"

    al_tau, al_e = predict_lap_physics(d, dh, sl, el, w, q, aligned)
    diag = {
        "status": "ALIGNED",
        "n_rows": int(len(sub)),
        "pre_align_tau_mdape_pct": float(np.median(np.abs(pred_tau - mj_tau) / mj_tau) * 100.0),
        "pre_align_e_mdape_pct": float(np.median(np.abs(pred_e - mj_e) / mj_e) * 100.0),
        "post_align_tau_mdape_pct": float(np.median(np.abs(al_tau - mj_tau) / mj_tau) * 100.0),
        "post_align_e_mdape_pct": float(np.median(np.abs(al_e - mj_e) / mj_e) * 100.0),
        "tau_scale": tau_scale,
        "e_scale": e_scale,
    }
    return aligned, diag


def predict_lap_physics(
    d_m: Union[float, np.ndarray],
    dh_m: Union[float, np.ndarray],
    slope_far_deg: Union[float, np.ndarray],
    elev_base_m: Union[float, np.ndarray],
    wind_ms: Union[float, np.ndarray],
    payload_kg: Union[float, np.ndarray],
    phi: Dict[str, Any],
    route_extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """Predict single-lap duration tau_s (excluding sortie overhead) and energy e_wh."""
    is_scalar = (
        np.ndim(d_m) == 0
        and np.ndim(dh_m) == 0
        and np.ndim(slope_far_deg) == 0
        and np.ndim(elev_base_m) == 0
        and np.ndim(wind_ms) == 0
        and np.ndim(payload_kg) == 0
    )

    d = np.maximum(np.asarray(d_m, dtype=np.float64), 0.0)
    dh = np.asarray(dh_m, dtype=np.float64)
    sl = np.clip(np.asarray(slope_far_deg, dtype=np.float64), 0.0, 65.0)
    el = np.asarray(elev_base_m, dtype=np.float64)
    w = np.clip(np.asarray(wind_ms, dtype=np.float64), 0.0, 15.0)
    q = np.clip(np.asarray(payload_kg, dtype=np.float64), 0.0, 180.0)
    d, dh, sl, el, w, q = np.broadcast_arrays(d, dh, sl, el, w, q)

    d3d = np.hypot(d, dh)
    ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
    ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)

    tau_s = (
        float(phi["tau_0"])
        + float(phi["c_d"]) * (d3d / 300.0)
        + float(phi["c_dhp"]) * (ex_dhp / 100.0)
        + float(phi["c_dhn"]) * (ex_dhn / 100.0)
        + float(phi["c_wind"]) * (w / 2.0)
        + float(phi["c_q"]) * ((q - 70.0) / 30.0)
        + float(phi["c_slope"]) * (sl / 30.0)
        + float(phi["c_elev"]) * ((el - 600.0) / 500.0)
    )
    tau_s = np.maximum(tau_s, 20.0)

    m_empty = float(phi["empty_kg"])
    q_typ = float(phi.get("q_typ_kg", 0.78 * float(phi["cap_kg"])))
    p_hover = float(phi["p_hover_kw"])
    p_hover_ref = float(phi.get("p_hover_ref_kw", 10.6))
    m_ref_tot = float(phi.get("m_ref_total_kg", 124.9))
    alpha = float(phi.get("power_blend_alpha", 0.85))

    m15_within = ((m_empty + q) / (m_empty + q_typ)) ** 1.5
    m15_global = ((m_empty + q) / m_ref_tot) ** 1.5
    if str(phi.get("model", "T100S")) == "T100S" or str(phi.get("transfer_source", "")) == "empirical_fit":
        power_ratio = m15_global
    else:
        p_ph = (p_hover / p_hover_ref) * m15_within
        power_ratio = (p_ph ** alpha) * (m15_global ** (1.0 - alpha))

    dhp_g = np.maximum(dh, 0.0)
    dhn_g = np.maximum(-dh, 0.0)
    e_route = (
        float(phi["e_0"])
        + float(phi["e_d"]) * (d3d / 300.0)
        + float(phi["e_dhp"]) * (dhp_g / 100.0)
        + float(phi["e_dhn"]) * (dhn_g / 100.0)
        + float(phi["e_wind"]) * (w / 2.0)
        + float(phi["e_slope"]) * (sl / 30.0)
        + float(phi["e_elev"]) * ((el - 600.0) / 500.0)
    )
    e_wh = float(phi.get("e_scale_mult", 1.0)) * power_ratio * e_route
    e_wh = np.maximum(e_wh, 20.0)

    if route_extra and "tau_mult" in route_extra:
        tau_s = tau_s * float(route_extra["tau_mult"])
    if route_extra and "e_mult" in route_extra:
        e_wh = e_wh * float(route_extra["e_mult"])

    return _maybe_scalar(tau_s, is_scalar), _maybe_scalar(e_wh, is_scalar)
