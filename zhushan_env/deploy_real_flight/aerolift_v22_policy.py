"""AeroLift-Foundation-RL v2.2 Standalone Production Policy (Pure NumPy).

Inherits BasePilotPolicy from zhushan_env.policy_api with zero PyTorch or GPU dependency.
Deployable standalone alongside aerolift_v22_final_ensemble.npz (< 300 KB).

Key Architecture Components:
  1. 18D Buckingham-Pi Dimensionless Observation (13D Exp3 physics state +
     [wind_to_vcruise_ratio, gust_ratio, alpha_power_ema, delta_dwell_norm_ema,
      soc_cvar99_margin_norm]).
  2. 4D Tactical Action Space (plan_next_lap):
     - a0: continue_prob (continue vs safe battery swap)
     - a1: payload_ratio in [0.45, 1.00]
     - a2: speed_mult in [0.55, 1.25]
     - a3: h_margin_m in [14.5, 28.0]
  3. 3-Seed Ensemble Pure-NumPy Actor (seeds [42, 102, 202]) trained with
     Mead et al. (ICML 2025) Return-Capping CVaR-95 Policy Gradient.
  4. RAPTOR / Neural-Fly Dual-Channel Online Adaptation after Lap 1:
     - Power & effective battery SoH channel (alpha_power_ema, inv_soh_ema)
     - Ground-crew dwell shift channel (delta_dwell_s_ema)
  5. Formal 4-Invariant Real-Flight Safety Shield (enable_shield=True/False):
     - Invariant 1: Conformal CVaR-99 SOC-RTH Shield (configurable soc_rth_floor_pct:
       15.0% benchmark / 22.0% initial real-drone trial mode) with auto-load-shedding.
     - Invariant 2: CHM Canopy + Swing-Envelope Clearance Barrier (14.5..28.0 m).
     - Invariant 3: Wind-Adaptive Speed Envelope (prevents >25-28 deg pendulum whip).
     - Invariant 4: Pre-Flight Go/No-Go Advisory (select_start_pad).
  6. 20 Hz Mocap-Free Closed-Loop Gust & Swing Controller (step_control):
     - CompactRL-8 inspired (zero noisy finite-difference swing-rate) +
       TU Delft ACCBR bounded velocity-residual & anti-swing gain boost.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
if str(SIM_ROOT / "v5_irl") not in sys.path:
    sys.path.insert(0, str(SIM_ROOT / "v5_irl"))

from v5_irl import physics_layer as pl
from v5_irl.mujoco_v5.airframes_v5 import V5_ACTION_PROFILES
from zhushan_env.policy_api import BasePilotPolicy

V5_RESULTS_PATH = SIM_ROOT / "v5_irl" / "v5_results.json"
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "aerolift_v22_final_ensemble.npz"

# Economic constants matching zhushan_env.env_gym
REV_YUAN_PER_TON: float = 280.0
W_TIME_YUAN_H: float = 200.0
C_ELEC_YUAN_KWH: float = 1.0
C_SWAP_YUAN: float = 18.66
TAU_SWAP_S: float = 150.0
LOW_SOC_THRESHOLD_PCT: float = 10.0

DEFAULT_EMP_DWELL: Dict[str, float] = {
    "hook_first_s": 12.1,
    "hook_repeat_s": 13.2,
    "release_s": 3.85,
}

# Datasheet specifications for target & unseen airframes (zero training exposure for non-T100)
AIRFRAME_DATASHEETS: Dict[str, Dict[str, float]] = {
    "T70": {
        "empty_kg": 48.0, "cap_kg": 65.0, "nominal_kwh": 1.54,
        "v_cruise": 10.0, "v_up": 3.8, "v_dn": 3.8, "p_hover_kw": 9.0,
    },
    "T100": {
        "empty_kg": 64.9, "cap_kg": 83.4, "nominal_kwh": 2.1525,
        "v_cruise": 11.65, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 12.4,
    },
    "T100S": {
        "empty_kg": 54.9, "cap_kg": 93.4, "nominal_kwh": 2.1525,
        "v_cruise": 12.0, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 10.6,
    },
    "Future120": {
        "empty_kg": 72.0, "cap_kg": 120.0, "nominal_kwh": 2.80,
        "v_cruise": 12.5, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 13.5,
    },
    "FC200": {
        "empty_kg": 85.0, "cap_kg": 140.0, "nominal_kwh": 3.80,
        "v_cruise": 12.0, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 17.2,
    },
}

OBS_DIM_V22: int = 18
ACT_DIM_V22: int = 4

_T100_PHI_CACHE: Optional[Dict[str, Any]] = None


def _sigmoid(x: Union[float, np.ndarray]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -20.0, 20.0)))


def load_t100_anchor_phi(v5_results_path: Path = V5_RESULTS_PATH) -> Dict[str, Any]:
    """Load T100 physics anchor strictly from calibrated v5_results.json."""
    global _T100_PHI_CACHE
    if _T100_PHI_CACHE is not None:
        return dict(_T100_PHI_CACHE)
    data = json.loads(Path(v5_results_path).read_text(encoding="utf-8"))
    phi_t100 = dict(data["phi_models"]["T100"])
    _T100_PHI_CACHE = phi_t100
    return dict(phi_t100)


def transfer_phi_from_t100_anchor(
    phi_t100: Dict[str, Any],
    spec: Dict[str, float],
    airframe_name: str,
) -> Dict[str, Any]:
    """Zero-shot Buckingham-Pi physics transfer from T100 anchor to any airframe datasheet."""
    phi = dict(phi_t100)
    v_ref = float(phi_t100["v_cruise"])
    vu_ref = float(phi_t100["v_up"])
    vd_ref = float(phi_t100["v_dn"])
    phi.update({
        "model": str(airframe_name),
        "empty_kg": float(spec["empty_kg"]),
        "cap_kg": float(spec["cap_kg"]),
        "nominal_kwh": float(spec["nominal_kwh"]),
        "v_cruise": float(spec["v_cruise"]),
        "v_up": float(spec.get("v_up", 4.0)),
        "v_dn": float(spec.get("v_dn", 4.0)),
        "p_hover_kw": float(spec["p_hover_kw"]),
        "q_typ_kg": 0.78 * float(spec["cap_kg"]),
        "c_d": float(phi_t100["c_d"]) * (v_ref / max(float(spec["v_cruise"]), 2.0)),
        "c_dhp": float(phi_t100["c_dhp"]) * (vu_ref / max(float(spec.get("v_up", 4.0)), 1.0)),
        "c_dhn": float(phi_t100["c_dhn"]) * (vd_ref / max(float(spec.get("v_dn", 4.0)), 1.0)),
        "transfer_source": "zero_shot_t100_anchor",
    })
    return phi


def aero_speed_multipliers(
    d_m: float,
    tau_base_s: float,
    q_kg: float,
    speed_mult: float,
    v_nom: float,
    m_empty: float,
    cap_kg: float,
) -> Tuple[float, float]:
    """Aerodynamic cruise-speed time and energy multipliers."""
    sm = float(max(speed_mult, 0.35))
    f_raw = (2.0 * d_m / max(v_nom, 1.0)) / max(float(tau_base_s), 20.0)
    f_ct = float(np.clip(0.7732 * f_raw, 0.05, 0.85))
    f_ce = float(np.clip(1.0945 * f_raw, 0.05, 0.85))
    tau_mult = (1.0656 + 0.3817 * (f_raw - 0.50)) * ((1.0 - f_ct) + f_ct / sm)

    q_ref = 0.78 * float(cap_kg)
    w_empty = 0.6518
    r_mass_ref = (1.0 - w_empty) + w_empty * (m_empty / max(m_empty + q_ref, 1.0)) ** 1.5
    r_mass = ((1.0 - w_empty) + w_empty * (m_empty / max(m_empty + float(q_kg), 1.0)) ** 1.5) / max(r_mass_ref, 1e-6)

    k_drag = 0.065
    cruise_e_factor = (1.0 - k_drag) / sm + k_drag * (sm ** 2)
    e_mult = (1.0699 + 0.3103 * (f_raw - 0.50)) * r_mass * ((1.0 - f_ce) + f_ce * cruise_e_factor)
    return float(max(tau_mult, 0.5)), float(max(e_mult, 0.5))


def dwell_hover_powers_kw(empty_kg: float, cap_kg: float, p_hover_kw: float) -> Tuple[float, float]:
    """Hover power during hook and release dwells (kW)."""
    q_typ = 0.78 * cap_kg
    ratio_mass = ((empty_kg / 54.9) / ((empty_kg + q_typ) / (54.9 + 72.85))) ** 1.5
    p_hook = float(max(2.5, 6.00 * (p_hover_kw / 10.6) * ratio_mass))
    return p_hook, 1.20 * p_hook


def predict_lap_full(
    d_m: float,
    dh_m: float,
    slope_deg: float,
    elev_m: float,
    wind_ms: float,
    q_kg: float,
    speed_mult: float,
    phi: Dict[str, Any],
    lap_idx_next: int = 1,
    emp_dwell: Optional[Dict[str, float]] = None,
    base_ap_name: str = "T100",
    h_margin_m: float = 14.5,
) -> Tuple[float, float]:
    """Predict full lap duration (s) and energy (Wh) including dwell & clearance climb overhead."""
    tau_base, e_base = pl.predict_lap_physics(d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, phi)
    tau_m, e_m = aero_speed_multipliers(
        d_m, float(tau_base), q_kg, speed_mult,
        float(phi["v_cruise"]), float(phi["empty_kg"]), float(phi["cap_kg"]),
    )
    tau_s = float(tau_base) * tau_m
    e_wh = float(e_base) * e_m

    dw = emp_dwell or DEFAULT_EMP_DWELL
    v5_ap = V5_ACTION_PROFILES.get(base_ap_name, V5_ACTION_PROFILES["T100"])
    act_hook = float(dw["hook_first_s"] if lap_idx_next <= 1 else dw["hook_repeat_s"])
    bas_hook = float(v5_ap["hook_first_s"] if lap_idx_next <= 1 else v5_ap["hook_repeat_s"])
    d_hook = act_hook - bas_hook
    d_rel = float(dw["release_s"]) - float(v5_ap["release_s"])
    p_hk, p_rl = dwell_hover_powers_kw(float(phi["empty_kg"]), float(phi["cap_kg"]), float(phi["p_hover_kw"]))
    if abs(d_hook) > 1e-6 or abs(d_rel) > 1e-6:
        tau_s = float(max(20.0, tau_s + d_hook + d_rel))
        e_wh = float(max(20.0, e_wh + (p_hk * d_hook + p_rl * d_rel) * (1000.0 / 3600.0)))

    # Account for additional climb/descent margin above nominal 14.5 m
    dh_extra = max(0.0, float(h_margin_m) - 14.5)
    if dh_extra > 0.1:
        dt_climb = 2.0 * dh_extra / max(float(phi.get("v_up", 4.0)), 2.0)
        tau_s += dt_climb
        e_wh += (float(phi["p_hover_kw"]) * 1.05 * dt_climb) * (1000.0 / 3600.0)
    return float(tau_s), float(e_wh)


def compute_cvar99_dsoc(
    soc_pct: float,
    d_m: float,
    dh_m: float,
    slope_deg: float,
    elev_m: float,
    wind_ms: float,
    gust_amp_ms: float,
    q_kg: float,
    speed_mult: float,
    h_margin_m: float,
    phi_est: Dict[str, Any],
    nom_kwh: float,
    lap_idx: int,
    alpha_power_ema: float,
    inv_soh_ema: float,
    delta_dwell_s_ema: float,
    epistemic_std: float = 0.0,
) -> Tuple[float, float, float]:
    """Compute Conformal CVaR-99 worst-case SOC drop (%) for a candidate next lap.

    Incorporates:
      - Online RAPTOR/Neural-Fly power & battery-SoH calibration (alpha_power_ema, inv_soh_ema)
      - Online ground-crew dwell shift (delta_dwell_s_ema)
      - Conformal tail uncertainty for wind gust variance, +-15% weighing error,
        +20 s dwell tail, and ensemble epistemic disagreement.

    Returns:
        (dsoc_cvar99_pct, t_pred_adapted_s, e_pred_adapted_wh)
    """
    t_base, e_base = predict_lap_full(
        d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, speed_mult,
        phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_margin_m,
    )
    p_hk, _ = dwell_hover_powers_kw(
        float(phi_est["empty_kg"]), float(phi_est["cap_kg"]), float(phi_est["p_hover_kw"])
    )
    extra_dwell = max(0.0, float(delta_dwell_s_ema))
    t_adapt = float(t_base + extra_dwell)
    e_dwell_extra = p_hk * extra_dwell * (1000.0 / 3600.0)
    e_adapt = float(e_base * float(alpha_power_ema) + e_dwell_extra)

    # +20 s dwell tail hover energy (wider before Lap 1 calibration, tighter after)
    tail_dwell_s = 14.0 if lap_idx == 0 else 9.0
    e_dwell_tail = p_hk * tail_dwell_s * (1000.0 / 3600.0)

    # Conformal multiplicative uncertainty factor (weighing +-15% + wind/gust + epistemic)
    if lap_idx == 0:
        cvar_mult = 1.12 + 0.014 * max(0.0, wind_ms) + 0.025 * max(0.0, gust_amp_ms)
    else:
        # After Lap 1, alpha_power_ema already captures steady wind power; retain gust/epistemic tail
        cvar_mult = (
            1.055
            + 0.004 * max(0.0, wind_ms)
            + 0.018 * max(0.0, gust_amp_ms)
            + 0.020 * min(float(epistemic_std), 1.5)
        )
        # Extra LiPo voltage-sag knee margin under compound degradation/overload
        if soc_pct < 42.0 and (alpha_power_ema * inv_soh_ema) > 1.22:
            cvar_mult += 0.035

    eff_kwh = float(nom_kwh) / max(float(inv_soh_ema), 0.85)
    e_cvar99 = e_adapt * cvar_mult + e_dwell_tail
    dsoc_cvar99 = float(pl.soc_drop(e_cvar99, soc_pct, nominal_kwh=eff_kwh))
    return dsoc_cvar99, t_adapt, e_adapt


def pack_buckingham_pi_obs18(
    soc_pct: float,
    lap_idx: int,
    max_laps: int,
    d_m: float,
    dh_m: float,
    slope_deg: float,
    elev_m: float,
    wind_ms: float,
    gust_amp_ms: float,
    spec: Dict[str, float],
    phi_est: Dict[str, Any],
    sky_occlusion_frac: float = 0.20,
    rc_margin_db: float = 15.0,
    alpha_power_ema: float = 1.0,
    inv_soh_ema: float = 1.0,
    delta_dwell_s_ema: float = 0.0,
    soc_rth_floor_pct: float = 15.0,
    epistemic_std: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Build 18D Buckingham-Pi dimensionless observation vector."""
    cap_kg = float(spec["cap_kg"])
    empty_kg = float(spec["empty_kg"])
    nom_kwh = float(spec["nominal_kwh"])
    v_nom = float(spec["v_cruise"])
    eff_kwh = nom_kwh / max(float(inv_soh_ema), 0.85)

    # Nominal full-load and shed-load next-lap energy predictions (wind-safe speed)
    sm_ref = max(0.58, 1.18 - 0.065 * max(0.0, wind_ms - 4.0))
    hm_ref = float(np.clip(14.5 + 1.15 * max(0.0, wind_ms - 4.0), 14.5, 28.0))
    _, e_full = predict_lap_full(
        d_m, dh_m, slope_deg, elev_m, wind_ms,
        q_kg=0.98 * cap_kg, speed_mult=sm_ref, phi=phi_est, lap_idx_next=lap_idx + 1, h_margin_m=hm_ref,
    )
    _, e_shed = predict_lap_full(
        d_m, dh_m, slope_deg, elev_m, wind_ms,
        q_kg=0.50 * cap_kg, speed_mult=sm_ref, phi=phi_est, lap_idx_next=lap_idx + 1, h_margin_m=hm_ref,
    )
    p_hk, _ = dwell_hover_powers_kw(empty_kg, cap_kg, float(spec["p_hover_kw"]))
    e_dw = p_hk * max(0.0, float(delta_dwell_s_ema)) * (1000.0 / 3600.0)
    e_full_ad = e_full * float(alpha_power_ema) + e_dw
    e_shed_ad = e_shed * float(alpha_power_ema) + e_dw

    dsoc_full = float(pl.soc_drop(e_full_ad, soc_pct, nominal_kwh=eff_kwh))
    dsoc_shed = float(pl.soc_drop(e_shed_ad, soc_pct, nominal_kwh=eff_kwh))
    dsoc_cvar99_full, _, _ = compute_cvar99_dsoc(
        soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
        wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=0.98 * cap_kg,
        speed_mult=sm_ref, h_margin_m=hm_ref, phi_est=phi_est, nom_kwh=nom_kwh,
        lap_idx=lap_idx, alpha_power_ema=alpha_power_ema, inv_soh_ema=inv_soh_ema,
        delta_dwell_s_ema=delta_dwell_s_ema, epistemic_std=epistemic_std,
    )

    est_lap_soc_drop_frac = float(np.clip(dsoc_full / max(soc_pct, 1.0), 0.0, 2.5))
    est_shed_soc_drop_frac = float(np.clip(dsoc_shed / max(soc_pct, 1.0), 0.0, 2.5))
    rem_safe_laps = float(np.clip((soc_pct - soc_rth_floor_pct) / max(dsoc_full, 1.0), -1.0, 8.0))
    laps_left_cap = float(np.clip((max_laps - lap_idx) / max(float(max_laps), 1.0), 0.0, 1.0))
    payload_cap_ratio = float(cap_kg / max(empty_kg + cap_kg, 1.0))

    # 5 critical real-flight / literature features
    wind_to_vcruise_ratio = float(np.clip(wind_ms / max(v_nom, 2.0), 0.0, 1.8))
    gust_ratio = float(np.clip(gust_amp_ms / max(wind_ms, 2.0), 0.0, 1.5))
    alpha_eff_feat = float(np.clip(alpha_power_ema * inv_soh_ema, 0.70, 1.85))
    delta_dwell_norm_ema = float(np.clip(delta_dwell_s_ema / 45.0, -0.5, 2.0))
    soc_cvar99_margin_norm = float(np.clip((soc_pct - dsoc_cvar99_full - soc_rth_floor_pct) / 40.0, -1.5, 2.0))

    obs18 = np.array([
        # Exp3 13D dimensionless physics state
        float(np.clip(soc_pct / 100.0, 0.0, 1.0)),
        float(np.clip((soc_pct - soc_rth_floor_pct) / max(100.0 - soc_rth_floor_pct, 10.0), -0.5, 1.0)),
        est_lap_soc_drop_frac,
        est_shed_soc_drop_frac,
        rem_safe_laps / 8.0,
        laps_left_cap,
        payload_cap_ratio,
        float(np.clip(d_m / 600.0, 0.0, 2.0)),
        float(np.clip(dh_m / 200.0, -1.5, 1.5)),
        float(np.clip(slope_deg / 45.0, 0.0, 1.5)),
        float(np.clip(wind_ms / 10.0, 0.0, 1.5)),
        float(np.clip(sky_occlusion_frac, 0.0, 1.0)),
        float(np.clip((rc_margin_db + 10.0) / 40.0, 0.0, 1.0)),
        # 5 AeroLift v2.2 real-flight features
        wind_to_vcruise_ratio,
        gust_ratio,
        alpha_eff_feat,
        delta_dwell_norm_ema,
        soc_cvar99_margin_norm,
    ], dtype=np.float32)

    aux = {
        "dsoc_full": dsoc_full,
        "dsoc_shed": dsoc_shed,
        "dsoc_cvar99_full": dsoc_cvar99_full,
        "soc_cvar99_margin_norm": soc_cvar99_margin_norm,
    }
    return obs18, aux


def decode_v22_action(z: np.ndarray, cap_kg: float, v_nom: float) -> Tuple[bool, float, float, float, float]:
    """Decode 4D pre-activation vector z -> (cont, payload_ratio, q_kg, speed_mult, h_margin_m)."""
    cont = float(math.tanh(float(z[0]))) >= 0.0
    pay_sig = float(_sigmoid(float(z[1])))
    spd_sig = float(_sigmoid(float(z[2])))
    h_sig = float(_sigmoid(float(z[3])))
    payload_ratio = 0.45 + 0.55 * pay_sig
    q_kg = float(payload_ratio * cap_kg)
    speed_mult = 0.55 + 0.70 * spd_sig
    h_margin_m = 14.5 + 13.5 * h_sig
    return cont, float(payload_ratio), q_kg, float(speed_mult), float(h_margin_m)


class _PureNumpyActor:
    """Minimal pure-NumPy 2-hidden-layer Tanh actor for standalone inference."""

    def __init__(
        self,
        W1: np.ndarray,
        b1: np.ndarray,
        W2: np.ndarray,
        b2: np.ndarray,
        W3: np.ndarray,
        b3: np.ndarray,
    ) -> None:
        self.W1 = np.asarray(W1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.W2 = np.asarray(W2, dtype=np.float64)
        self.b2 = np.asarray(b2, dtype=np.float64)
        self.W3 = np.asarray(W3, dtype=np.float64)
        self.b3 = np.asarray(b3, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        a1 = np.tanh(x64 @ self.W1 + self.b1)
        a2 = np.tanh(a1 @ self.W2 + self.b2)
        return a2 @ self.W3 + self.b3


class AeroLiftV22Policy(BasePilotPolicy):
    """Final Production AeroLift-Foundation-RL v2.2 Policy.

    Args:
        weights_path: Path to 3-seed ensemble .npz weights file.
        enable_shield: Enable/disable the 4-Invariant Real-Flight Safety Shield (for clean ablation).
        enable_ctrl_20hz: Enable/disable 20 Hz mocap-free gust & anti-swing residual controller.
        soc_rth_floor_pct: Configurable Conformal CVaR-99 SOC-RTH floor (15.0% benchmark / 22.0% initial field trial).
        allow_extreme_wind_override: If True, bypasses Invariant #4 NO_FLY at wind > 10.5 m/s for envelope stress tests.
        has_4g_or_relay: Whether 4G cellular or relay backup is active (for Invariant #4 RC margin check).
        name: Optional custom policy name for benchmark reporting.
    """

    name: str = "AeroLift_v2.2_Final"

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        enable_shield: bool = True,
        enable_ctrl_20hz: bool = True,
        soc_rth_floor_pct: float = 15.0,
        allow_extreme_wind_override: bool = False,
        has_4g_or_relay: bool = True,
        name: Optional[str] = None,
    ) -> None:
        wpath = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        self.weights_path = wpath
        self.enable_shield = bool(enable_shield)
        self.enable_ctrl_20hz = bool(enable_ctrl_20hz)
        self.soc_rth_floor_pct = float(soc_rth_floor_pct)
        self.allow_extreme_wind_override = bool(allow_extreme_wind_override)
        self.has_4g_or_relay = bool(has_4g_or_relay)
        if name is not None:
            self.name = str(name)
        elif not self.enable_shield:
            self.name = "AeroLift_v2.2_PureRL"

        self.actors: List[_PureNumpyActor] = []
        self.seeds: List[int] = []
        self._load_ensemble(wpath)

        self._phi_t100 = load_t100_anchor_phi()
        self._phi_cache: Dict[str, Dict[str, Any]] = {}

        # RAPTOR / Neural-Fly dual-channel online adaptation state
        self.alpha_power_ema: float = 1.0
        self.inv_soh_ema: float = 1.0
        self.delta_dwell_s_ema: float = 0.0
        self._last_pred_e_wh: Optional[float] = None
        self._last_pred_t_s: Optional[float] = None
        self._last_soc_pct: Optional[float] = None
        self._last_nom_kwh: Optional[float] = None
        self._site_wind_ms: float = 3.5

        # Diagnostics counters
        self.shield_soc_overrides: int = 0
        self.shield_payload_sheds: int = 0
        self.shield_speed_caps: int = 0
        self.shield_h_margin_lifts: int = 0
        self.shield_no_fly_flags: int = 0

    def _load_ensemble(self, wpath: Path) -> None:
        data = np.load(wpath, allow_pickle=False)
        n_members = int(data["n_members"])
        self.seeds = [int(s) for s in data["seeds"].tolist()]
        self.actors = []
        for k in range(n_members):
            self.actors.append(
                _PureNumpyActor(
                    W1=data[f"m{k}_W1"], b1=data[f"m{k}_b1"],
                    W2=data[f"m{k}_W2"], b2=data[f"m{k}_b2"],
                    W3=data[f"m{k}_W3"], b3=data[f"m{k}_b3"],
                )
            )

    def _get_spec_and_phi(self, airframe: str, lap_obs: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
        base = AIRFRAME_DATASHEETS.get(airframe, AIRFRAME_DATASHEETS["T100"])
        spec = {
            "empty_kg": float(lap_obs.get("empty_kg", base["empty_kg"])),
            "cap_kg": float(lap_obs.get("cap_kg", base["cap_kg"])),
            "nominal_kwh": float(lap_obs.get("nominal_kwh", base["nominal_kwh"])),
            "v_cruise": float(lap_obs.get("v_cruise", base["v_cruise"])),
            "v_up": float(lap_obs.get("v_up", base["v_up"])),
            "v_dn": float(lap_obs.get("v_dn", base["v_dn"])),
            "p_hover_kw": float(lap_obs.get("p_hover_kw", base["p_hover_kw"])),
        }
        cache_key = f"{airframe}_{spec['cap_kg']:.1f}_{spec['nominal_kwh']:.3f}"
        if cache_key not in self._phi_cache:
            self._phi_cache[cache_key] = transfer_phi_from_t100_anchor(self._phi_t100, spec, airframe)
        return spec, self._phi_cache[cache_key]

    def reset(self, site_info: Optional[Dict[str, Any]] = None) -> None:
        """Reset online RAPTOR/Neural-Fly estimators for a new sortie."""
        self.alpha_power_ema = 1.0
        self.inv_soh_ema = 1.0
        self.delta_dwell_s_ema = 0.0
        self._last_pred_e_wh = None
        self._last_pred_t_s = None
        self._last_soc_pct = None
        self._last_nom_kwh = None
        self._site_wind_ms = float((site_info or {}).get("wind_ms", 3.5))

    def select_start_pad(self, site_info: Dict[str, Any]) -> Dict[str, Any]:
        """Tier-1 hook with Invariant #4 Pre-Flight Go/No-Go Advisory."""
        pad_a = site_info.get("pad_a_xy")
        if pad_a is None:
            pad_a_full = site_info.get("pad_A", (0.0, 0.0, 0.0))
            pad_a = (float(pad_a_full[0]), float(pad_a_full[1]))
        else:
            pad_a = (float(pad_a[0]), float(pad_a[1]))

        wind_ms = float(site_info.get("wind_ms", self._site_wind_ms))
        rc_margin_db = float(site_info.get("rc_link_margin_db", 15.0))
        has_backup = bool(site_info.get("has_4g_or_relay", self.has_4g_or_relay))

        use_uav = True
        advisory = "GO"
        reason = "within_flight_envelope"

        if self.enable_shield:
            if wind_ms > 10.5 and not self.allow_extreme_wind_override:
                use_uav = False
                advisory = "NO_FLY"
                reason = f"wind_ms={wind_ms:.1f}_exceeds_10.5ms_envelope"
                self.shield_no_fly_flags += 1
            elif rc_margin_db < 3.0 and not has_backup:
                use_uav = False
                advisory = "NO_FLY"
                reason = f"rc_margin_db={rc_margin_db:.1f}_below_3dB_without_4g_relay"
                self.shield_no_fly_flags += 1

        return {
            "pad_a_xy": pad_a,
            "use_uav": use_uav,
            "advisory": advisory,
            "reason": reason,
        }

    def _update_online_adaptation(self, lap_obs: Dict[str, Any], lap_idx: int) -> None:
        """RAPTOR / Neural-Fly Dual-Channel Online Adaptation after Lap 1."""
        last_stats = lap_obs.get("last_lap_stats")
        if not last_stats or lap_idx < 1:
            return

        # Channel 1a: Power / energy calibration (actual Wh vs predicted raw Wh)
        actual_e = float(last_stats.get("lap_energy_wh", 0.0))
        if self._last_pred_e_wh is not None and actual_e > 15.0:
            ratio_e = float(np.clip(actual_e / max(self._last_pred_e_wh, 20.0), 0.72, 1.75))
            if lap_idx <= 1:
                self.alpha_power_ema = ratio_e
            else:
                self.alpha_power_ema = 0.50 * self.alpha_power_ema + 0.50 * ratio_e

        # Channel 1b: Online battery SoH detection from actual delta-SOC vs nameplate delta-SOC(actual_Wh)
        soc_now = float(lap_obs.get("soc_pct", 0.0))
        actual_dsoc = float(last_stats.get("lap_soc_drop_pp", last_stats.get("soc_drop_pct", 0.0)))
        if actual_dsoc <= 0.1 and self._last_soc_pct is not None and soc_now > 0.0:
            actual_dsoc = max(0.0, self._last_soc_pct - soc_now)
        if actual_e > 15.0 and actual_dsoc > 0.5 and self._last_soc_pct is not None and self._last_nom_kwh is not None:
            pred_dsoc_nameplate = float(
                pl.soc_drop(actual_e, self._last_soc_pct, nominal_kwh=self._last_nom_kwh)
            )
            if pred_dsoc_nameplate > 0.5:
                inv_soh = float(np.clip(actual_dsoc / pred_dsoc_nameplate, 0.85, 1.60))
                if lap_idx <= 1:
                    self.inv_soh_ema = inv_soh
                else:
                    self.inv_soh_ema = 0.50 * self.inv_soh_ema + 0.50 * inv_soh

        # Channel 2: Ground-crew dwell shift (actual lap time vs predicted raw lap time)
        actual_t = float(last_stats.get("lap_time_s", 0.0))
        if self._last_pred_t_s is not None and actual_t > 15.0:
            dt_err = float(np.clip(actual_t - self._last_pred_t_s, -20.0, 95.0))
            if lap_idx <= 1:
                self.delta_dwell_s_ema = dt_err
            else:
                self.delta_dwell_s_ema = 0.50 * self.delta_dwell_s_ema + 0.50 * dt_err

    def _ensemble_predict(self, obs18: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds = np.stack([act.forward(obs18[None, :])[0] for act in self.actors], axis=0)
        return np.mean(preds, axis=0), np.std(preds, axis=0)

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Tier-2 tactical planner: 3-seed ensemble RL + 4-Invariant CVaR-CBF Shield."""
        af = str(lap_obs.get("airframe", "T100"))
        spec, phi_est = self._get_spec_and_phi(af, lap_obs)
        cap_kg = float(spec["cap_kg"])
        nom_kwh = float(spec["nominal_kwh"])
        v_nom = float(spec["v_cruise"])

        soc_pct = float(lap_obs.get("soc_pct", 99.0))
        lap_idx = int(lap_obs.get("lap_idx", 0))
        max_laps = int(lap_obs.get("max_laps", 6))
        d_m = float(lap_obs.get("d_m", 250.0))
        dh_m = float(lap_obs.get("dh_m", 0.0))
        slope_deg = float(lap_obs.get("slope_far_deg", 20.0))
        elev_m = float(lap_obs.get("elev_base_m", 600.0))
        wind_ms = float(lap_obs.get("wind_ms", self._site_wind_ms))
        gust_amp_ms = float(lap_obs.get("gust_amp_ms", 0.25 * wind_ms if wind_ms > 0.5 else 0.0))
        sky_occ = float(lap_obs.get("sky_occlusion_frac", 0.20))
        rc_margin_db = float(lap_obs.get("rc_link_margin_db", 15.0))
        rtk_norm = float(lap_obs.get("rtk_state_norm", 1.0))

        # 1) Dual-channel RAPTOR/Neural-Fly online adaptation after Lap 1
        self._update_online_adaptation(lap_obs, lap_idx)

        # 2) Build 18D Buckingham-Pi dimensionless observation & query 3-seed ensemble
        obs18, _ = pack_buckingham_pi_obs18(
            soc_pct=soc_pct, lap_idx=lap_idx, max_laps=max_laps,
            d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
            wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, spec=spec, phi_est=phi_est,
            sky_occlusion_frac=sky_occ, rc_margin_db=rc_margin_db,
            alpha_power_ema=self.alpha_power_ema, inv_soh_ema=self.inv_soh_ema,
            delta_dwell_s_ema=self.delta_dwell_s_ema, soc_rth_floor_pct=self.soc_rth_floor_pct,
        )
        z_mean, z_std = self._ensemble_predict(obs18)
        epistemic_std = float(np.mean(z_std))
        cont, _, q_kg, sm, h_margin_m = decode_v22_action(z_mean, cap_kg, v_nom)

        if lap_idx >= max_laps:
            cont = False
        elif lap_idx == 0:
            cont = True

        # 3) Apply Formal 4-Invariant Real-Flight Safety Shield (when enabled)
        if self.enable_shield:
            # Invariant #2: CHM Canopy + Swing-Envelope Barrier (respects airframe base clearance & avoids excess wind shear)
            base_h = float(V5_ACTION_PROFILES.get(af, V5_ACTION_PROFILES["T100"])["h_out_margin_m"])
            h_formula = 14.5 + 1.15 * max(0.0, wind_ms - 4.0) + 2.5 * max(0.0, 1.0 - rtk_norm)
            h_barrier = max(h_formula, base_h)
            if slope_deg > 28.0 or sky_occ > 0.30:
                h_barrier += 0.5
            h_barrier = float(np.clip(h_barrier, 14.5, 28.0))
            if h_margin_m < h_barrier:
                h_margin_m = h_barrier
                self.shield_h_margin_lifts += 1
            h_shear_cap = float(min(28.0, h_barrier + 1.0))
            h_margin_m = float(np.clip(h_margin_m, h_barrier, h_shear_cap))

            # Invariant #3: Wind-Adaptive Speed Envelope (prevents >25-28 deg pendulum whip)
            sm_cap = max(0.58, 1.18 - 0.065 * max(0.0, wind_ms - 4.0))
            if rtk_norm < 0.60:
                sm_cap = min(sm_cap, 0.90)
            if wind_ms >= 9.5:
                sm_cap = min(sm_cap, 0.72)
            if sm > sm_cap:
                sm = sm_cap
                self.shield_speed_caps += 1

            # High-wind pendulum inertia protection (heavier bundle resists aerodynamic blowback)
            if wind_ms >= 7.0 and lap_idx == 0:
                q_kg = max(q_kg, 0.90 * cap_kg)

            # Invariant #1: Conformal CVaR-99 SOC-RTH Shield with Auto-Load-Shedding
            if cont and lap_idx >= 1:
                dsoc_99, _, _ = compute_cvar99_dsoc(
                    soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                    wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=q_kg,
                    speed_mult=sm, h_margin_m=h_margin_m, phi_est=phi_est, nom_kwh=nom_kwh,
                    lap_idx=lap_idx, alpha_power_ema=self.alpha_power_ema,
                    inv_soh_ema=self.inv_soh_ema, delta_dwell_s_ema=self.delta_dwell_s_ema,
                    epistemic_std=epistemic_std,
                )
                if soc_pct - dsoc_99 < self.soc_rth_floor_pct:
                    # In >=8.5 m/s gale gusts, require >=78% mass inertia rather than flying a light kite
                    q_min = (0.78 if wind_ms >= 8.5 else 0.50) * cap_kg
                    dsoc_min, _, _ = compute_cvar99_dsoc(
                        soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                        wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=q_min,
                        speed_mult=sm, h_margin_m=h_margin_m, phi_est=phi_est, nom_kwh=nom_kwh,
                        lap_idx=lap_idx, alpha_power_ema=self.alpha_power_ema,
                        inv_soh_ema=self.inv_soh_ema, delta_dwell_s_ema=self.delta_dwell_s_ema,
                        epistemic_std=epistemic_std,
                    )
                    if soc_pct - dsoc_min >= self.soc_rth_floor_pct:
                        lo, hi = q_min, q_kg
                        for _ in range(8):
                            mid = 0.5 * (lo + hi)
                            dm, _, _ = compute_cvar99_dsoc(
                                soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                                wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=mid,
                                speed_mult=sm, h_margin_m=h_margin_m, phi_est=phi_est, nom_kwh=nom_kwh,
                                lap_idx=lap_idx, alpha_power_ema=self.alpha_power_ema,
                                inv_soh_ema=self.inv_soh_ema, delta_dwell_s_ema=self.delta_dwell_s_ema,
                                epistemic_std=epistemic_std,
                            )
                            if soc_pct - dm >= self.soc_rth_floor_pct:
                                lo = mid
                            else:
                                hi = mid
                        t_s, e_s = predict_lap_full(
                            d_m, dh_m, slope_deg, elev_m, wind_ms, lo, sm,
                            phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_margin_m,
                        )
                        p_hk, _ = dwell_hover_powers_kw(
                            float(spec["empty_kg"]), cap_kg, float(spec["p_hover_kw"])
                        )
                        t_eff = t_s + max(0.0, self.delta_dwell_s_ema)
                        e_eff = e_s * self.alpha_power_ema + p_hk * max(0.0, self.delta_dwell_s_ema) / 3.6
                        marg_prof = (
                            REV_YUAN_PER_TON * (lo / 1000.0)
                            - W_TIME_YUAN_H * (t_eff / 3600.0)
                            - C_ELEC_YUAN_KWH * (e_eff / 1000.0)
                        )
                        if marg_prof > 0.5:
                            q_kg = float(lo)
                            self.shield_payload_sheds += 1
                        else:
                            cont = False
                            self.shield_soc_overrides += 1
                    else:
                        cont = False
                        self.shield_soc_overrides += 1

        q_kg = float(np.clip(q_kg, 0.45 * cap_kg, cap_kg))
        sm = float(np.clip(sm, 0.55, 1.25))
        h_margin_m = float(np.clip(h_margin_m, 14.5, 28.0))
        v_cr = float(sm * v_nom)

        # Record raw physics prediction for next lap RAPTOR dual-channel update
        if cont:
            t_raw, e_raw = predict_lap_full(
                d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, sm,
                phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_margin_m,
            )
            self._last_pred_t_s = float(t_raw)
            self._last_pred_e_wh = float(e_raw)
            self._last_soc_pct = float(soc_pct)
            self._last_nom_kwh = float(nom_kwh)

        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": q_kg,
            "v_cruise_ms": v_cr,
            "h_margin_m": h_margin_m,
            "waypoints_xyz": None,
            "alpha_power_ema": float(self.alpha_power_ema),
            "inv_soh_ema": float(self.inv_soh_ema),
            "delta_dwell_s_ema": float(self.delta_dwell_s_ema),
            "epistemic_std": float(epistemic_std),
        }

    def step_control(self, rt_obs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Tier-3 20 Hz Mocap-Free Closed-Loop Gust & Swing Controller.

        Inspired by CompactRL-8 (zero noisy finite-difference swing-rate) +
        TU Delft ACCBR bounded velocity-residual (DJI SDK compatible).
        Uses only onboard swing_deg, clearance_m, wind_vec_xyz, is_loaded, phase,
        and optional smart-hook deflection vector bundle_rel_xyz.
        """
        if not self.enable_ctrl_20hz:
            return None

        phase = str(rt_obs.get("phase", ""))
        if phase not in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A", "LIFT_OFF_B", "SETTLE_RELEASE_A"):
            return None

        swing_deg = float(rt_obs.get("swing_deg", 0.0))
        clearance_m = float(rt_obs.get("clearance_m", 20.0))
        is_loaded = bool(rt_obs.get("is_loaded", False))
        wind_vec = np.asarray(rt_obs.get("wind_vec_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)
        w_xy = float(np.hypot(wind_vec[0], wind_vec[1])) if wind_vec.size >= 2 else 0.0
        obs = np.asarray(rt_obs.get("obs", []), dtype=np.float32)
        sky_occ = float(obs[24]) if obs.size >= 26 else 0.0
        pos_unc_norm = float(obs[25]) if obs.size >= 26 else 0.0

        # 1) Anti-swing gain boost (gain_scale in [0.5, 1.5], amplified smoothly when loaded)
        gain_cmd = 0.0
        if is_loaded:
            gain_cmd = 0.45 + 0.55 * float(np.clip((swing_deg - 5.0) / 10.0, 0.0, 1.0))
            if pos_unc_norm > 0.25 or w_xy > 7.0 or swing_deg > 14.0:
                gain_cmd = 1.0
        elif swing_deg > 10.0:
            gain_cmd = 0.45

        # 2) Bounded vertical clearance & gust cushion (+dz in cruise phases)
        dvz_cmd = 0.0
        if phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
            if clearance_m < 17.5:
                dvz_cmd = float(np.clip((17.5 - clearance_m) / 7.0, 0.0, 0.60))
            if w_xy > 6.0 and clearance_m < 24.0:
                gust_lift = float(np.clip(0.24 * (w_xy - 6.0) / 4.0, 0.0, 0.45))
                dvz_cmd = max(dvz_cmd, gust_lift)
            if sky_occ > 0.35 and clearance_m < 24.0:
                dvz_cmd = max(dvz_cmd, 0.14)

        # 3) Proportional horizontal crane-compliance residual when loaded swing > 14 deg
        # (No finite-difference swing rate; moves velocity setpoint gently toward cable deflection)
        dvx_cmd, dvy_cmd = 0.0, 0.0
        if is_loaded and swing_deg > 14.0 and phase in ("CLIMB_CRUISE_TO_A", "LIFT_OFF_B", "SETTLE_RELEASE_A"):
            brel = np.asarray(rt_obs.get("bundle_rel_xyz", [0.0, 0.0, -8.0]), dtype=np.float64)
            rxy = float(np.hypot(brel[0], brel[1])) if brel.size >= 2 else 0.0
            if rxy > 0.5:
                ux, uy = float(brel[0] / rxy), float(brel[1] / rxy)
            elif w_xy > 1.0:
                ux, uy = float(wind_vec[0] / w_xy), float(wind_vec[1] / w_xy)
            else:
                ux, uy = 0.0, 0.0
            scale = float(np.clip(0.30 * (swing_deg - 14.0) / 10.0, 0.0, 0.48))
            dvx_cmd = float(np.clip(scale * ux, -0.48, 0.48))
            dvy_cmd = float(np.clip(scale * uy, -0.48, 0.48))

        return {
            "residual_action": np.array([dvx_cmd, dvy_cmd, dvz_cmd, gain_cmd], dtype=np.float32)
        }
