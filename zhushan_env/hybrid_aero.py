#!/usr/bin/env python3
"""
NeuroBEM-Style Hybrid Physics + Rockafellar-Uryasev Conformal CVaR +
RAPTOR / Neural-Fly Dual-Channel Online K-Shot Adapter.

Pure-NumPy inference module (zero PyTorch/sklearn dependency at inference) for
heavy-lift mountain UAV energy, cycle-time, and tail-risk (VaR/CVaR) prediction
across unseen airframes and unseen provinces.

Design Principles (Strict Zero-Leakage):
  1. Momentum Theory Backbone: Exact actuator-disc momentum + Newtonian climb
     work + piecewise-linear LiPo voltage-sag knee (55% SOC), reusing/matching
     the canonical zero-leakage T100 anchor scaling from
     `exp1_cross_machine_exante/run_cross_machine_benchmark.py`.
  2. Buckingham-Pi Residual MLP (NeuroBEM style): Zero-mean, L2-regularized,
     smoothly bounded (tanh) residual MLP predicting dimensionless fractional
     energy & cycle-time residuals `[delta_E, delta_tau]` strictly from
     ex-ante Buckingham-Pi dimensionless numbers:
       - mu                 = q / (m_e + q)
       - slope_sin          = dh / hypot(d, dh)
       - dh_ratio           = clip(|dh| / max(d, 1), 0, 3)
       - disk_loading_ratio = ((m_e + q) / A_scale) / DL_ref_T100
       - v_ratio            = clip((2 * d3d / tau_mom) / v_cruise, 0, 2)
       - lap_is_first       = 1{lap_idx == 0}
  3. Rockafellar-Uryasev Variational CVaR + Split Conformal Prediction:
     Fits a dimensionless heteroscedastic uncertainty scale `sigma_hat(x)` on
     the T100 training split via regularized Laplace NLL, then computes exact
     finite-sample split conformal quantiles `q_90, q_95, q_99` and exact
     Rockafellar-Uryasev CVaR multipliers `c_90, c_95, c_99` on normalized
     residuals `r_i = (y_i - y_hat_i) / sigma_hat(x_i)` from the held-out
     flight-grouped T100 calibration split.
  4. RAPTOR / Neural-Fly Online Dual-Channel Adapter (`OnlineAeroDwellAdapter`):
     Zero-gradient Bayesian-shrunk recursive EMA updating
     `[alpha_power_ema, delta_dwell_s_ema]` (with physical dwell-to-hover-energy
     coupling) from the first `K in {0, 1, 3, 5}` laps of any unseen drone,
     unseen province, or degraded battery.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np

# ------------------------------------------------------------------------------
# Reuse canonical zero-leakage Momentum Theory backbone when available, with
# bit-identical self-contained fallback for standalone / worker14 deployment.
# ------------------------------------------------------------------------------
_EXP1_DIR = Path(
    "/data/bamboo_mujoco_sim/zhushan_env/experiments/"
    "icml2027_benchmark/exp1_cross_machine_exante"
)
_IMPORTED_EXP1 = False
if _EXP1_DIR.is_dir():
    _exp1_str = str(_EXP1_DIR)
    if _exp1_str not in sys.path:
        sys.path.insert(0, _exp1_str)
    try:
        from run_cross_machine_benchmark import (  # type: ignore
            G_ACCEL,
            PUBLISHED_SPECS,
            REF_AIRFRAME,
            MomentumPhysicsModel,
            huber_loss,
            soc_drop_lipo,
            soc_drop_to_wh_lipo,
        )
        _IMPORTED_EXP1 = True
    except Exception:
        _IMPORTED_EXP1 = False

if not _IMPORTED_EXP1:
    G_ACCEL = 9.80665
    REF_AIRFRAME = "T100"
    PUBLISHED_SPECS: Dict[str, Dict[str, float]] = {
        "T100": {
            "empty_kg": 64.9,
            "cap_kg": 85.0,
            "nominal_kwh": 2.1525,
            "v_cruise": 11.5,
            "v_vert": 4.0,
            "rotor_disc_scale": 1.000,
        },
        "T100S": {
            "empty_kg": 54.9,
            "cap_kg": 95.0,
            "nominal_kwh": 2.1525,
            "v_cruise": 12.5,
            "v_vert": 4.0,
            "rotor_disc_scale": 1.000,
        },
        "T70": {
            "empty_kg": 48.0,
            "cap_kg": 65.0,
            "nominal_kwh": 1.5400,
            "v_cruise": 10.0,
            "v_vert": 3.8,
            "rotor_disc_scale": 0.820,
        },
        "T70P": {
            "empty_kg": 49.5,
            "cap_kg": 65.0,
            "nominal_kwh": 2.1525,
            "v_cruise": 10.0,
            "v_vert": 3.8,
            "rotor_disc_scale": 0.820,
        },
        "DJI FlyCart 200": {
            "empty_kg": 135.3,
            "cap_kg": 200.0,
            "nominal_kwh": 4.8040,
            "v_cruise": 13.5,
            "v_vert": 5.0,
            "rotor_disc_scale": 1.8044,
        },
    }

    def soc_drop_lipo(
        e_wh: np.ndarray,
        soc_start: np.ndarray,
        nominal_kwh: float,
        w_hi_ref: float,
        w_lo_ref: float,
        ref_kwh: float = 2.1525,
        soc_knee: float = 55.0,
    ) -> np.ndarray:
        e = np.maximum(np.asarray(e_wh, dtype=np.float64), 0.0)
        b = np.clip(np.asarray(soc_start, dtype=np.float64), 0.0, 100.0)
        scale = float(nominal_kwh) / float(ref_kwh)
        w_hi = w_hi_ref * scale
        w_lo = w_lo_ref * scale
        pp_above = np.maximum(b - soc_knee, 0.0)
        e_to_knee = pp_above * w_hi
        return np.where(e <= e_to_knee, e / w_hi, pp_above + (e - e_to_knee) / w_lo)

    def soc_drop_to_wh_lipo(
        soc_start: np.ndarray,
        soc_end: np.ndarray,
        nominal_kwh: float,
        w_hi_ref: float,
        w_lo_ref: float,
        ref_kwh: float = 2.1525,
        soc_knee: float = 55.0,
    ) -> np.ndarray:
        b0 = np.clip(np.asarray(soc_start, dtype=np.float64), 0.0, 100.0)
        b1 = np.clip(np.asarray(soc_end, dtype=np.float64), 0.0, b0)
        scale = float(nominal_kwh) / float(ref_kwh)
        w_hi = w_hi_ref * scale
        w_lo = w_lo_ref * scale
        pp_hi = np.maximum(b0 - np.maximum(b1, soc_knee), 0.0)
        pp_lo = np.maximum(np.minimum(b0, soc_knee) - b1, 0.0)
        return pp_hi * w_hi + pp_lo * w_lo

    def huber_loss(resid: np.ndarray, delta: float) -> float:
        a = np.abs(resid)
        return float(np.mean(np.where(a <= delta, 0.5 * resid * resid, delta * (a - 0.5 * delta))))

    class MomentumPhysicsModel:  # type: ignore[no-redef]
        """First-principles lifting cycle time + actuator-disc momentum energy + LiPo sag."""

        def __init__(self, source_spec: Dict[str, float]):
            self.source_spec = dict(source_spec)
            self.params_: Dict[str, float] = {}

        def fit(self, df: Any) -> "MomentumPhysicsModel":
            from scipy.optimize import minimize

            spec = self.source_spec
            d = np.asarray(df["d_m"], dtype=np.float64)
            dh = np.asarray(df["dh_m"], dtype=np.float64)
            d3d = np.hypot(d, dh)
            ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
            ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)
            q = np.asarray(df["loaded_kg"], dtype=np.float64)
            lf = q / float(spec["cap_kg"]) - 0.78
            tau_obs = np.asarray(df["lap_time_s"], dtype=np.float64)
            soc0 = np.asarray(df["soc_start_lap"], dtype=np.float64)
            dsoc_obs = np.asarray(df["soc_drop_pp"], dtype=np.float64)

            X_t = np.column_stack([np.ones_like(d), d3d / 300.0, ex_dhp / 100.0, ex_dhn / 100.0, lf])

            def loss_tau(b: np.ndarray) -> float:
                return huber_loss(X_t @ b - tau_obs, delta=25.0)

            res_t = minimize(
                loss_tau,
                x0=np.array([48.0, 58.0, 18.0, 15.0, 10.0]),
                method="L-BFGS-B",
                bounds=[(15.0, 120.0), (20.0, 140.0), (0.0, 60.0), (0.0, 60.0), (-20.0, 60.0)],
            )
            tau_0, c_d, c_dhp, c_dhn, c_lf = [float(v) for v in res_t.x]

            tau_hov_tr = np.maximum(tau_0 + c_lf * lf, 10.0)
            tau_trn_tr = np.maximum(
                c_d * (d3d / 300.0) + c_dhp * (ex_dhp / 100.0) + c_dhn * (ex_dhn / 100.0),
                1.0,
            )

            m_e = float(spec["empty_kg"])
            A_sc = float(spec["rotor_disc_scale"])
            e_nom = float(spec["nominal_kwh"])
            abs_dh = np.abs(dh)
            m_climb = np.where(dh >= 0.0, m_e + q, m_e)
            m_desc = np.where(dh >= 0.0, m_e, m_e + q)
            w_climb_wh = m_climb * G_ACCEL * abs_dh / 3600.0
            w_desc_wh = m_desc * G_ACCEL * abs_dh / 3600.0
            w_hi_ref = 20.40

            def predict_dsoc_train(p: np.ndarray) -> np.ndarray:
                k_hov, k_trn, f_L, c_climb, c_desc, r_sag = p
                phi = (f_L * (m_e + q) ** 1.5 + (1.0 - f_L) * (m_e ** 1.5)) / math.sqrt(A_sc)
                e_wh = (
                    (k_hov * tau_hov_tr + k_trn * tau_trn_tr) * phi / 3600.0
                    + c_climb * w_climb_wh
                    + c_desc * w_desc_wh
                )
                e_wh = np.maximum(e_wh, 10.0)
                return soc_drop_lipo(e_wh, soc0, e_nom, w_hi_ref, w_hi_ref * r_sag, ref_kwh=2.1525, soc_knee=55.0)

            def loss_energy(p: np.ndarray) -> float:
                return huber_loss(predict_dsoc_train(p) - dsoc_obs, delta=4.0)

            res_e = minimize(
                loss_energy,
                x0=np.array([7.5, 9.5, 0.55, 1.8, 0.0, 0.88]),
                method="L-BFGS-B",
                bounds=[
                    (3.0, 18.0),
                    (3.0, 22.0),
                    (0.40, 0.80),
                    (0.8, 3.5),
                    (-0.8, 1.2),
                    (0.75, 1.00),
                ],
            )
            k_hov, k_trn, f_L, c_climb, c_desc, r_sag = [float(v) for v in res_e.x]

            self.params_ = {
                "tau_0": tau_0,
                "c_d": c_d,
                "c_dhp": c_dhp,
                "c_dhn": c_dhn,
                "c_lf": c_lf,
                "k_hov_w_per_kg15": k_hov,
                "k_trn_w_per_kg15": k_trn,
                "f_loaded_frac": f_L,
                "c_climb_inv_eta": c_climb,
                "c_desc": c_desc,
                "w_hi_ref_wh_per_pp": w_hi_ref,
                "w_lo_ref_wh_per_pp": w_hi_ref * r_sag,
                "r_sag": r_sag,
            }
            return self

        def predict(self, df: Any, target_spec: Dict[str, float]) -> Dict[str, np.ndarray]:
            return momentum_predict_arrays(
                params=self.params_,
                source_spec=self.source_spec,
                target_spec=target_spec,
                d_m=np.asarray(df["d_m"], dtype=np.float64),
                dh_m=np.asarray(df["dh_m"], dtype=np.float64),
                loaded_kg=np.asarray(df["loaded_kg"], dtype=np.float64),
                soc_start_lap=np.asarray(df["soc_start_lap"], dtype=np.float64),
            )


BUCKINGHAM_PI_FEATURES: Tuple[str, ...] = (
    "mu",
    "slope_sin",
    "dh_ratio",
    "disk_loading_ratio",
    "v_ratio",
    "lap_is_first",
)

CONFORMAL_ALPHAS: Tuple[float, ...] = (0.90, 0.95, 0.99)


def get_airframe_spec(spec_or_name: Union[str, Mapping[str, float]]) -> Dict[str, float]:
    """Resolve an airframe name or custom spec dict to a normalized float dict."""
    if isinstance(spec_or_name, str):
        if spec_or_name not in PUBLISHED_SPECS:
            raise KeyError(
                f"Unknown airframe '{spec_or_name}'. Known: {sorted(PUBLISHED_SPECS.keys())}"
            )
        return {k: float(v) for k, v in PUBLISHED_SPECS[spec_or_name].items()}
    return {k: float(v) for k, v in spec_or_name.items()}


def momentum_predict_arrays(
    params: Mapping[str, float],
    source_spec: Mapping[str, float],
    target_spec: Mapping[str, float],
    d_m: np.ndarray,
    dh_m: np.ndarray,
    loaded_kg: np.ndarray,
    soc_start_lap: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Pure-NumPy Momentum Theory backbone forward pass (exact parity with Exp 1)."""
    d = np.asarray(d_m, dtype=np.float64)
    dh = np.asarray(dh_m, dtype=np.float64)
    q = np.asarray(loaded_kg, dtype=np.float64)
    soc0 = np.asarray(soc_start_lap, dtype=np.float64)

    d3d = np.hypot(d, dh)
    ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
    ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)

    r_v_cruise = float(source_spec["v_cruise"]) / float(target_spec["v_cruise"])
    r_v_vert = float(source_spec["v_vert"]) / float(target_spec["v_vert"])

    lf_tgt = q / float(target_spec["cap_kg"]) - 0.78
    tau_hov = np.maximum(float(params["tau_0"]) + float(params["c_lf"]) * lf_tgt, 10.0)
    tau_trn = np.maximum(
        float(params["c_d"]) * r_v_cruise * (d3d / 300.0)
        + float(params["c_dhp"]) * r_v_vert * (ex_dhp / 100.0)
        + float(params["c_dhn"]) * r_v_vert * (ex_dhn / 100.0),
        1.0,
    )
    tau_pred = np.maximum(tau_hov + tau_trn, 20.0)

    m_e = float(target_spec["empty_kg"])
    A_sc = float(target_spec["rotor_disc_scale"])
    e_nom = float(target_spec["nominal_kwh"])
    f_L = float(params["f_loaded_frac"])
    phi = (f_L * (m_e + q) ** 1.5 + (1.0 - f_L) * (m_e ** 1.5)) / math.sqrt(A_sc)
    p_hov_w = float(params["k_hov_w_per_kg15"]) * phi

    abs_dh = np.abs(dh)
    m_climb = np.where(dh >= 0.0, m_e + q, m_e)
    m_desc = np.where(dh >= 0.0, m_e, m_e + q)
    w_climb_wh = m_climb * G_ACCEL * abs_dh / 3600.0
    w_desc_wh = m_desc * G_ACCEL * abs_dh / 3600.0

    e_wh = (
        (p_hov_w * tau_hov + float(params["k_trn_w_per_kg15"]) * phi * tau_trn) / 3600.0
        + float(params["c_climb_inv_eta"]) * w_climb_wh
        + float(params["c_desc"]) * w_desc_wh
    )
    e_wh = np.maximum(e_wh, 10.0)
    dsoc_pred = soc_drop_lipo(
        e_wh,
        soc0,
        e_nom,
        float(params["w_hi_ref_wh_per_pp"]),
        float(params["w_lo_ref_wh_per_pp"]),
        ref_kwh=2.1525,
        soc_knee=55.0,
    )
    prod_pred = (q / 1000.0) * (3600.0 / tau_pred)

    return {
        "lap_time_s": tau_pred,
        "soc_drop_pp": dsoc_pred,
        "prod_t_h": prod_pred,
        "e_wh": e_wh,
        "tau_hov": tau_hov,
        "tau_trn": tau_trn,
        "p_hov_w": p_hov_w,
    }


def extract_buckingham_pi_features(
    d_m: np.ndarray,
    dh_m: np.ndarray,
    loaded_kg: np.ndarray,
    lap_is_first: np.ndarray,
    tau_mom_s: np.ndarray,
    target_spec: Mapping[str, float],
    ref_spec: Optional[Mapping[str, float]] = None,
) -> np.ndarray:
    """
    Construct the 6 strictly ex-ante Buckingham-Pi dimensionless features:
      0: mu                 = q / (m_e + q)
      1: slope_sin          = dh / hypot(d, dh)
      2: dh_ratio           = clip(|dh| / max(d, 1), 0, 3)
      3: disk_loading_ratio = ((m_e + q) / A_scale) / DL_ref
      4: v_ratio            = clip((2 * d3d / tau_mom) / v_cruise, 0, 2)
      5: lap_is_first       = 1{lap_idx == 0}
    """
    ref = PUBLISHED_SPECS[REF_AIRFRAME] if ref_spec is None else ref_spec
    d = np.asarray(d_m, dtype=np.float64)
    dh = np.asarray(dh_m, dtype=np.float64)
    q = np.asarray(loaded_kg, dtype=np.float64)
    tau_m = np.asarray(tau_mom_s, dtype=np.float64)
    is_first = np.asarray(lap_is_first, dtype=np.float64)

    m_e = float(target_spec["empty_kg"])
    A_sc = float(target_spec["rotor_disc_scale"])
    v_cruise = float(target_spec["v_cruise"])
    dl_ref = (float(ref["empty_kg"]) + 0.78 * float(ref["cap_kg"])) / float(ref["rotor_disc_scale"])

    d3d = np.hypot(d, dh)
    mu = q / np.maximum(m_e + q, 1.0)
    slope_sin = dh / np.maximum(d3d, 1.0)
    dh_ratio = np.clip(np.abs(dh) / np.maximum(d, 1.0), 0.0, 3.0)
    disk_loading_ratio = ((m_e + q) / A_sc) / max(dl_ref, 1.0)
    v_ratio = np.clip((2.0 * d3d / np.maximum(tau_m, 1.0)) / max(v_cruise, 1.0), 0.0, 2.0)

    return np.column_stack([mu, slope_sin, dh_ratio, disk_loading_ratio, v_ratio, is_first])


# ==============================================================================
# Zero-Mean L2-Regularized Residual MLP (Pure-NumPy Inference & Training)
# ==============================================================================
class ZeroMeanResidualMLP:
    """
    NeuroBEM-style zero-mean L2-regularized 2-hidden-layer tanh residual MLP.

    Predicts bounded dimensionless fractional residuals `[delta_E, delta_tau]`:
        delta = max_resid * tanh(MLP(x_norm)) - mean_shift
    where `mean_shift` enforces zero-mean bias on the training anchor set,
    and `tanh` activations + output saturation prevent catastrophic OOD blow-up.
    """

    def __init__(
        self,
        hidden: Tuple[int, int] = (32, 16),
        l2: float = 5.0e-4,
        lambda_zero_mean: float = 0.5,
        max_resid: float = 0.40,
        huber_delta: float = 0.20,
        lr: float = 3.0e-3,
        epochs: int = 80,
        batch_size: int = 512,
        seed: int = 42,
    ):
        self.hidden = (int(hidden[0]), int(hidden[1]))
        self.l2 = float(l2)
        self.lambda_zero_mean = float(lambda_zero_mean)
        self.max_resid = float(max_resid)
        self.huber_delta = float(huber_delta)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self.params_: Optional[List[np.ndarray]] = None
        self.out_shift_: np.ndarray = np.zeros(2, dtype=np.float64)

    def _forward_raw(self, Xs: np.ndarray, params: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        W1, b1, W2, b2, W3, b3 = params
        a1 = np.tanh(Xs @ W1 + b1)
        a2 = np.tanh(a1 @ W2 + b2)
        raw = a2 @ W3 + b3
        t_out = np.tanh(raw)
        pred = self.max_resid * t_out
        return a1, a2, t_out, pred

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ZeroMeanResidualMLP":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        d_in = X.shape[1]
        d_out = y.shape[1]

        self.x_mu_ = X.mean(axis=0)
        self.x_sd_ = np.maximum(X.std(axis=0), 1e-6)
        Xs = np.clip((X - self.x_mu_) / self.x_sd_, -6.0, 6.0)

        rng = np.random.default_rng(self.seed)
        n = len(Xs)
        perm = rng.permutation(n)
        n_val = max(1, min(int(0.15 * n), 3000))
        if n <= 30:
            tr_idx = perm
            val_idx = perm
        else:
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

        Xtr, ytr = Xs[tr_idx], y[tr_idx]
        Xva, yva = Xs[val_idx], y[val_idx]

        h1, h2 = self.hidden
        params = [
            rng.normal(0.0, math.sqrt(1.0 / d_in), (d_in, h1)),
            np.zeros(h1, dtype=np.float64),
            rng.normal(0.0, math.sqrt(1.0 / h1), (h1, h2)),
            np.zeros(h2, dtype=np.float64),
            rng.normal(0.0, 0.05 * math.sqrt(1.0 / h2), (h2, d_out)),
            np.zeros(d_out, dtype=np.float64),
        ]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]

        best_loss = float("inf")
        best_params = [p.copy() for p in params]
        bad_epochs = 0
        step = 0
        if len(Xtr) < 1000:
            bs = max(16, min(64, len(Xtr) // 4))
        else:
            bs = min(self.batch_size, len(Xtr))
        delta = self.huber_delta

        for _ in range(self.epochs):
            order = rng.permutation(len(Xtr))
            for s in range(0, len(Xtr), bs):
                idx = order[s:s + bs]
                xb = Xtr[idx]
                yb = ytr[idx]
                nb = float(len(xb))

                a1, a2, t_out, pred = self._forward_raw(xb, params)
                err = pred - yb
                # Huber gradient wrt pred
                d_huber = np.where(np.abs(err) <= delta, err, delta * np.sign(err)) / (nb * d_out)
                # Zero-mean penalty gradient wrt pred: lambda_zm * mean(pred)^2
                mean_pred = pred.mean(axis=0, keepdims=True)
                d_zm = (2.0 * self.lambda_zero_mean / nb) * mean_pred
                d_pred = d_huber + d_zm

                d_raw = d_pred * self.max_resid * (1.0 - t_out * t_out)
                W1, b1, W2, b2, W3, b3 = params
                gW3 = a2.T @ d_raw + self.l2 * W3
                gb3 = d_raw.sum(axis=0)
                da2 = d_raw @ W3.T
                dz2 = da2 * (1.0 - a2 * a2)
                gW2 = a1.T @ dz2 + self.l2 * W2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ W2.T
                dz1 = da1 * (1.0 - a1 * a1)
                gW1 = xb.T @ dz1 + self.l2 * W1
                gb1 = dz1.sum(axis=0)
                grads = [gW1, gb1, gW2, gb2, gW3, gb3]

                step += 1
                bc1 = 1.0 - 0.9 ** step
                bc2 = 1.0 - 0.999 ** step
                for k in range(6):
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * (grads[k] * grads[k])
                    params[k] -= self.lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

            _, _, _, vp = self._forward_raw(Xva, params)
            verr = vp - yva
            v_huber = float(np.mean(np.where(np.abs(verr) <= delta, 0.5 * verr * verr, delta * (np.abs(verr) - 0.5 * delta))))
            v_reg = 0.5 * self.l2 * sum(float(np.sum(params[k] * params[k])) for k in (0, 2, 4)) / max(len(Xtr), 1)
            vloss = v_huber + v_reg
            if vloss < best_loss - 1e-6:
                best_loss = vloss
                best_params = [p.copy() for p in params]
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= 10:
                    break

        self.params_ = best_params
        # Exact zero-mean centering on the training distribution
        _, _, _, tr_pred_all = self._forward_raw(Xs, self.params_)
        self.out_shift_ = tr_pred_all.mean(axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.params_ is None or self.x_mu_ is None or self.x_sd_ is None:
            raise RuntimeError("ZeroMeanResidualMLP must be fitted before predict().")
        Xs = np.clip((np.asarray(X, dtype=np.float64) - self.x_mu_) / self.x_sd_, -6.0, 6.0)
        _, _, _, pred = self._forward_raw(Xs, self.params_)
        out = pred - self.out_shift_
        return np.clip(out, -self.max_resid, self.max_resid)

    def to_arrays(self) -> Dict[str, np.ndarray]:
        if self.params_ is None or self.x_mu_ is None or self.x_sd_ is None:
            raise RuntimeError("Unfitted ZeroMeanResidualMLP.")
        W1, b1, W2, b2, W3, b3 = self.params_
        return {
            "mlp_x_mu": self.x_mu_,
            "mlp_x_sd": self.x_sd_,
            "mlp_W1": W1,
            "mlp_b1": b1,
            "mlp_W2": W2,
            "mlp_b2": b2,
            "mlp_W3": W3,
            "mlp_b3": b3,
            "mlp_out_shift": self.out_shift_,
            "mlp_max_resid": np.array([self.max_resid], dtype=np.float64),
        }

    @classmethod
    def from_arrays(cls, arrs: Mapping[str, np.ndarray]) -> "ZeroMeanResidualMLP":
        W1 = np.asarray(arrs["mlp_W1"], dtype=np.float64)
        W2 = np.asarray(arrs["mlp_W2"], dtype=np.float64)
        obj = cls(
            hidden=(W1.shape[1], W2.shape[1]),
            max_resid=float(np.asarray(arrs["mlp_max_resid"]).ravel()[0]),
        )
        obj.x_mu_ = np.asarray(arrs["mlp_x_mu"], dtype=np.float64)
        obj.x_sd_ = np.asarray(arrs["mlp_x_sd"], dtype=np.float64)
        obj.params_ = [
            W1,
            np.asarray(arrs["mlp_b1"], dtype=np.float64),
            W2,
            np.asarray(arrs["mlp_b2"], dtype=np.float64),
            np.asarray(arrs["mlp_W3"], dtype=np.float64),
            np.asarray(arrs["mlp_b3"], dtype=np.float64),
        ]
        obj.out_shift_ = np.asarray(arrs["mlp_out_shift"], dtype=np.float64)
        return obj


# ==============================================================================
# Rockafellar-Uryasev Variational CVaR + Split Conformal Prediction Calibrator
# ==============================================================================
class ConformalCVaRCalibrator:
    """
    Heteroscedastic Split Conformal + Rockafellar-Uryasev Variational CVaR.

    Stage 1 (Train split only):
      Fits log-scale uncertainty model:
          log sigma_hat(x) = w^T z_norm(x) + b
      where z(x) = [log(max(y_hat, 1.0)), pi_features(x)], minimizing
      L2-regularized Laplace negative log-likelihood on training residuals.

    Stage 2 (Held-out Calibration split only):
      Computes signed normalized residuals:
          r_i = (y_i - y_hat_i) / sigma_hat(x_i),  i = 1..n_cal
      For each alpha in (0.90, 0.95, 0.99):
        - Exact finite-sample split conformal quantile:
            k_alpha = min(n_cal, ceil((n_cal + 1) * alpha))
            q_alpha = r_(k_alpha)
        - Exact Rockafellar-Uryasev (2000) variational CVaR multiplier:
            c_alpha = q_alpha + mean(max(r_i - q_alpha, 0)) / (1 - alpha)
      Because CVaR is translation-equivariant and positively homogeneous:
          VaR_alpha(x)  = y_hat(x) + q_alpha * sigma_hat(x)
          CVaR_alpha(x) = y_hat(x) + c_alpha * sigma_hat(x)
    """

    def __init__(
        self,
        alphas: Tuple[float, ...] = CONFORMAL_ALPHAS,
        l2_sigma: float = 0.25,
        sigma_min: float = 0.75,
        sigma_max: float = 30.0,
    ):
        self.alphas = tuple(float(a) for a in alphas)
        self.l2_sigma = float(l2_sigma)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        self.z_mu_: Optional[np.ndarray] = None
        self.z_sd_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

        self.n_cal_: int = 0
        self.q_map_: Dict[float, float] = {}
        self.cvar_map_: Dict[float, float] = {}
        self.cal_resid_stats_: Dict[str, float] = {}

    @staticmethod
    def _build_sigma_features(y_hat: np.ndarray, X_pi: np.ndarray) -> np.ndarray:
        """
        Build non-collinear heteroscedastic scale features:
          [log(max(y_hat, 1.0)), slope_sin, dh_ratio, v_ratio, lap_is_first].
        Excludes collinear single-airframe mass ratios (mu, disk_loading_ratio) so
        sigma_hat transfers smoothly across airframes with different empty weights.
        """
        yh = np.asarray(y_hat, dtype=np.float64)
        log_yh = np.log(np.maximum(yh, 1.0))
        xpi = np.asarray(X_pi, dtype=np.float64)
        # Indices in BUCKINGHAM_PI_FEATURES: 1=slope_sin, 2=dh_ratio, 4=v_ratio, 5=lap_is_first
        return np.column_stack([log_yh, xpi[:, 1], xpi[:, 2], xpi[:, 4], xpi[:, 5]])

    def fit_scale(self, y_tr: np.ndarray, y_hat_tr: np.ndarray, X_pi_tr: np.ndarray) -> "ConformalCVaRCalibrator":
        from scipy.optimize import minimize

        Z = self._build_sigma_features(y_hat_tr, X_pi_tr)
        self.z_mu_ = Z.mean(axis=0)
        self.z_sd_ = np.maximum(Z.std(axis=0), 1e-6)
        Zs = np.clip((Z - self.z_mu_) / self.z_sd_, -6.0, 6.0)

        abs_err = np.abs(np.asarray(y_tr, dtype=np.float64) - np.asarray(y_hat_tr, dtype=np.float64))
        abs_err = np.maximum(abs_err, 1e-3)
        d = Zs.shape[1]

        log_min = math.log(self.sigma_min)
        log_max = math.log(self.sigma_max)
        init_b = float(np.clip(math.log(max(float(np.mean(abs_err)), self.sigma_min)), log_min, log_max))

        def laplace_nll_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w = theta[:-1]
            b = theta[-1]
            log_s = np.clip(Zs @ w + b, log_min, log_max)
            s = np.exp(log_s)
            ratio = abs_err / s
            nll = float(np.mean(log_s + ratio)) + 0.5 * self.l2_sigma * float(np.dot(w, w))
            # d/d(log_s) = (1 - abs_err / s) / n
            d_ls = (1.0 - ratio) / float(len(abs_err))
            # Zero out gradient where clipped
            active = (log_s > log_min + 1e-9) & (log_s < log_max - 1e-9)
            d_ls = np.where(active, d_ls, 0.0)
            gw = Zs.T @ d_ls + self.l2_sigma * w
            gb = float(np.sum(d_ls))
            return nll, np.append(gw, gb)

        x0 = np.zeros(d + 1, dtype=np.float64)
        x0[0] = 0.15
        x0[-1] = init_b
        # Enforce w[0] >= 0 so uncertainty is monotonically non-decreasing with predicted energy
        bounds = [(0.0, 1.0)] + [(-0.8, 0.8)] * (d - 1) + [(log_min, log_max)]
        res = minimize(laplace_nll_and_grad, x0=x0, jac=True, method="L-BFGS-B", bounds=bounds)
        self.w_ = res.x[:-1].astype(np.float64)
        self.b_ = float(res.x[-1])
        return self

    def predict_sigma(self, y_hat: np.ndarray, X_pi: np.ndarray) -> np.ndarray:
        if self.w_ is None or self.z_mu_ is None or self.z_sd_ is None:
            raise RuntimeError("ConformalCVaRCalibrator.fit_scale() must be called first.")
        Z = self._build_sigma_features(y_hat, X_pi)
        Zs = np.clip((Z - self.z_mu_) / self.z_sd_, -6.0, 6.0)
        log_s = np.clip(Zs @ self.w_ + self.b_, math.log(self.sigma_min), math.log(self.sigma_max))
        return np.exp(log_s)

    def calibrate(self, y_cal: np.ndarray, y_hat_cal: np.ndarray, X_pi_cal: np.ndarray) -> "ConformalCVaRCalibrator":
        """Compute exact finite-sample split conformal quantiles & Rockafellar-Uryasev CVaR multipliers."""
        y_cal = np.asarray(y_cal, dtype=np.float64)
        y_hat_cal = np.asarray(y_hat_cal, dtype=np.float64)
        sigma_cal = self.predict_sigma(y_hat_cal, X_pi_cal)
        r = (y_cal - y_hat_cal) / np.maximum(sigma_cal, 1e-6)
        r_sorted = np.sort(r)
        n = len(r_sorted)
        if n == 0:
            raise ValueError("Empty calibration set.")
        self.n_cal_ = int(n)
        self.q_map_ = {}
        self.cvar_map_ = {}

        for alpha in self.alphas:
            # Finite-sample split conformal index: k = ceil((n + 1) * alpha), 1-indexed
            k = int(math.ceil((n + 1) * alpha))
            k = min(max(k, 1), n)
            q_a = float(r_sorted[k - 1])

            # Rockafellar-Uryasev variational CVaR evaluated at finite-sample q_a:
            # CVaR_alpha(R) = min_eta { eta + E[(R - eta)_+] / (1 - alpha) }
            # Evaluating at q_a guarantees c_a >= q_a and respects finite-sample conservatism.
            excess = np.maximum(r_sorted - q_a, 0.0)
            c_a = float(q_a + float(np.mean(excess)) / max(1.0 - alpha, 1e-9))

            # Also verify against exact empirical RU minimum (at empirical alpha-quantile)
            # and take max so finite-sample conformal CVaR never underestimates empirical CVaR.
            k_emp = min(max(int(math.ceil(n * alpha)), 1), n)
            eta_emp = float(r_sorted[k_emp - 1])
            c_emp = float(eta_emp + float(np.mean(np.maximum(r_sorted - eta_emp, 0.0))) / max(1.0 - alpha, 1e-9))
            c_final = max(c_a, c_emp, q_a)

            self.q_map_[alpha] = q_a
            self.cvar_map_[alpha] = c_final

        self.cal_resid_stats_ = {
            "n_cal": float(n),
            "r_mean": float(np.mean(r)),
            "r_std": float(np.std(r)),
            "r_median": float(np.median(r)),
            "r_p90": float(np.quantile(r, 0.90)),
            "r_p95": float(np.quantile(r, 0.95)),
            "r_p99": float(np.quantile(r, 0.99)),
            "r_max": float(r_sorted[-1]),
        }
        return self

    def predict_risk_bounds(
        self,
        y_hat: np.ndarray,
        X_pi: np.ndarray,
        sigma_mult: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        yh = np.asarray(y_hat, dtype=np.float64)
        sig = self.predict_sigma(yh, X_pi) * float(sigma_mult)
        out: Dict[str, np.ndarray] = {"sigma_hat": sig}
        for alpha in self.alphas:
            tag = int(round(alpha * 100))
            out[f"var_{tag}"] = np.maximum(yh + self.q_map_[alpha] * sig, 0.0)
            out[f"cvar_{tag}"] = np.maximum(yh + self.cvar_map_[alpha] * sig, 0.0)
        return out

    def to_arrays(self) -> Dict[str, np.ndarray]:
        if self.w_ is None or self.z_mu_ is None or self.z_sd_ is None:
            raise RuntimeError("Unfitted ConformalCVaRCalibrator.")
        alphas_arr = np.array(self.alphas, dtype=np.float64)
        q_arr = np.array([self.q_map_[a] for a in self.alphas], dtype=np.float64)
        c_arr = np.array([self.cvar_map_[a] for a in self.alphas], dtype=np.float64)
        return {
            "cal_z_mu": self.z_mu_,
            "cal_z_sd": self.z_sd_,
            "cal_w": self.w_,
            "cal_b": np.array([self.b_], dtype=np.float64),
            "cal_sigma_bounds": np.array([self.sigma_min, self.sigma_max], dtype=np.float64),
            "cal_n_cal": np.array([self.n_cal_], dtype=np.int64),
            "cal_alphas": alphas_arr,
            "cal_q": q_arr,
            "cal_cvar": c_arr,
        }

    @classmethod
    def from_arrays(cls, arrs: Mapping[str, np.ndarray]) -> "ConformalCVaRCalibrator":
        alphas = tuple(float(a) for a in np.asarray(arrs["cal_alphas"], dtype=np.float64))
        bounds = np.asarray(arrs["cal_sigma_bounds"], dtype=np.float64)
        obj = cls(alphas=alphas, sigma_min=float(bounds[0]), sigma_max=float(bounds[1]))
        obj.z_mu_ = np.asarray(arrs["cal_z_mu"], dtype=np.float64)
        obj.z_sd_ = np.asarray(arrs["cal_z_sd"], dtype=np.float64)
        obj.w_ = np.asarray(arrs["cal_w"], dtype=np.float64)
        obj.b_ = float(np.asarray(arrs["cal_b"], dtype=np.float64).ravel()[0])
        obj.n_cal_ = int(np.asarray(arrs["cal_n_cal"], dtype=np.int64).ravel()[0])
        q_arr = np.asarray(arrs["cal_q"], dtype=np.float64)
        c_arr = np.asarray(arrs["cal_cvar"], dtype=np.float64)
        obj.q_map_ = {a: float(q_arr[i]) for i, a in enumerate(alphas)}
        obj.cvar_map_ = {a: float(c_arr[i]) for i, a in enumerate(alphas)}
        return obj


# ==============================================================================
# RAPTOR / Neural-Fly Online Dual-Channel In-Context Adapter
# ==============================================================================
class OnlineAeroDwellAdapter:
    """
    Zero-gradient dual-channel online in-context adapter for unseen drones,
    unseen provinces, ground crews, or degraded batteries.

    Maintains two physically coupled online latent states:
      - `delta_dwell_s_ema`: additive hover/rigging dwell time shift (s),
        which simultaneously shifts cycle time AND hover energy via `p_hov_w`.
      - `alpha_power_ema`: multiplicative aerodynamic / air-density / battery
        power efficiency factor applied to dwell-adjusted lap energy.

    Uses a Bayesian-shrunk recursive EMA step size:
        lr_t = max(min_lr, 1.0 / (t + prior_n))
    so K=0 is exact zero-shot, K=1..5 rapidly eliminates systematic domain bias
    without overfitting single-lap noise, and t > 5 tracks slow drift online.
    """

    def __init__(
        self,
        prior_n_power: float = 2.5,
        prior_n_dwell: float = 2.5,
        min_lr: float = 0.15,
        alpha_clip: Tuple[float, float] = (0.65, 1.65),
        dwell_clip: Tuple[float, float] = (-35.0, 75.0),
        adapt_sigma: bool = False,
        prior_n_sigma: float = 5.0,
        sigma_scale_clip: Tuple[float, float] = (0.85, 2.00),
    ):
        self.prior_n_power = float(prior_n_power)
        self.prior_n_dwell = float(prior_n_dwell)
        self.min_lr = float(min_lr)
        self.alpha_clip = (float(alpha_clip[0]), float(alpha_clip[1]))
        self.dwell_clip = (float(dwell_clip[0]), float(dwell_clip[1]))
        self.adapt_sigma = bool(adapt_sigma)
        self.prior_n_sigma = float(prior_n_sigma)
        self.sigma_scale_clip = (float(sigma_scale_clip[0]), float(sigma_scale_clip[1]))

        self.alpha_power_ema: float = 1.0
        self.delta_dwell_s_ema: float = 0.0
        self.sigma_scale_ema: float = 1.0
        self.n_updates: int = 0

    def reset(self) -> "OnlineAeroDwellAdapter":
        self.alpha_power_ema = 1.0
        self.delta_dwell_s_ema = 0.0
        self.sigma_scale_ema = 1.0
        self.n_updates = 0
        return self

    def copy(self) -> "OnlineAeroDwellAdapter":
        clone = OnlineAeroDwellAdapter(
            prior_n_power=self.prior_n_power,
            prior_n_dwell=self.prior_n_dwell,
            min_lr=self.min_lr,
            alpha_clip=self.alpha_clip,
            dwell_clip=self.dwell_clip,
            adapt_sigma=self.adapt_sigma,
            prior_n_sigma=self.prior_n_sigma,
            sigma_scale_clip=self.sigma_scale_clip,
        )
        clone.alpha_power_ema = self.alpha_power_ema
        clone.delta_dwell_s_ema = self.delta_dwell_s_ema
        clone.sigma_scale_ema = self.sigma_scale_ema
        clone.n_updates = self.n_updates
        return clone

    def state_dict(self) -> Dict[str, float]:
        return {
            "alpha_power_ema": float(self.alpha_power_ema),
            "delta_dwell_s_ema": float(self.delta_dwell_s_ema),
            "sigma_scale_ema": float(self.sigma_scale_ema),
            "n_updates": float(self.n_updates),
        }

    def update(
        self,
        obs_soc_drop_pp: float,
        obs_lap_time_s: float,
        base_e_wh: float,
        base_lap_time_s: float,
        p_hov_w: float,
        soc_start_lap: float,
        target_spec: Mapping[str, float],
        physics_params: Mapping[str, float],
        pre_dsoc_pred: Optional[float] = None,
        pre_sigma_hat: Optional[float] = None,
    ) -> Dict[str, float]:
        """Ingest one completed lap and update `[alpha_power_ema, delta_dwell_s_ema]`."""
        self.n_updates += 1
        t = float(self.n_updates)

        lr_d = max(self.min_lr, 1.0 / (t + self.prior_n_dwell))
        lr_p = max(self.min_lr, 1.0 / (t + self.prior_n_power))

        # 1. Dwell / cycle-time offset update (Huber-clipped against maiden-flight outliers)
        dwell_obs = float(np.clip(float(obs_lap_time_s) - float(base_lap_time_s), -40.0, 65.0))
        self.delta_dwell_s_ema = float(
            np.clip(
                (1.0 - lr_d) * self.delta_dwell_s_ema + lr_d * dwell_obs,
                self.dwell_clip[0],
                self.dwell_clip[1],
            )
        )

        # 2. Direct aerodynamic/battery energy scaling update (decoupled from ground-idle dwell
        #    so rigging idle time never double-counts phantom full-loaded hover power)
        soc0 = float(np.clip(soc_start_lap, 1.0, 100.0))
        soc1 = float(np.clip(soc0 - float(obs_soc_drop_pp), 0.0, soc0))
        e_obs_wh = float(
            soc_drop_to_wh_lipo(
                np.array([soc0]),
                np.array([soc1]),
                float(target_spec["nominal_kwh"]),
                float(physics_params["w_hi_ref_wh_per_pp"]),
                float(physics_params["w_lo_ref_wh_per_pp"]),
                ref_kwh=2.1525,
                soc_knee=55.0,
            )[0]
        )
        ratio_obs = float(np.clip(e_obs_wh / max(float(base_e_wh), 15.0), self.alpha_clip[0], self.alpha_clip[1]))
        self.alpha_power_ema = float(
            np.clip(
                (1.0 - lr_p) * self.alpha_power_ema + lr_p * ratio_obs,
                self.alpha_clip[0],
                self.alpha_clip[1],
            )
        )

        # 3. Optional online heteroscedastic residual-scale tracking (strongly shrunk to 1.0)
        if self.adapt_sigma and pre_dsoc_pred is not None and pre_sigma_hat is not None:
            lr_s = max(0.10, 1.0 / (t + self.prior_n_sigma))
            norm_abs = abs(float(obs_soc_drop_pp) - float(pre_dsoc_pred)) / max(float(pre_sigma_hat), 0.5)
            # For Laplace(0, sigma), E[|r|/sigma] = 1.0
            norm_abs = float(np.clip(norm_abs, 0.3, 3.0))
            self.sigma_scale_ema = float(
                np.clip(
                    (1.0 - lr_s) * self.sigma_scale_ema + lr_s * norm_abs,
                    self.sigma_scale_clip[0],
                    self.sigma_scale_clip[1],
                )
            )

        return self.state_dict()

    def apply(
        self,
        base_pred: Mapping[str, np.ndarray],
        loaded_kg: np.ndarray,
        soc_start_lap: np.ndarray,
        target_spec: Mapping[str, float],
        physics_params: Mapping[str, float],
        X_pi: Optional[np.ndarray] = None,
        calibrator: Optional[ConformalCVaRCalibrator] = None,
    ) -> Dict[str, np.ndarray]:
        """Apply current `[alpha_power_ema, delta_dwell_s_ema]` to base predictions."""
        q = np.asarray(loaded_kg, dtype=np.float64)
        soc0 = np.asarray(soc_start_lap, dtype=np.float64)
        tau_base = np.asarray(base_pred["lap_time_s"], dtype=np.float64)
        e_base = np.asarray(base_pred["e_wh"], dtype=np.float64)
        p_hov = np.asarray(base_pred["p_hov_w"], dtype=np.float64)

        tau_adapt = np.maximum(tau_base + self.delta_dwell_s_ema, 15.0)
        e_adapt = np.maximum(self.alpha_power_ema * e_base, 10.0)
        dsoc_adapt = soc_drop_lipo(
            e_adapt,
            soc0,
            float(target_spec["nominal_kwh"]),
            float(physics_params["w_hi_ref_wh_per_pp"]),
            float(physics_params["w_lo_ref_wh_per_pp"]),
            ref_kwh=2.1525,
            soc_knee=55.0,
        )
        prod_adapt = (q / 1000.0) * (3600.0 / tau_adapt)

        out: Dict[str, np.ndarray] = dict(base_pred)
        out["lap_time_s"] = tau_adapt
        out["e_wh"] = e_adapt
        out["soc_drop_pp"] = dsoc_adapt
        out["prod_t_h"] = prod_adapt
        out["alpha_power_ema"] = np.full_like(dsoc_adapt, self.alpha_power_ema)
        out["delta_dwell_s_ema"] = np.full_like(dsoc_adapt, self.delta_dwell_s_ema)

        if calibrator is not None and X_pi is not None:
            risk = calibrator.predict_risk_bounds(dsoc_adapt, X_pi, sigma_mult=self.sigma_scale_ema)
            out.update(risk)
        return out


# ==============================================================================
# Flight-Grouped Split Helper (Zero Sortie Leakage)
# ==============================================================================
def flight_grouped_train_cal_split(
    df: Any,
    cal_frac: float = 0.20,
    seed: int = 42,
    group_col: str = "rid",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean `(train_mask, cal_mask)` grouped strictly by flight ID (`rid`)."""
    rids = np.asarray(df[group_col])
    uniq = np.array(sorted(set(rids.tolist())))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_cal = max(1, int(round(len(uniq) * cal_frac)))
    if n_cal >= len(uniq):
        n_cal = max(1, len(uniq) // 5)
    cal_set = set(uniq[:n_cal].tolist())
    cal_mask = np.array([r in cal_set for r in rids], dtype=bool)
    return ~cal_mask, cal_mask


# ==============================================================================
# Unified End-to-End NeuroBEM + Conformal CVaR Model (Pure-NumPy Inference)
# ==============================================================================
class NeuroBEMConformalAeroModel:
    """
    Complete NeuroBEM-Style Hybrid Physics + Rockafellar-Uryasev Conformal CVaR
    model with pure-NumPy inference and `.npz` persistence (no pickle required).
    """

    def __init__(
        self,
        source_spec: Optional[Mapping[str, float]] = None,
        mlp_hidden: Tuple[int, int] = (32, 16),
        mlp_l2: float = 5.0e-4,
        mlp_epochs: int = 80,
        max_resid: float = 0.40,
        l2_sigma: float = 0.25,
        seed: int = 42,
    ):
        self.source_spec = get_airframe_spec(REF_AIRFRAME if source_spec is None else source_spec)
        self.mlp_hidden = mlp_hidden
        self.mlp_l2 = float(mlp_l2)
        self.mlp_epochs = int(mlp_epochs)
        self.max_resid = float(max_resid)
        self.l2_sigma = float(l2_sigma)
        self.seed = int(seed)

        self.physics_params_: Dict[str, float] = {}
        self.residual_mlp_: Optional[ZeroMeanResidualMLP] = None
        self.calibrator_: Optional[ConformalCVaRCalibrator] = None
        self.train_meta_: Dict[str, Any] = {}

    @staticmethod
    def _extract_lap_is_first(df: Any) -> np.ndarray:
        if hasattr(df, "columns") and "lap_is_first" in df.columns:
            return np.asarray(df["lap_is_first"], dtype=np.float64)
        if hasattr(df, "columns") and "lap_idx" in df.columns:
            return (np.asarray(df["lap_idx"], dtype=np.int64) == 0).astype(np.float64)
        return np.zeros(len(df["d_m"]), dtype=np.float64)

    def _fit_backbone(self, df_tr: Any, target_specs_per_row: Optional[List[Dict[str, float]]] = None) -> None:
        """Fit the Momentum Theory backbone on the training split."""
        if target_specs_per_row is None:
            mom = MomentumPhysicsModel(self.source_spec).fit(df_tr)
            self.physics_params_ = {k: float(v) for k, v in mom.params_.items()}
        else:
            # Multi-airframe training (used only in Exp 1B data-scale learning curves)
            from scipy.optimize import minimize

            d = np.asarray(df_tr["d_m"], dtype=np.float64)
            dh = np.asarray(df_tr["dh_m"], dtype=np.float64)
            d3d = np.hypot(d, dh)
            ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
            ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)
            q = np.asarray(df_tr["loaded_kg"], dtype=np.float64)
            tau_obs = np.asarray(df_tr["lap_time_s"], dtype=np.float64)
            soc0 = np.asarray(df_tr["soc_start_lap"], dtype=np.float64)
            dsoc_obs = np.asarray(df_tr["soc_drop_pp"], dtype=np.float64)

            m_e = np.array([s["empty_kg"] for s in target_specs_per_row], dtype=np.float64)
            cap = np.array([s["cap_kg"] for s in target_specs_per_row], dtype=np.float64)
            A_sc = np.array([s["rotor_disc_scale"] for s in target_specs_per_row], dtype=np.float64)
            e_nom = np.array([s["nominal_kwh"] for s in target_specs_per_row], dtype=np.float64)
            v_c = np.array([s["v_cruise"] for s in target_specs_per_row], dtype=np.float64)
            v_v = np.array([s["v_vert"] for s in target_specs_per_row], dtype=np.float64)

            r_vc = float(self.source_spec["v_cruise"]) / v_c
            r_vv = float(self.source_spec["v_vert"]) / v_v
            lf = q / cap - 0.78

            X_t = np.column_stack([
                np.ones_like(d),
                r_vc * (d3d / 300.0),
                r_vv * (ex_dhp / 100.0),
                r_vv * (ex_dhn / 100.0),
                lf,
            ])

            def loss_tau(b: np.ndarray) -> float:
                return huber_loss(X_t @ b - tau_obs, delta=25.0)

            res_t = minimize(
                loss_tau,
                x0=np.array([48.0, 58.0, 18.0, 15.0, 10.0]),
                method="L-BFGS-B",
                bounds=[(15.0, 120.0), (20.0, 140.0), (0.0, 60.0), (0.0, 60.0), (-20.0, 60.0)],
            )
            tau_0, c_d, c_dhp, c_dhn, c_lf = [float(v) for v in res_t.x]

            tau_hov_tr = np.maximum(tau_0 + c_lf * lf, 10.0)
            tau_trn_tr = np.maximum(
                c_d * r_vc * (d3d / 300.0)
                + c_dhp * r_vv * (ex_dhp / 100.0)
                + c_dhn * r_vv * (ex_dhn / 100.0),
                1.0,
            )

            abs_dh = np.abs(dh)
            m_climb = np.where(dh >= 0.0, m_e + q, m_e)
            m_desc = np.where(dh >= 0.0, m_e, m_e + q)
            w_climb_wh = m_climb * G_ACCEL * abs_dh / 3600.0
            w_desc_wh = m_desc * G_ACCEL * abs_dh / 3600.0
            w_hi_ref = 20.40
            scale_kwh = e_nom / 2.1525
            b_clip = np.clip(soc0, 0.0, 100.0)
            pp_above = np.maximum(b_clip - 55.0, 0.0)

            def predict_dsoc_multi(p: np.ndarray) -> np.ndarray:
                k_hov, k_trn, f_L, c_climb, c_desc, r_sag = p
                phi = (f_L * (m_e + q) ** 1.5 + (1.0 - f_L) * (m_e ** 1.5)) / np.sqrt(A_sc)
                e_wh = (
                    (k_hov * tau_hov_tr + k_trn * tau_trn_tr) * phi / 3600.0
                    + c_climb * w_climb_wh
                    + c_desc * w_desc_wh
                )
                e_wh = np.maximum(e_wh, 10.0)
                w_hi = w_hi_ref * scale_kwh
                w_lo = (w_hi_ref * r_sag) * scale_kwh
                e_to_knee = pp_above * w_hi
                return np.where(e_wh <= e_to_knee, e_wh / w_hi, pp_above + (e_wh - e_to_knee) / w_lo)

            def loss_energy(p: np.ndarray) -> float:
                return huber_loss(predict_dsoc_multi(p) - dsoc_obs, delta=4.0)

            res_e = minimize(
                loss_energy,
                x0=np.array([7.5, 9.5, 0.55, 1.8, 0.0, 0.88]),
                method="L-BFGS-B",
                bounds=[
                    (3.0, 18.0),
                    (3.0, 22.0),
                    (0.40, 0.80),
                    (0.8, 3.5),
                    (-0.8, 1.2),
                    (0.75, 1.00),
                ],
            )
            k_hov, k_trn, f_L, c_climb, c_desc, r_sag = [float(v) for v in res_e.x]
            self.physics_params_ = {
                "tau_0": tau_0,
                "c_d": c_d,
                "c_dhp": c_dhp,
                "c_dhn": c_dhn,
                "c_lf": c_lf,
                "k_hov_w_per_kg15": k_hov,
                "k_trn_w_per_kg15": k_trn,
                "f_loaded_frac": f_L,
                "c_climb_inv_eta": c_climb,
                "c_desc": c_desc,
                "w_hi_ref_wh_per_pp": w_hi_ref,
                "w_lo_ref_wh_per_pp": w_hi_ref * r_sag,
                "r_sag": r_sag,
            }

    def _predict_backbone_multi(self, df: Any, airframes: Optional[np.ndarray] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Run Momentum backbone + Buckingham-Pi extraction across single or mixed airframes."""
        d = np.asarray(df["d_m"], dtype=np.float64)
        dh = np.asarray(df["dh_m"], dtype=np.float64)
        q = np.asarray(df["loaded_kg"], dtype=np.float64)
        soc0 = np.asarray(df["soc_start_lap"], dtype=np.float64)
        is_first = self._extract_lap_is_first(df)

        if airframes is None:
            mom = momentum_predict_arrays(self.physics_params_, self.source_spec, self.source_spec, d, dh, q, soc0)
            X_pi = extract_buckingham_pi_features(d, dh, q, is_first, mom["lap_time_s"], self.source_spec, self.source_spec)
            return mom, X_pi

        n = len(d)
        mom_out = {
            k: np.empty(n, dtype=np.float64)
            for k in ("lap_time_s", "soc_drop_pp", "prod_t_h", "e_wh", "tau_hov", "tau_trn", "p_hov_w")
        }
        X_pi = np.empty((n, len(BUCKINGHAM_PI_FEATURES)), dtype=np.float64)
        af_arr = np.asarray(airframes)
        for af in np.unique(af_arr):
            mask = af_arr == af
            spec = get_airframe_spec(str(af))
            sub = momentum_predict_arrays(
                self.physics_params_, self.source_spec, spec, d[mask], dh[mask], q[mask], soc0[mask]
            )
            for k in mom_out:
                mom_out[k][mask] = sub[k]
            X_pi[mask] = extract_buckingham_pi_features(
                d[mask], dh[mask], q[mask], is_first[mask], sub["lap_time_s"], spec, self.source_spec
            )
        return mom_out, X_pi

    def fit(
        self,
        df: Any,
        cal_frac: float = 0.20,
        seed: Optional[int] = None,
        multi_airframe: bool = False,
    ) -> "NeuroBEMConformalAeroModel":
        """
        Fit strictly with an internal flight-grouped (train / cal) split.
        For Exp 1A (strict T100-only zero-leakage), pass `df = df_t100` with `multi_airframe=False`.
        For Exp 1B (multi-airframe learning curves), pass `multi_airframe=True`.
        """
        use_seed = self.seed if seed is None else int(seed)
        tr_mask, cal_mask = flight_grouped_train_cal_split(df, cal_frac=cal_frac, seed=use_seed)
        df_tr = df.iloc[np.where(tr_mask)[0]].reset_index(drop=True)
        df_cal = df.iloc[np.where(cal_mask)[0]].reset_index(drop=True)

        # 1. Fit Momentum Theory backbone ONLY on train split
        if multi_airframe and "drone_type" in df_tr.columns:
            tr_afs = df_tr["drone_type"].astype(str).to_numpy()
            cal_afs = df_cal["drone_type"].astype(str).to_numpy()
            tr_specs = [get_airframe_spec(a) for a in tr_afs]
            self._fit_backbone(df_tr, target_specs_per_row=tr_specs)
            mom_tr, X_pi_tr = self._predict_backbone_multi(df_tr, tr_afs)
            mom_cal, X_pi_cal = self._predict_backbone_multi(df_cal, cal_afs)
        else:
            tr_afs = None
            cal_afs = None
            self._fit_backbone(df_tr, target_specs_per_row=None)
            mom_tr, X_pi_tr = self._predict_backbone_multi(df_tr, None)
            mom_cal, X_pi_cal = self._predict_backbone_multi(df_cal, None)

        # 2. Compute dimensionless fractional targets on train split ONLY
        soc0_tr = np.asarray(df_tr["soc_start_lap"], dtype=np.float64)
        dsoc_obs_tr = np.asarray(df_tr["soc_drop_pp"], dtype=np.float64)
        tau_obs_tr = np.asarray(df_tr["lap_time_s"], dtype=np.float64)

        if tr_afs is None:
            e_obs_tr = soc_drop_to_wh_lipo(
                soc0_tr,
                np.maximum(soc0_tr - dsoc_obs_tr, 0.0),
                float(self.source_spec["nominal_kwh"]),
                self.physics_params_["w_hi_ref_wh_per_pp"],
                self.physics_params_["w_lo_ref_wh_per_pp"],
                ref_kwh=2.1525,
                soc_knee=55.0,
            )
        else:
            e_obs_tr = np.empty(len(df_tr), dtype=np.float64)
            for af in np.unique(tr_afs):
                m = tr_afs == af
                sp = get_airframe_spec(str(af))
                e_obs_tr[m] = soc_drop_to_wh_lipo(
                    soc0_tr[m],
                    np.maximum(soc0_tr[m] - dsoc_obs_tr[m], 0.0),
                    float(sp["nominal_kwh"]),
                    self.physics_params_["w_hi_ref_wh_per_pp"],
                    self.physics_params_["w_lo_ref_wh_per_pp"],
                    ref_kwh=2.1525,
                    soc_knee=55.0,
                )

        delta_e_tr = np.clip((e_obs_tr - mom_tr["e_wh"]) / np.maximum(mom_tr["e_wh"], 10.0), -0.65, 0.85)
        delta_tau_tr = np.clip((tau_obs_tr - mom_tr["lap_time_s"]) / np.maximum(mom_tr["lap_time_s"], 10.0), -0.65, 0.85)
        y_res_tr = np.column_stack([delta_e_tr, delta_tau_tr])

        # 3. Fit Zero-Mean L2-Regularized Residual MLP on train split ONLY
        self.residual_mlp_ = ZeroMeanResidualMLP(
            hidden=self.mlp_hidden,
            l2=self.mlp_l2,
            max_resid=self.max_resid,
            epochs=self.mlp_epochs,
            seed=use_seed,
        ).fit(X_pi_tr, y_res_tr)

        # 4. Predict hybrid energy & SOC on train & cal splits
        res_tr = self.residual_mlp_.predict(X_pi_tr)
        e_hat_tr = np.maximum(mom_tr["e_wh"] * (1.0 + res_tr[:, 0]), 10.0)
        dsoc_hat_tr = self._wh_to_dsoc_multi(e_hat_tr, soc0_tr, tr_afs)

        res_cal = self.residual_mlp_.predict(X_pi_cal)
        e_hat_cal = np.maximum(mom_cal["e_wh"] * (1.0 + res_cal[:, 0]), 10.0)
        soc0_cal = np.asarray(df_cal["soc_start_lap"], dtype=np.float64)
        dsoc_hat_cal = self._wh_to_dsoc_multi(e_hat_cal, soc0_cal, cal_afs)
        dsoc_obs_cal = np.asarray(df_cal["soc_drop_pp"], dtype=np.float64)

        # 5. Fit heteroscedastic scale on train residuals, calibrate split conformal + RU CVaR on cal split!
        self.calibrator_ = ConformalCVaRCalibrator(l2_sigma=self.l2_sigma)
        self.calibrator_.fit_scale(dsoc_obs_tr, dsoc_hat_tr, X_pi_tr)
        self.calibrator_.calibrate(dsoc_obs_cal, dsoc_hat_cal, X_pi_cal)

        self.train_meta_ = {
            "n_total": int(len(df)),
            "n_train": int(len(df_tr)),
            "n_cal": int(len(df_cal)),
            "cal_frac": float(cal_frac),
            "seed": int(use_seed),
            "multi_airframe": bool(multi_airframe),
            "features": list(BUCKINGHAM_PI_FEATURES),
            "q_map": {str(int(round(a * 100))): float(v) for a, v in self.calibrator_.q_map_.items()},
            "cvar_map": {str(int(round(a * 100))): float(v) for a, v in self.calibrator_.cvar_map_.items()},
            "cal_resid_stats": self.calibrator_.cal_resid_stats_,
        }
        return self

    def _wh_to_dsoc_multi(
        self,
        e_wh: np.ndarray,
        soc0: np.ndarray,
        airframes: Optional[np.ndarray],
    ) -> np.ndarray:
        if airframes is None:
            return soc_drop_lipo(
                e_wh,
                soc0,
                float(self.source_spec["nominal_kwh"]),
                self.physics_params_["w_hi_ref_wh_per_pp"],
                self.physics_params_["w_lo_ref_wh_per_pp"],
                ref_kwh=2.1525,
                soc_knee=55.0,
            )
        out = np.empty(len(e_wh), dtype=np.float64)
        for af in np.unique(airframes):
            m = airframes == af
            sp = get_airframe_spec(str(af))
            out[m] = soc_drop_lipo(
                e_wh[m],
                soc0[m],
                float(sp["nominal_kwh"]),
                self.physics_params_["w_hi_ref_wh_per_pp"],
                self.physics_params_["w_lo_ref_wh_per_pp"],
                ref_kwh=2.1525,
                soc_knee=55.0,
            )
        return out

    def predict_arrays(
        self,
        d_m: np.ndarray,
        dh_m: np.ndarray,
        loaded_kg: np.ndarray,
        soc_start_lap: np.ndarray,
        target_spec: Union[str, Mapping[str, float]],
        lap_is_first: Optional[np.ndarray] = None,
        adapter: Optional[OnlineAeroDwellAdapter] = None,
    ) -> Dict[str, np.ndarray]:
        """Pure-NumPy vectorized inference for a single target airframe."""
        if self.residual_mlp_ is None or self.calibrator_ is None:
            raise RuntimeError("Model must be fitted or loaded before predict_arrays().")
        spec = get_airframe_spec(target_spec)
        d = np.asarray(d_m, dtype=np.float64)
        dh = np.asarray(dh_m, dtype=np.float64)
        q = np.asarray(loaded_kg, dtype=np.float64)
        soc0 = np.asarray(soc_start_lap, dtype=np.float64)
        is_first = np.zeros_like(d) if lap_is_first is None else np.asarray(lap_is_first, dtype=np.float64)

        mom = momentum_predict_arrays(self.physics_params_, self.source_spec, spec, d, dh, q, soc0)
        X_pi = extract_buckingham_pi_features(d, dh, q, is_first, mom["lap_time_s"], spec, self.source_spec)
        res = self.residual_mlp_.predict(X_pi)
        delta_e = res[:, 0]
        delta_tau = res[:, 1]

        e_base = np.maximum(mom["e_wh"] * (1.0 + delta_e), 10.0)
        tau_base = np.maximum(mom["lap_time_s"] * (1.0 + delta_tau), 15.0)
        dsoc_base = soc_drop_lipo(
            e_base,
            soc0,
            float(spec["nominal_kwh"]),
            self.physics_params_["w_hi_ref_wh_per_pp"],
            self.physics_params_["w_lo_ref_wh_per_pp"],
            ref_kwh=2.1525,
            soc_knee=55.0,
        )
        prod_base = (q / 1000.0) * (3600.0 / tau_base)

        base_out: Dict[str, np.ndarray] = {
            "lap_time_s": tau_base,
            "soc_drop_pp": dsoc_base,
            "prod_t_h": prod_base,
            "e_wh": e_base,
            "e_mom_wh": mom["e_wh"],
            "tau_mom_s": mom["lap_time_s"],
            "p_hov_w": mom["p_hov_w"],
            "delta_e": delta_e,
            "delta_tau": delta_tau,
        }

        if adapter is not None:
            return adapter.apply(
                base_pred=base_out,
                loaded_kg=q,
                soc_start_lap=soc0,
                target_spec=spec,
                physics_params=self.physics_params_,
                X_pi=X_pi,
                calibrator=self.calibrator_,
            )

        risk = self.calibrator_.predict_risk_bounds(dsoc_base, X_pi, sigma_mult=1.0)
        base_out.update(risk)
        return base_out

    def predict(
        self,
        df: Any,
        target_spec: Union[str, Mapping[str, float]],
        adapter: Optional[OnlineAeroDwellAdapter] = None,
    ) -> Dict[str, np.ndarray]:
        """DataFrame / mapping convenience wrapper around `predict_arrays()`."""
        return self.predict_arrays(
            d_m=np.asarray(df["d_m"], dtype=np.float64),
            dh_m=np.asarray(df["dh_m"], dtype=np.float64),
            loaded_kg=np.asarray(df["loaded_kg"], dtype=np.float64),
            soc_start_lap=np.asarray(df["soc_start_lap"], dtype=np.float64),
            target_spec=target_spec,
            lap_is_first=self._extract_lap_is_first(df),
            adapter=adapter,
        )

    def predict_multi_airframe(
        self,
        df: Any,
        airframe_col: str = "drone_type",
    ) -> Dict[str, np.ndarray]:
        """Pure-NumPy batch prediction across rows spanning multiple airframes."""
        afs = np.asarray(df[airframe_col].astype(str))
        n = len(afs)
        out: Optional[Dict[str, np.ndarray]] = None
        for af in np.unique(afs):
            mask = afs == af
            sub_df = df.iloc[np.where(mask)[0]]
            sub_pred = self.predict(sub_df, target_spec=str(af), adapter=None)
            if out is None:
                out = {k: np.empty(n, dtype=np.float64) for k in sub_pred}
            for k, v in sub_pred.items():
                out[k][mask] = v
        assert out is not None
        return out

    def predict_single(
        self,
        d_m: float,
        dh_m: float,
        loaded_kg: float,
        soc_start_lap: float,
        target_spec: Union[str, Mapping[str, float]],
        lap_is_first: bool = False,
        adapter: Optional[OnlineAeroDwellAdapter] = None,
    ) -> Dict[str, float]:
        """Sub-millisecond scalar real-flight prediction helper."""
        res = self.predict_arrays(
            d_m=np.array([d_m], dtype=np.float64),
            dh_m=np.array([dh_m], dtype=np.float64),
            loaded_kg=np.array([loaded_kg], dtype=np.float64),
            soc_start_lap=np.array([soc_start_lap], dtype=np.float64),
            target_spec=target_spec,
            lap_is_first=np.array([1.0 if lap_is_first else 0.0], dtype=np.float64),
            adapter=adapter,
        )
        return {k: float(v[0]) for k, v in res.items()}

    def save_npz(self, path: Union[str, Path]) -> Path:
        """Save all model parameters to a pickle-free `.npz` archive."""
        if self.residual_mlp_ is None or self.calibrator_ is None:
            raise RuntimeError("Cannot save unfitted NeuroBEMConformalAeroModel.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {}
        payload.update(self.residual_mlp_.to_arrays())
        payload.update(self.calibrator_.to_arrays())
        meta = {
            "source_spec": self.source_spec,
            "physics_params": self.physics_params_,
            "train_meta": self.train_meta_,
            "mlp_hidden": list(self.mlp_hidden),
            "mlp_l2": self.mlp_l2,
            "max_resid": self.max_resid,
            "l2_sigma": self.l2_sigma,
            "seed": self.seed,
        }
        meta_bytes = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        payload["meta_json_utf8"] = meta_bytes
        np.savez(str(out_path), **payload)
        return out_path

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "NeuroBEMConformalAeroModel":
        """Load model parameters from `.npz` with `allow_pickle=False`."""
        with np.load(str(path), allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
        meta_str = bytes(arrs["meta_json_utf8"].tolist()).decode("utf-8")
        meta = json.loads(meta_str)
        obj = cls(
            source_spec=meta["source_spec"],
            mlp_hidden=(int(meta["mlp_hidden"][0]), int(meta["mlp_hidden"][1])),
            mlp_l2=float(meta["mlp_l2"]),
            max_resid=float(meta["max_resid"]),
            l2_sigma=float(meta["l2_sigma"]),
            seed=int(meta["seed"]),
        )
        obj.physics_params_ = {k: float(v) for k, v in meta["physics_params"].items()}
        obj.train_meta_ = dict(meta.get("train_meta", {}))
        obj.residual_mlp_ = ZeroMeanResidualMLP.from_arrays(arrs)
        obj.calibrator_ = ConformalCVaRCalibrator.from_arrays(arrs)
        return obj


# ==============================================================================
# Risk & Calibration Evaluation Metrics (Pinball, TVR, RU-ESCE, Tail Recall)
# ==============================================================================
def pinball_loss(y_true: np.ndarray, y_quantile: np.ndarray, alpha: float) -> float:
    """Standard quantile / check pinball loss at level `alpha`."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_quantile, dtype=np.float64)
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def compute_tail_risk_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    var_95: np.ndarray,
    cvar_95: np.ndarray,
    var_99: np.ndarray,
    cvar_99: np.ndarray,
    tau_true: Optional[np.ndarray] = None,
    tau_pred: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Comprehensive point accuracy + tail-risk calibration metrics:
      - Point: MAE, RMSE, MAPE %, R^2, Bias % (for soc_drop_pp and optional tau_s)
      - Pinball Loss@95 / @99 (on VaR_alpha)
      - Empirical Tail Violation Rate: TVR@95, TVR@99 (% of laps exceeding VaR_alpha)
      - Rockafellar-Uryasev Expected Shortfall Calibration Error:
          ESCE@alpha = |mean(CVaR_alpha) - mean(VaR_alpha + max(y - VaR_alpha, 0)/(1 - alpha))|
      - Conditional Exceedance ES Error (diagnostic where exceedances > 0)
      - Rockafellar-Uryasev Upper Bound Objective RU@95, RU@99
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    v95 = np.asarray(var_95, dtype=np.float64)
    c95 = np.asarray(cvar_95, dtype=np.float64)
    v99 = np.asarray(var_99, dtype=np.float64)
    c99 = np.asarray(cvar_99, dtype=np.float64)

    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err * err)))
    mape = float(np.mean(abs_err / np.maximum(np.abs(yt), 1e-6)) * 100.0)
    mean_bias_pct = float((np.mean(yp) - np.mean(yt)) / max(float(np.mean(yt)), 1e-6) * 100.0)
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    # Tail risk metrics at 95% and 99%
    pb95 = pinball_loss(yt, v95, 0.95)
    pb99 = pinball_loss(yt, v99, 0.99)
    exc95 = yt > v95
    exc99 = yt > v99
    tvr95 = float(np.mean(exc95) * 100.0)
    tvr99 = float(np.mean(exc99) * 100.0)

    ru95_sample = v95 + np.maximum(yt - v95, 0.0) / 0.05
    ru99_sample = v99 + np.maximum(yt - v99, 0.0) / 0.01
    ru95 = float(np.mean(ru95_sample))
    ru99 = float(np.mean(ru99_sample))

    esce95 = float(abs(float(np.mean(c95)) - ru95))
    esce99 = float(abs(float(np.mean(c99)) - ru99))

    esce_cond95 = float(abs(float(np.mean(c95[exc95])) - float(np.mean(yt[exc95])))) if np.any(exc95) else float("nan")
    esce_cond99 = float(abs(float(np.mean(c99[exc99])) - float(np.mean(yt[exc99])))) if np.any(exc99) else float("nan")

    out: Dict[str, float] = {
        "n_laps": int(len(yt)),
        "soc_mae_pp": round(mae, 4),
        "soc_rmse_pp": round(rmse, 4),
        "soc_mape_pct": round(mape, 2),
        "soc_r2": round(r2, 4),
        "soc_bias_pct": round(mean_bias_pct, 2),
        "pinball_95": round(pb95, 4),
        "pinball_99": round(pb99, 4),
        "tvr_95_pct": round(tvr95, 3),
        "tvr_99_pct": round(tvr99, 3),
        "esce_95": round(esce95, 4),
        "esce_99": round(esce99, 4),
        "esce_cond_95": round(esce_cond95, 4) if math.isfinite(esce_cond95) else None,  # type: ignore[dict-item]
        "esce_cond_99": round(esce_cond99, 4) if math.isfinite(esce_cond99) else None,  # type: ignore[dict-item]
        "ru_obj_95": round(ru95, 4),
        "ru_obj_99": round(ru99, 4),
        "mean_var_95": round(float(np.mean(v95)), 3),
        "mean_cvar_95": round(float(np.mean(c95)), 3),
        "mean_var_99": round(float(np.mean(v99)), 3),
        "mean_cvar_99": round(float(np.mean(c99)), 3),
        "cvar_exceed_95_pct": round(float(np.mean(yt > c95) * 100.0), 3),
        "cvar_exceed_99_pct": round(float(np.mean(yt > c99) * 100.0), 3),
    }
    if tau_true is not None and tau_pred is not None:
        tt = np.asarray(tau_true, dtype=np.float64)
        tp = np.asarray(tau_pred, dtype=np.float64)
        out["tau_mae_s"] = round(float(np.mean(np.abs(tp - tt))), 3)
        out["tau_mape_pct"] = round(float(np.mean(np.abs(tp - tt) / np.maximum(np.abs(tt), 1e-6)) * 100.0), 2)
        out["tau_bias_pct"] = round(float((np.mean(tp) - np.mean(tt)) / max(float(np.mean(tt)), 1e-6) * 100.0), 2)
    return out
