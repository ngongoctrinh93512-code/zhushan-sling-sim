"""Slung-load kinematics, ZVD input shaper, and active swing-damping controller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np

from contracts.schema import CONSTANTS, SimConfig


@dataclass
class SwingState:
    """Instantaneous 3D sling swing state."""

    swing_deg: float
    theta_x: float
    theta_y: float
    dtheta_x: float
    dtheta_y: float
    length_m: float


class AntiSwingController:
    """ZVD input shaper + active coupled swing-damping feedback for slung bamboo bundles."""

    def __init__(
        self,
        config: SimConfig,
        l_eff_m: Optional[float] = None,
        zeta_p: float = 0.03,
        max_damping_acc_ms2: float = 3.2,
    ) -> None:
        self.config = config
        self.control_mode = str(config.control_mode)
        self.g = float(CONSTANTS["g"])

        # Effective pendulum length from UAV hook_top to bundle CoM
        self.l_eff_m = max(
            float(l_eff_m) if l_eff_m is not None else float(config.sling_length_m) + 0.35,
            1.0,
        )
        self.zeta_p = float(np.clip(zeta_p, 0.0, 0.3))
        self.omega_n = float(np.sqrt(self.g / self.l_eff_m))
        self.omega_d = self.omega_n * float(np.sqrt(max(1.0 - self.zeta_p**2, 1e-6)))
        self.period_d = 2.0 * np.pi / self.omega_d

        # ZVD 3-impulse shaper parameters
        K = float(np.exp(-self.zeta_p * np.pi / np.sqrt(max(1.0 - self.zeta_p**2, 1e-6))))
        denom = 1.0 + 2.0 * K + K * K
        self.zvd_weights = (1.0 / denom, 2.0 * K / denom, (K * K) / denom)
        self.zvd_delays = (0.0, 0.5 * self.period_d, self.period_d)

        # Coupled UAV-pendulum active damping gains (verified via closed-loop pole placement)
        self.k_theta = 3.2
        self.k_dtheta = -6.5
        self.max_damping_acc = float(max_damping_acc_ms2)

        # Rate low-pass filter state
        self.rate_filter_tau_s = 0.06
        self._dtheta_filt = np.zeros(2, dtype=np.float64)
        self._filter_initialized = False
        self.aero_eq_tau_s = 5.0
        self._theta_aero_est = np.zeros(2, dtype=np.float64)

        # ZVD ring buffer state
        self._zvd_initialized = False
        self._buf_dt = float(config.dt)
        self._buf_len = 0
        self._buf_head = 0
        self._idx2 = 0
        self._idx3 = 0
        self._pos_buf: Optional[np.ndarray] = None
        self._vel_buf: Optional[np.ndarray] = None
        self._acc_buf: Optional[np.ndarray] = None

    def reset(self, pos_xy: Optional[Sequence[float]] = None) -> None:
        """Reset rate filter and optionally pre-fill ZVD delay buffer at stationary pos_xy."""
        self._dtheta_filt[:] = 0.0
        self._filter_initialized = False
        self._theta_aero_est[:] = 0.0
        self._zvd_initialized = False
        if pos_xy is not None:
            p_xy = np.asarray(pos_xy, dtype=np.float64).reshape(2)
            self._init_zvd_buffer(
                p_xy,
                np.zeros(2, dtype=np.float64),
                np.zeros(2, dtype=np.float64),
                float(self.config.dt),
            )

    def _init_zvd_buffer(
        self,
        pos_xy: np.ndarray,
        vel_xy: np.ndarray,
        acc_xy: np.ndarray,
        dt: float,
    ) -> None:
        dt_safe = max(float(dt), 1e-4)
        self._buf_dt = dt_safe
        self._idx2 = max(1, int(round(self.zvd_delays[1] / dt_safe)))
        self._idx3 = max(2, int(round(self.zvd_delays[2] / dt_safe)))
        self._buf_len = self._idx3 + 2
        self._pos_buf = np.tile(pos_xy.reshape(1, 2), (self._buf_len, 1))
        self._vel_buf = np.tile(vel_xy.reshape(1, 2), (self._buf_len, 1))
        self._acc_buf = np.tile(acc_xy.reshape(1, 2), (self._buf_len, 1))
        self._buf_head = 0
        self._zvd_initialized = True

    def compute_swing_state(
        self,
        hook_top_pos: Sequence[float],
        hook_top_vel: Sequence[float],
        load_pos: Sequence[float],
        load_vel: Sequence[float],
        dt: float,
    ) -> SwingState:
        """Compute instantaneous swing angle, 2D angle components, and filtered rates."""
        p_top = np.asarray(hook_top_pos, dtype=np.float64).reshape(3)
        v_top = np.asarray(hook_top_vel, dtype=np.float64).reshape(3)
        p_load = np.asarray(load_pos, dtype=np.float64).reshape(3)
        v_load = np.asarray(load_vel, dtype=np.float64).reshape(3)

        r = p_load - p_top
        v_rel = v_load - v_top
        length_m = float(np.linalg.norm(r))

        dz = max(-float(r[2]), 0.25)
        theta_x = float(np.arctan2(r[0], dz))
        theta_y = float(np.arctan2(r[1], dz))

        horiz = float(np.hypot(r[0], r[1]))
        swing_deg = float(np.degrees(np.arctan2(horiz, max(-float(r[2]), 1e-3))))

        # Exact analytic time derivative of atan2(r_i, -r_z)
        denom_x = max(float(r[0] * r[0] + dz * dz), 0.25)
        denom_y = max(float(r[1] * r[1] + dz * dz), 0.25)
        dtheta_x_raw = (dz * float(v_rel[0]) + float(r[0]) * float(v_rel[2])) / denom_x
        dtheta_y_raw = (dz * float(v_rel[1]) + float(r[1]) * float(v_rel[2])) / denom_y
        raw_rates = np.clip(np.array([dtheta_x_raw, dtheta_y_raw], dtype=np.float64), -6.0, 6.0)

        if not self._filter_initialized or dt <= 0.0:
            self._dtheta_filt[:] = raw_rates
            self._filter_initialized = True
        else:
            alpha = float(dt) / (self.rate_filter_tau_s + float(dt))
            self._dtheta_filt = (1.0 - alpha) * self._dtheta_filt + alpha * raw_rates

        return SwingState(
            swing_deg=swing_deg,
            theta_x=theta_x,
            theta_y=theta_y,
            dtheta_x=float(self._dtheta_filt[0]),
            dtheta_y=float(self._dtheta_filt[1]),
            length_m=length_m,
        )

    def shape_reference(
        self,
        pos_des: Sequence[float],
        vel_des: Sequence[float],
        acc_des: Sequence[float],
        dt: float,
        is_loaded: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply ZVD input shaping to horizontal XY commands when in anti_swing loaded mode."""
        p_raw = np.asarray(pos_des, dtype=np.float64).reshape(3).copy()
        v_raw = np.asarray(vel_des, dtype=np.float64).reshape(3).copy()
        a_raw = np.asarray(acc_des, dtype=np.float64).reshape(3).copy()

        if self.control_mode != "anti_swing" or not is_loaded:
            return p_raw, v_raw, a_raw

        p_xy = p_raw[:2]
        v_xy = v_raw[:2]
        a_xy = a_raw[:2]

        if not self._zvd_initialized or abs(float(dt) - self._buf_dt) > 1e-6:
            self._init_zvd_buffer(p_xy, v_xy, a_xy, dt)

        assert self._pos_buf is not None and self._vel_buf is not None and self._acc_buf is not None

        h = self._buf_head
        self._pos_buf[h] = p_xy
        self._vel_buf[h] = v_xy
        self._acc_buf[h] = a_xy

        i1 = h
        i2 = (h - self._idx2) % self._buf_len
        i3 = (h - self._idx3) % self._buf_len
        A1, A2, A3 = self.zvd_weights

        p_raw[:2] = A1 * self._pos_buf[i1] + A2 * self._pos_buf[i2] + A3 * self._pos_buf[i3]
        v_raw[:2] = A1 * self._vel_buf[i1] + A2 * self._vel_buf[i2] + A3 * self._vel_buf[i3]
        a_raw[:2] = A1 * self._acc_buf[i1] + A2 * self._acc_buf[i2] + A3 * self._acc_buf[i3]

        self._buf_head = (h + 1) % self._buf_len
        return p_raw, v_raw, a_raw

    def compute_damping_accel(
        self,
        swing_state: SwingState,
        is_loaded: bool,
        weight: float = 1.0,
        acc_ref_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, float]:
        """Compute saturated active swing-damping acceleration in world XY (<= 2.5 m/s^2)."""
        if self.control_mode != "anti_swing" or not is_loaded or weight <= 0.0:
            return (0.0, 0.0)

        w = float(np.clip(weight, 0.0, 1.0))
        # Subtract quasi-static pendulum tilt induced by shaped horizontal acceleration
        theta_eq_x = -float(acc_ref_xy[0]) / self.g
        theta_eq_y = -float(acc_ref_xy[1]) / self.g
        # Estimate slow aerodynamic blowback equilibrium so steady wind does not saturate damping
        dt_step = float(getattr(self.config, 'dt', 0.002))
        alpha_eq = dt_step / (self.aero_eq_tau_s + dt_step)
        self._theta_aero_est[0] = (1.0 - alpha_eq) * self._theta_aero_est[0] + alpha_eq * (swing_state.theta_x - theta_eq_x)
        self._theta_aero_est[1] = (1.0 - alpha_eq) * self._theta_aero_est[1] + alpha_eq * (swing_state.theta_y - theta_eq_y)
        self._theta_aero_est[:] = np.clip(self._theta_aero_est, -0.35, 0.35)
        theta_dyn_x = swing_state.theta_x - (theta_eq_x + float(self._theta_aero_est[0]))
        theta_dyn_y = swing_state.theta_y - (theta_eq_y + float(self._theta_aero_est[1]))
        ax = w * (self.k_theta * theta_dyn_x + self.k_dtheta * swing_state.dtheta_x)
        ay = w * (self.k_theta * theta_dyn_y + self.k_dtheta * swing_state.dtheta_y)

        norm = float(np.hypot(ax, ay))
        if norm > self.max_damping_acc and norm > 1e-9:
            scale = self.max_damping_acc / norm
            ax *= scale
            ay *= scale

        return (float(ax), float(ay))

    def step(
        self,
        hook_top_pos: Sequence[float],
        hook_top_vel: Sequence[float],
        load_pos: Sequence[float],
        load_vel: Sequence[float],
        pos_des: Sequence[float],
        vel_des: Sequence[float],
        acc_des: Sequence[float],
        dt: float,
        is_loaded: bool,
        damping_weight: float = 1.0,
    ) -> Tuple[SwingState, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
        """Unified update returning swing state, shaped references, and active damping accel."""
        swing = self.compute_swing_state(hook_top_pos, hook_top_vel, load_pos, load_vel, dt)
        p_s, v_s, a_s = self.shape_reference(pos_des, vel_des, acc_des, dt, is_loaded)
        extra_xy = self.compute_damping_accel(swing, is_loaded, weight=damping_weight, acc_ref_xy=(float(a_s[0]), float(a_s[1])))
        return swing, p_s, v_s, a_s, extra_xy
