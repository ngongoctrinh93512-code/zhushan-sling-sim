"""Mountain slope wind field and anisotropic aerodynamic drag for UAV & bamboo payload."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

import mujoco
import numpy as np

from contracts.schema import CONSTANTS, MJCF_NAMES


class WindField:
    """Spatiotemporal mountain valley wind field with Dryden-like turbulence and slope effects.

    Convention (matching contracts/schema.py):
        wind_dir_deg = 0.0   -> +X (tailwind along A->B)
        wind_dir_deg = 90.0  -> +Y (pure crosswind)
        wind_dir_deg = 180.0 -> -X (headwind)
    """

    def __init__(
        self,
        wind_speed_ms: float = 0.0,
        wind_dir_deg: float = 90.0,
        gust_amp_ms: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.wind_speed_ms = float(max(0.0, wind_speed_ms))
        self.wind_dir_deg = float(wind_dir_deg)
        self.gust_amp_ms = float(max(0.0, gust_amp_ms))
        self.seed = int(seed)

        rad = math.radians(self.wind_dir_deg)
        self.dir_unit = np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        n_modes = 8
        # Multi-sine wavenumbers (rad/m), frequencies (rad/s), and random phases per axis
        self._k = rng.uniform(0.03, 0.25, size=(3, n_modes, 3))
        self._omega = rng.uniform(0.35, 3.2, size=(3, n_modes))
        self._phase = rng.uniform(0.0, 2.0 * math.pi, size=(3, n_modes))
        # Normalized weights so RMS of sum_m w_m * sin(...) equals 1/sqrt(2) * sqrt(sum w^2) = 1
        raw_w = 1.0 / np.arange(1, n_modes + 1, dtype=np.float64) ** 0.7
        self._weights = raw_w / np.sqrt(0.5 * np.sum(raw_w**2))

    def sample_wind(
        self,
        pos_xyz: Sequence[float],
        t: float,
        terrain_slope_deg: float = 0.0,
        terrain_grad_xy: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Sample 3D world wind velocity [wx, wy, wz] in m/s at position and time."""
        pos = np.asarray(pos_xyz, dtype=np.float64)[:3]
        slope_deg = float(np.clip(terrain_slope_deg, 0.0, 80.0))

        # Ridge speedup over steep terrain (> 15 deg, stronger > 25 deg)
        slope_excess = max(0.0, slope_deg - 15.0)
        ridge_factor = 1.0 + min(0.38, 0.38 * (slope_excess / 30.0))

        mean_horiz = self.wind_speed_ms * ridge_factor * self.dir_unit

        # Multi-sine turbulence
        turb = np.zeros(3, dtype=np.float64)
        if self.wind_speed_ms > 0.0 or self.gust_amp_ms > 0.0:
            slope_turb_mult = 1.0 + 0.045 * max(0.0, slope_deg - 20.0)
            amp_h = (0.45 * self.gust_amp_ms + 0.08 * self.wind_speed_ms) * slope_turb_mult
            amp_z = (0.28 * self.gust_amp_ms + 0.05 * self.wind_speed_ms) * (
                1.0 + 0.075 * max(0.0, slope_deg - 20.0)
            )
            amps = np.array([amp_h, amp_h, amp_z], dtype=np.float64)
            # Advect spatial phase lightly with mean wind
            adv_pos = pos - mean_horiz * 0.4 * float(t)
            for ax in range(3):
                arg = self._k[ax] @ adv_pos + self._omega[ax] * float(t) + self._phase[ax]
                turb[ax] = amps[ax] * float(np.dot(self._weights, np.sin(arg)))

        # Slope-induced vertical updraft / downdraft
        wz_slope = 0.0
        if self.wind_speed_ms > 0.0 and (slope_deg > 1.0 or terrain_grad_xy is not None):
            if terrain_grad_xy is not None:
                gx, gy = float(terrain_grad_xy[0]), float(terrain_grad_xy[1])
                wz_slope = 0.45 * (mean_horiz[0] * gx + mean_horiz[1] * gy)
            else:
                slope_rad = math.radians(slope_deg)
                # Spatially varying terrain wave updraft/downdraft on steep slopes
                wave = math.cos(0.04 * pos[0] + 0.05 * pos[1] + 0.35 * float(t))
                wz_slope = 0.35 * self.wind_speed_ms * math.sin(slope_rad) * wave

        return mean_horiz + turb + np.array([0.0, 0.0, wz_slope], dtype=np.float64)


def _query_terrain_slope(
    terrain_query: Any, x: float, y: float
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """Query slope (deg) and optional (dz/dx, dz/dy) gradient from diverse terrain_query APIs."""
    if terrain_query is None:
        return 0.0, None

    if callable(terrain_query):
        res = terrain_query(x, y)
        if isinstance(res, dict):
            slope = float(res.get("slope_deg", res.get("slope", 0.0)))
            grad = res.get("grad", res.get("grad_xy", None))
            return slope, (tuple(grad[:2]) if grad is not None else None)
        if isinstance(res, (tuple, list, np.ndarray)):
            if len(res) >= 2:
                return float(res[1]), None
            return float(res[0]), None
        return float(res), None

    for attr in ("slope_at", "get_slope_deg", "get_slope", "slope_deg_at"):
        fn = getattr(terrain_query, attr, None)
        if callable(fn):
            slope = float(fn(x, y))
            grad_fn = (
                getattr(terrain_query, "get_gradient", None)
                or getattr(terrain_query, "grad_at", None)
                or getattr(terrain_query, "gradient_at", None)
            )
            grad = tuple(grad_fn(x, y)[:2]) if callable(grad_fn) else None
            return slope, grad

    q_fn = getattr(terrain_query, "query", None)
    if callable(q_fn):
        res = q_fn(x, y)
        if isinstance(res, dict):
            slope = float(res.get("slope_deg", res.get("slope", 0.0)))
            grad = res.get("grad", None)
            return slope, (tuple(grad[:2]) if grad is not None else None)

    return 0.0, None


# Effective Cd * A [m^2] in local body frame (+X nose/culm-axis, +Y lateral, +Z vertical)
_UAV_CDA_BODY = np.array([0.75, 0.75, 1.85], dtype=np.float64)
_UAV_KROT_BODY = np.array([0.35, 0.35, 0.55], dtype=np.float64)

_BUNDLE_CDA_BODY = np.array([0.18, 1.65, 1.65], dtype=np.float64)
_BUNDLE_KROT_BODY = np.array([0.08, 1.80, 1.80], dtype=np.float64)


def _body_world_vel(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lin_vel_world, ang_vel_world) at body CoM/origin in world coordinates."""
    vel6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, vel6, 0)
    # mj_objectVelocity returns [ang_vel (0:3), lin_vel (3:6)] in world-aligned frame
    return vel6[3:6], vel6[0:3]


def _apply_body_drag(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_id: int,
    wind_world: np.ndarray,
    cda_body: np.ndarray,
    krot_body: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Compute and apply anisotropic quadratic drag force & rotational damping to `body_id`."""
    lin_vel, ang_vel = _body_world_vel(model, data, body_id)
    R = data.xmat[body_id].reshape(3, 3)

    v_rel_world = lin_vel - wind_world
    v_rel_body = R.T @ v_rel_world
    speed = float(np.linalg.norm(v_rel_body))
    f_body = -0.5 * rho * speed * (cda_body * v_rel_body)
    f_world = R @ f_body

    omega_body = R.T @ ang_vel
    m_body = -0.5 * rho * krot_body * np.abs(omega_body) * omega_body
    m_world = R @ m_body

    data.xfrc_applied[body_id, :3] = f_world
    data.xfrc_applied[body_id, 3:6] = m_world
    return f_world


def apply_aerodynamics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wind_field: Optional[WindField],
    terrain_query: Any = None,
    t: float = 0.0,
) -> np.ndarray:
    """Apply anisotropic quadratic air drag to `uav_t100` and `bamboo_bundle` via `data.xfrc_applied`.

    Returns:
        6-element numpy array `[fx_uav, fy_uav, fz_uav, fx_bundle, fy_bundle, fz_bundle]` in Newtons.
    """
    uav_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
    bundle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["payload_body"])

    if uav_id >= 0:
        data.xfrc_applied[uav_id, :] = 0.0
    if bundle_id >= 0:
        data.xfrc_applied[bundle_id, :] = 0.0

    rho = float(CONSTANTS["rho_air"])
    zero_wind = np.zeros(3, dtype=np.float64)

    f_uav = np.zeros(3, dtype=np.float64)
    if uav_id >= 0:
        pos_u = data.xpos[uav_id]
        if wind_field is not None:
            slope_u, grad_u = _query_terrain_slope(terrain_query, float(pos_u[0]), float(pos_u[1]))
            w_u = wind_field.sample_wind(pos_u, t, terrain_slope_deg=slope_u, terrain_grad_xy=grad_u)
        else:
            w_u = zero_wind
        f_uav = _apply_body_drag(
            model, data, uav_id, w_u, _UAV_CDA_BODY, _UAV_KROT_BODY, rho
        )

    f_bundle = np.zeros(3, dtype=np.float64)
    if bundle_id >= 0:
        pos_b = data.xpos[bundle_id]
        if wind_field is not None:
            slope_b, grad_b = _query_terrain_slope(terrain_query, float(pos_b[0]), float(pos_b[1]))
            w_b = wind_field.sample_wind(pos_b, t, terrain_slope_deg=slope_b, terrain_grad_xy=grad_b)
        else:
            w_b = zero_wind
        f_bundle = _apply_body_drag(
            model, data, bundle_id, w_b, _BUNDLE_CDA_BODY, _BUNDLE_KROT_BODY, rho
        )

    return np.concatenate([f_uav, f_bundle])
