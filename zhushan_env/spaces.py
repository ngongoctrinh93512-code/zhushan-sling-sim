"""Observation & action space definitions and packing helpers for ZhushanSlingEnv.

Supports both:
  - backend="reduced": ultra-fast lap-level Gymnasium environment (9D base, +4D signal, +4D radar/tension -> 9/13/17D; 3D action).
  - backend="mujoco": real 500 Hz MuJoCo 3D physics stepped at 20 Hz (22D base, +4D signal, +6D attitude/Euler, +4D radar/tension -> 22..36D; 4D residual action).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from gymnasium import spaces

# ---------------------------------------------------------------------------
# Phase enumeration for MuJoCo closed-loop mission FSM
# ---------------------------------------------------------------------------
PHASE_LIST: Tuple[str, ...] = (
    "ARMING",
    "TAKEOFF_A",
    "CRUISE_TO_B",
    "DESCEND_HOOK_B",
    "LIFT_OFF_B",
    "CLIMB_CRUISE_TO_A",
    "SETTLE_RELEASE_A",
    "RECLIMB_A",
    "LAND_A",
    "SWAP_BATTERY",
)
PHASE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(PHASE_LIST)}
ID_TO_PHASE: Dict[int, str] = {idx: name for idx, name in enumerate(PHASE_LIST)}

# ---------------------------------------------------------------------------
# Mountain GNSS/RTK signal occlusion 4D observation extension (opt-in)
# ---------------------------------------------------------------------------
SIGNAL_OBS_NAMES: Tuple[str, ...] = (
    "rtk_state_norm",
    "sat_cnt_norm",
    "sky_occlusion_frac",
    "pos_uncertainty_norm",
)
SIGNAL_OBS_DIM: int = len(SIGNAL_OBS_NAMES)
SIGNAL_OBS_LOW: np.ndarray = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
SIGNAL_OBS_HIGH: np.ndarray = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)

SIGNAL_RTK_MAX: float = 2.0
SIGNAL_SAT_MAX: float = 32.0
SIGNAL_POS_UNCERTAINTY_MAX_M: float = 3.0


def pack_signal_obs(
    rtk_state: int | float,
    sat_cnt: int | float,
    sky_occlusion_frac: float,
    pos_uncertainty_m: float,
) -> np.ndarray:
    """Pack mountain GNSS/RTK signal status into a normalized float32 (4,) vector in [0, 1]."""
    vec = np.array(
        [
            float(rtk_state) / SIGNAL_RTK_MAX,
            float(sat_cnt) / SIGNAL_SAT_MAX,
            float(sky_occlusion_frac),
            float(pos_uncertainty_m) / SIGNAL_POS_UNCERTAINTY_MAX_M,
        ],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(vec, SIGNAL_OBS_LOW, SIGNAL_OBS_HIGH).astype(np.float32)


def unpack_signal_obs(obs4: Sequence[float]) -> Dict[str, Any]:
    """Unpack normalized 4D signal observation back into physical & normalized quantities."""
    a = np.asarray(obs4, dtype=np.float32).reshape(SIGNAL_OBS_DIM)
    rtk_norm = float(np.clip(a[0], 0.0, 1.0))
    sat_norm = float(np.clip(a[1], 0.0, 1.0))
    sky_occ = float(np.clip(a[2], 0.0, 1.0))
    unc_norm = float(np.clip(a[3], 0.0, 1.0))
    return {
        "rtk_state": int(round(rtk_norm * SIGNAL_RTK_MAX)),
        "rtk_state_norm": rtk_norm,
        "sat_cnt": int(round(sat_norm * SIGNAL_SAT_MAX)),
        "sat_cnt_norm": sat_norm,
        "sky_occlusion_frac": sky_occ,
        "pos_uncertainty_m": float(unc_norm * SIGNAL_POS_UNCERTAINTY_MAX_M),
        "pos_uncertainty_norm": unc_norm,
    }


# ---------------------------------------------------------------------------
# Reduced-order backend (lap-level) spaces & normalization scales
# ---------------------------------------------------------------------------
REDUCED_OBS_NAMES: Tuple[str, ...] = (
    "soc_pct",
    "lap_idx",
    "d_m",
    "dh_m",
    "slope_far_deg",
    "wind_ms",
    "payload_cap_kg",
    "nominal_kwh",
    "elev_base_m",
)
REDUCED_OBS_DIM: int = len(REDUCED_OBS_NAMES)

REDUCED_OBS_SCALES: np.ndarray = np.array(
    [100.0, 12.0, 1000.0, 500.0, 65.0, 15.0, 150.0, 4.0, 2000.0],
    dtype=np.float32,
)
REDUCED_OBS_LOW: np.ndarray = np.array(
    [0.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
REDUCED_OBS_HIGH: np.ndarray = np.array(
    [1.0, 1.5, 2.0, 1.5, 1.0, 1.5, 1.5, 1.5, 2.0],
    dtype=np.float32,
)

# Reduced action: [continue_logit in [-1, 1], payload_ratio in [0, 1], speed_ratio in [0, 1]]
REDUCED_ACT_NAMES: Tuple[str, ...] = ("continue_logit", "payload_ratio", "speed_ratio")
REDUCED_ACT_LOW: np.ndarray = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
REDUCED_ACT_HIGH: np.ndarray = np.array([1.0, 1.0, 1.0], dtype=np.float32)

# Payload ratio mapping: [0, 1] -> [0.30 * cap_kg, 1.00 * cap_kg]
PAYLOAD_RATIO_MIN_FRAC: float = 0.30
# Speed ratio mapping: [0, 1] -> [0.70, 1.30] (0.5 -> exact 1.0x nominal speed)
SPEED_MULT_MIN: float = 0.70
SPEED_MULT_MAX: float = 1.30


def make_reduced_observation_space(
    include_signal_obs: bool = False,
    include_radar_tension_obs: bool = False,
) -> spaces.Box:
    """Return normalized float32 Box observation space for backend='reduced'.

    Canonical layout: base (9D) [+ signal (4D)] [+ radar_tension (4D)].
    Shapes: (9,) default (100% backward compatible), (13,) signal or radar_tension, (17,) both.
    """
    low_parts = [REDUCED_OBS_LOW]
    high_parts = [REDUCED_OBS_HIGH]
    if include_signal_obs:
        low_parts.append(SIGNAL_OBS_LOW)
        high_parts.append(SIGNAL_OBS_HIGH)
    if include_radar_tension_obs:
        low_parts.append(RADAR_TENSION_OBS_LOW)
        high_parts.append(RADAR_TENSION_OBS_HIGH)
    low = np.concatenate(low_parts).astype(np.float32)
    high = np.concatenate(high_parts).astype(np.float32)
    return spaces.Box(low=low, high=high, dtype=np.float32)


def make_reduced_action_space() -> spaces.Box:
    """Return continuous float32 Box action space [continue_logit, payload_ratio, speed_ratio]."""
    return spaces.Box(
        low=REDUCED_ACT_LOW.copy(),
        high=REDUCED_ACT_HIGH.copy(),
        dtype=np.float32,
    )


def payload_ratio_to_kg(payload_ratio: float, cap_kg: float) -> float:
    """Map payload_ratio in [0, 1] to physical payload mass in kg."""
    r = float(np.clip(payload_ratio, 0.0, 1.0))
    q_min = max(15.0, PAYLOAD_RATIO_MIN_FRAC * float(cap_kg))
    q_max = max(q_min + 1.0, float(cap_kg))
    return float(q_min + r * (q_max - q_min))


def kg_to_payload_ratio(payload_kg: float, cap_kg: float) -> float:
    """Inverse mapping from payload mass (kg) to payload_ratio in [0, 1]."""
    q_min = max(15.0, PAYLOAD_RATIO_MIN_FRAC * float(cap_kg))
    q_max = max(q_min + 1.0, float(cap_kg))
    return float(np.clip((float(payload_kg) - q_min) / (q_max - q_min), 0.0, 1.0))


def speed_ratio_to_mult(speed_ratio: float) -> float:
    """Map speed_ratio in [0, 1] to cruise speed multiplier in [0.70, 1.30] (0.5 -> 1.0)."""
    r = float(np.clip(speed_ratio, 0.0, 1.0))
    return float(SPEED_MULT_MIN + r * (SPEED_MULT_MAX - SPEED_MULT_MIN))


def mult_to_speed_ratio(speed_mult: float) -> float:
    """Inverse mapping from cruise speed multiplier to speed_ratio in [0, 1]."""
    return float(np.clip((float(speed_mult) - SPEED_MULT_MIN) / (SPEED_MULT_MAX - SPEED_MULT_MIN), 0.0, 1.0))


def pack_reduced_obs(
    soc_pct: float,
    lap_idx: int,
    d_m: float,
    dh_m: float,
    slope_far_deg: float,
    wind_ms: float,
    payload_cap_kg: float,
    nominal_kwh: float,
    elev_base_m: float,
) -> np.ndarray:
    """Pack scalar sortie features into normalized float32 observation vector."""
    raw = np.array(
        [
            float(soc_pct),
            float(lap_idx),
            float(d_m),
            float(dh_m),
            float(slope_far_deg),
            float(wind_ms),
            float(payload_cap_kg),
            float(nominal_kwh),
            float(elev_base_m),
        ],
        dtype=np.float32,
    )
    norm = raw / REDUCED_OBS_SCALES
    return np.clip(norm, REDUCED_OBS_LOW, REDUCED_OBS_HIGH).astype(np.float32)


def unpack_reduced_obs(
    obs: Sequence[float],
    *,
    include_signal_obs: Optional[bool] = None,
    include_radar_tension_obs: Optional[bool] = None,
) -> Dict[str, Any]:
    """Unpack normalized 9D/13D/17D reduced observation into physical units."""
    flat = np.asarray(obs, dtype=np.float32).reshape(-1)
    base = flat[:REDUCED_OBS_DIM]
    phys = base * REDUCED_OBS_SCALES
    out: Dict[str, Any] = {name: float(phys[i]) for i, name in enumerate(REDUCED_OBS_NAMES)}
    if include_signal_obs is None and include_radar_tension_obs is None:
        has_sig = flat.size >= REDUCED_OBS_DIM + SIGNAL_OBS_DIM
        has_rt = flat.size >= REDUCED_OBS_DIM + SIGNAL_OBS_DIM + RADAR_TENSION_OBS_DIM
    else:
        has_sig = bool(include_signal_obs) if include_signal_obs is not None else False
        has_rt = bool(include_radar_tension_obs) if include_radar_tension_obs is not None else False
    offset = REDUCED_OBS_DIM
    if has_sig and flat.size >= offset + SIGNAL_OBS_DIM:
        out.update(unpack_signal_obs(flat[offset : offset + SIGNAL_OBS_DIM]))
        offset += SIGNAL_OBS_DIM
    if has_rt and flat.size >= offset + RADAR_TENSION_OBS_DIM:
        out.update(unpack_radar_tension_obs(flat[offset : offset + RADAR_TENSION_OBS_DIM]))
    return out


# ---------------------------------------------------------------------------
# MuJoCo 3D physics backend spaces (20 Hz control, 22D obs, 4D residual action)
# ---------------------------------------------------------------------------
MUJOCO_OBS_NAMES: Tuple[str, ...] = (
    "uav_x",
    "uav_y",
    "uav_z",
    "uav_vx",
    "uav_vy",
    "uav_vz",
    "rel_target_x",
    "rel_target_y",
    "rel_target_z",
    "bundle_rel_x",
    "bundle_rel_y",
    "bundle_rel_z",
    "swing_deg",
    "tension_N",
    "clearance_m",
    "soc_pct",
    "power_kw",
    "is_loaded",
    "phase_id",
    "wind_vx",
    "wind_vy",
    "wind_vz",
)
MUJOCO_OBS_DIM: int = len(MUJOCO_OBS_NAMES)

MUJOCO_OBS_LOW: np.ndarray = np.array(
    [
        -1000.0, -1000.0, -100.0,    # uav_pos
        -35.0, -35.0, -25.0,         # uav_vel
        -1000.0, -1000.0, -500.0,    # rel_target_xyz
        -50.0, -50.0, -50.0,         # bundle_rel_xyz
        0.0,                         # swing_deg
        0.0,                         # tension_N
        -10.0,                       # clearance_m
        0.0,                         # soc_pct
        0.0,                         # power_kw
        0.0,                         # is_loaded
        0.0,                         # phase_id
        -35.0, -35.0, -25.0,         # wind_vec_xyz
    ],
    dtype=np.float32,
)
MUJOCO_OBS_HIGH: np.ndarray = np.array(
    [
        1000.0, 1000.0, 1500.0,      # uav_pos
        35.0, 35.0, 25.0,            # uav_vel
        1000.0, 1000.0, 500.0,       # rel_target_xyz
        50.0, 50.0, 50.0,            # bundle_rel_xyz
        180.0,                       # swing_deg
        12000.0,                     # tension_N
        500.0,                       # clearance_m
        100.0,                       # soc_pct
        120.0,                       # power_kw
        1.0,                         # is_loaded
        float(len(PHASE_LIST)),      # phase_id
        35.0, 35.0, 25.0,            # wind_vec_xyz
    ],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# UAV attitude / Euler angle 6D observation extension (opt-in, intrinsic ZYX ENU)
# ---------------------------------------------------------------------------
EULER_CONVENTION: str = "intrinsic_ZYX_ENU"

ATTITUDE_OBS_NAMES: Tuple[str, ...] = (
    "uav_roll_rad",
    "uav_pitch_rad",
    "uav_yaw_rad",
    "uav_wx_rad_s",
    "uav_wy_rad_s",
    "uav_wz_rad_s",
)
ATTITUDE_OBS_DIM: int = len(ATTITUDE_OBS_NAMES)
ATTITUDE_OBS_LOW: np.ndarray = np.array(
    [-np.pi, -0.5 * np.pi, -np.pi, -10.0, -10.0, -10.0],
    dtype=np.float32,
)
ATTITUDE_OBS_HIGH: np.ndarray = np.array(
    [np.pi, 0.5 * np.pi, np.pi, 10.0, 10.0, 10.0],
    dtype=np.float32,
)


def quat_wxyz_to_euler_zyx(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to intrinsic ZYX Euler angles [roll, pitch, yaw] (rad).

    Convention: ENU world frame (+X East, +Y North, +Z Up), R = Rz(yaw) @ Ry(pitch) @ Rx(roll),
    matching src.control.se3_controller.quat_wxyz_to_rotmat().
    Gimbal-lock safe at |R[2, 0]| >= 1 - 1e-7.
    """
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    w, x, y, z = q / norm

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    sin_p = float(np.clip(-r20, -1.0, 1.0))
    if abs(sin_p) >= 1.0 - 1e-7:
        pitch = 0.5 * np.pi if sin_p > 0.0 else -0.5 * np.pi
        roll = 0.0
        yaw = float(np.arctan2(-r01, r11))
    else:
        pitch = float(np.arcsin(sin_p))
        roll = float(np.arctan2(r21, r22))
        yaw = float(np.arctan2(r10, r00))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def euler_zyx_to_quat_wxyz(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Convert intrinsic ZYX Euler angles [roll, pitch, yaw] (rad) to unit quaternion [w, x, y, z]."""
    cr = float(np.cos(0.5 * float(roll_rad)))
    sr = float(np.sin(0.5 * float(roll_rad)))
    cp = float(np.cos(0.5 * float(pitch_rad)))
    sp = float(np.sin(0.5 * float(pitch_rad)))
    cy = float(np.cos(0.5 * float(yaw_rad)))
    sy = float(np.sin(0.5 * float(yaw_rad)))

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def pack_attitude_obs(
    roll_rad: float,
    pitch_rad: float,
    yaw_rad: float,
    angvel_rad_s: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Pack UAV intrinsic ZYX Euler angles (rad) and body angular velocity (rad/s) into float32 (6,)."""
    w = np.asarray(angvel_rad_s, dtype=np.float32).reshape(3)
    vec = np.array(
        [float(roll_rad), float(pitch_rad), float(yaw_rad), float(w[0]), float(w[1]), float(w[2])],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.clip(vec, ATTITUDE_OBS_LOW, ATTITUDE_OBS_HIGH).astype(np.float32)


def unpack_attitude_obs(obs6: Sequence[float]) -> Dict[str, Any]:
    """Unpack 6D attitude observation vector into Euler (rad/deg) and angular velocity dict."""
    a = np.asarray(obs6, dtype=np.float32).reshape(ATTITUDE_OBS_DIM)
    euler_rad = a[0:3].astype(np.float64)
    euler_deg = np.degrees(euler_rad)
    return {
        "uav_euler_rad": [float(v) for v in euler_rad],
        "uav_euler_deg": [float(v) for v in euler_deg],
        "uav_roll_rad": float(euler_rad[0]),
        "uav_pitch_rad": float(euler_rad[1]),
        "uav_yaw_rad": float(euler_rad[2]),
        "uav_roll_deg": float(euler_deg[0]),
        "uav_pitch_deg": float(euler_deg[1]),
        "uav_yaw_deg": float(euler_deg[2]),
        "uav_angvel_rad_s": [float(v) for v in a[3:6]],
        "euler_convention": EULER_CONVENTION,
    }

# ---------------------------------------------------------------------------
# Downward mmWave radar & sling tension jitter 4D observation extension (opt-in)
# Calibrated on 226k DJI Agras 10 Hz flights (mmWave physical range <= 59.3 m;
# Gen-3 >58.8 m hands off to 30 m DEM AGL; q_std = rolling 2s load jitter kg)
# ---------------------------------------------------------------------------
RADAR_MMWAVE_MAX_RANGE_M: float = 59.3

RADAR_TENSION_OBS_NAMES: Tuple[str, ...] = (
    "radar_obs_m",
    "radar_locked",
    "tension_q_std_2s_kg",
    "prev_lap_q_std_kg",
)
RADAR_TENSION_OBS_DIM: int = len(RADAR_TENSION_OBS_NAMES)
RADAR_TENSION_OBS_LOW: np.ndarray = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
RADAR_TENSION_OBS_HIGH: np.ndarray = np.array([250.0, 1.0, 50.0, 50.0], dtype=np.float32)


def pack_radar_tension_obs(
    radar_obs_m: float,
    radar_locked: bool,
    tension_q_std_2s_kg: float,
    prev_lap_q_std_kg: float,
) -> np.ndarray:
    """Pack 4D downward-radar & dynamic sling-tension jitter vector into float32 (4,)."""
    vec = np.array(
        [
            float(radar_obs_m),
            1.0 if bool(radar_locked) else 0.0,
            float(tension_q_std_2s_kg),
            float(prev_lap_q_std_kg),
        ],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=250.0, neginf=0.0)
    return np.clip(vec, RADAR_TENSION_OBS_LOW, RADAR_TENSION_OBS_HIGH).astype(np.float32)


def unpack_radar_tension_obs(obs4: Sequence[float]) -> Dict[str, Any]:
    """Unpack 4D downward-radar & sling-tension jitter observation into physical dict."""
    a = np.asarray(obs4, dtype=np.float32).reshape(RADAR_TENSION_OBS_DIM)
    return {
        "radar_obs_m": float(a[0]),
        "radar_locked": bool(a[1] >= 0.5),
        "tension_q_std_2s_kg": float(a[2]),
        "prev_lap_q_std_kg": float(a[3]),
    }


MUJOCO_ACT_NAMES: Tuple[str, ...] = ("dvx", "dvy", "dvz", "anti_swing_gain_scale")
RESIDUAL_VEL_XY_MAX: float = 3.0
RESIDUAL_VEL_Z_MAX: float = 1.5
RESIDUAL_GAIN_SPAN: float = 0.5  # action[3] in [-1, 1] -> multiplier in [0.5, 1.5]


def make_mujoco_observation_space(
    include_signal_obs: bool = False,
    include_attitude_obs: bool = False,
    include_radar_tension_obs: bool = False,
) -> spaces.Box:
    """Return fixed-shape float32 Box observation space for backend='mujoco'.

    Canonical layout: base (22D) [+ signal (4D)] [+ attitude (6D)] [+ radar_tension (4D)].
    Shapes: (22,) default; +4D signal, +6D attitude, +4D radar_tension (up to 36D).
    """
    low_parts = [MUJOCO_OBS_LOW]
    high_parts = [MUJOCO_OBS_HIGH]
    if include_signal_obs:
        low_parts.append(SIGNAL_OBS_LOW)
        high_parts.append(SIGNAL_OBS_HIGH)
    if include_attitude_obs:
        low_parts.append(ATTITUDE_OBS_LOW)
        high_parts.append(ATTITUDE_OBS_HIGH)
    if include_radar_tension_obs:
        low_parts.append(RADAR_TENSION_OBS_LOW)
        high_parts.append(RADAR_TENSION_OBS_HIGH)
    low = np.concatenate(low_parts).astype(np.float32)
    high = np.concatenate(high_parts).astype(np.float32)
    return spaces.Box(low=low, high=high, dtype=np.float32)


def make_mujoco_action_space() -> spaces.Box:
    """Return normalized 4D residual action Box [-1, 1]^4 for backend='mujoco'."""
    return spaces.Box(
        low=-np.ones(4, dtype=np.float32),
        high=np.ones(4, dtype=np.float32),
        dtype=np.float32,
    )


def pack_mujoco_obs(
    uav_pos: Sequence[float],
    uav_vel: Sequence[float],
    rel_target_xyz: Sequence[float],
    bundle_rel_xyz: Sequence[float],
    swing_deg: float,
    tension_N: float,
    clearance_m: float,
    soc_pct: float,
    power_kw: float,
    is_loaded: bool,
    phase_name: str,
    wind_vec_xyz: Sequence[float],
) -> np.ndarray:
    """Pack instantaneous 3D MuJoCo state into fixed 22D float32 vector."""
    phase_id = float(PHASE_TO_ID.get(str(phase_name), 0))
    vec = np.array(
        [
            float(uav_pos[0]), float(uav_pos[1]), float(uav_pos[2]),
            float(uav_vel[0]), float(uav_vel[1]), float(uav_vel[2]),
            float(rel_target_xyz[0]), float(rel_target_xyz[1]), float(rel_target_xyz[2]),
            float(bundle_rel_xyz[0]), float(bundle_rel_xyz[1]), float(bundle_rel_xyz[2]),
            float(swing_deg),
            float(tension_N),
            float(clearance_m),
            float(soc_pct),
            float(power_kw),
            1.0 if bool(is_loaded) else 0.0,
            phase_id,
            float(wind_vec_xyz[0]), float(wind_vec_xyz[1]), float(wind_vec_xyz[2]),
        ],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=1e4, neginf=-1e4)
    return np.clip(vec, MUJOCO_OBS_LOW, MUJOCO_OBS_HIGH).astype(np.float32)


def unpack_mujoco_obs(
    obs: Sequence[float],
    *,
    include_signal_obs: Optional[bool] = None,
    include_attitude_obs: Optional[bool] = None,
    include_radar_tension_obs: Optional[bool] = None,
) -> Dict[str, Any]:
    """Unpack MuJoCo observation vector (22D..36D) into a dict."""
    flat = np.asarray(obs, dtype=np.float32).reshape(-1)
    if include_signal_obs is None and include_attitude_obs is None and include_radar_tension_obs is None:
        if flat.size == MUJOCO_OBS_DIM:
            has_sig, has_att, has_rt = False, False, False
        elif flat.size == MUJOCO_OBS_DIM + SIGNAL_OBS_DIM:
            has_sig, has_att, has_rt = True, False, False
        elif flat.size == MUJOCO_OBS_DIM + ATTITUDE_OBS_DIM:
            has_sig, has_att, has_rt = False, True, False
        elif flat.size == MUJOCO_OBS_DIM + SIGNAL_OBS_DIM + RADAR_TENSION_OBS_DIM:
            has_sig, has_att, has_rt = True, False, True
        elif flat.size == MUJOCO_OBS_DIM + SIGNAL_OBS_DIM + ATTITUDE_OBS_DIM:
            has_sig, has_att, has_rt = True, True, False
        elif flat.size == MUJOCO_OBS_DIM + ATTITUDE_OBS_DIM + RADAR_TENSION_OBS_DIM:
            has_sig, has_att, has_rt = False, True, True
        elif flat.size == MUJOCO_OBS_DIM + SIGNAL_OBS_DIM + ATTITUDE_OBS_DIM + RADAR_TENSION_OBS_DIM:
            has_sig, has_att, has_rt = True, True, True
        else:
            raise ValueError(
                f"Unexpected MuJoCo obs length {flat.size}; expected 22, 26, 28, 30, 32, 34, or 36."
            )
    else:
        has_sig = bool(include_signal_obs) if include_signal_obs is not None else False
        has_att = bool(include_attitude_obs) if include_attitude_obs is not None else False
        has_rt = bool(include_radar_tension_obs) if include_radar_tension_obs is not None else False
        expected = (
            MUJOCO_OBS_DIM
            + (SIGNAL_OBS_DIM if has_sig else 0)
            + (ATTITUDE_OBS_DIM if has_att else 0)
            + (RADAR_TENSION_OBS_DIM if has_rt else 0)
        )
        if flat.size != expected:
            raise ValueError(f"Expected MuJoCo obs length {expected}, got {flat.size}.")

    a = flat[:MUJOCO_OBS_DIM]
    pid = int(round(float(a[18])))
    out: Dict[str, Any] = {
        "uav_pos": a[0:3].copy(),
        "uav_vel": a[3:6].copy(),
        "rel_target_xyz": a[6:9].copy(),
        "bundle_rel_xyz": a[9:12].copy(),
        "swing_deg": float(a[12]),
        "tension_N": float(a[13]),
        "clearance_m": float(a[14]),
        "soc_pct": float(a[15]),
        "power_kw": float(a[16]),
        "is_loaded": bool(a[17] >= 0.5),
        "phase_id": pid,
        "phase": ID_TO_PHASE.get(pid, "ARMING"),
        "wind_vec_xyz": a[19:22].copy(),
    }
    offset = MUJOCO_OBS_DIM
    if has_sig:
        out.update(unpack_signal_obs(flat[offset : offset + SIGNAL_OBS_DIM]))
        offset += SIGNAL_OBS_DIM
    if has_att:
        out.update(unpack_attitude_obs(flat[offset : offset + ATTITUDE_OBS_DIM]))
        offset += ATTITUDE_OBS_DIM
    if has_rt:
        out.update(unpack_radar_tension_obs(flat[offset : offset + RADAR_TENSION_OBS_DIM]))
    return out
