"""Geometric SE(3) attitude and cascade position controller for T100-class UAV."""

from __future__ import annotations

from typing import Any, Sequence, Tuple
import numpy as np

from contracts.schema import CONSTANTS, SimConfig


def quat_wxyz_to_rotmat(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 body-to-world rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def compute_safe_altitude(
    x: float,
    y: float,
    terrain_query: Any,
    clearance_m: float,
) -> float:
    """Compute safe terrain-following corridor altitude z = ground_z(x, y) + clearance_m."""
    if terrain_query is None:
        ground_z = 0.0
    elif hasattr(terrain_query, "get_elevation"):
        ground_z = float(terrain_query.get_elevation(float(x), float(y)))
    elif callable(terrain_query):
        ground_z = float(terrain_query(float(x), float(y)))
    else:
        raise TypeError("terrain_query must expose get_elevation(x, y) or be callable")
    return ground_z + float(clearance_m)


class SE3Controller:
    """Geometric SO(3)/SE(3) cascade position and attitude tracking controller."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.g = float(CONSTANTS["g"])

        # Outer loop acceleration PD gains (tuned for coupled UAV + slung-load dynamics)
        self.kp_pos = np.array([1.6, 1.6, 4.2], dtype=np.float64)
        self.kv_pos = np.array([2.4, 2.4, 3.8], dtype=np.float64)

        # Inner SO(3) angular acceleration gains (rad/s^2 and rad/s)
        self.k_R = np.array([49.0, 49.0, 18.0], dtype=np.float64)
        self.k_omega = np.array([12.5, 12.5, 7.5], dtype=np.float64)

        # Default T100 body diagonal inertia (kg*m^2); can be updated from MjModel
        self.inertia = np.array([18.0, 18.0, 32.0], dtype=np.float64)

        # Tilt and actuation safety limits
        self.max_tilt_deg = 24.0
        self._tan_max_tilt = float(np.tan(np.deg2rad(self.max_tilt_deg)))
        max_total_mass = float(config.m_uav_kg) + float(config.m_payload_kg) + 10.0
        self.max_thrust_N = 2.8 * max_total_mass * self.g
        self.max_torque_Nm = np.array([650.0, 650.0, 300.0], dtype=np.float64)

    @staticmethod
    def compute_safe_altitude(
        x: float,
        y: float,
        terrain_query: Any,
        clearance_m: float,
    ) -> float:
        return compute_safe_altitude(x, y, terrain_query, clearance_m)

    def set_inertia(self, inertia_diag: Sequence[float]) -> None:
        """Update diagonal inertia tensor from MuJoCo body inertia for bandwidth invariance."""
        arr = np.asarray(inertia_diag, dtype=np.float64).reshape(3)
        self.inertia = np.maximum(arr, np.array([1.0, 1.0, 1.0], dtype=np.float64))

    def compute_control(
        self,
        uav_pos: Sequence[float],
        uav_quat_wxyz: Sequence[float],
        uav_vel: Sequence[float],
        uav_angvel: Sequence[float],
        pos_des: Sequence[float],
        vel_des: Sequence[float],
        acc_des: Sequence[float],
        yaw_des: float = 0.0,
        m_eff_kg: float = 78.0,
        extra_acc_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, np.ndarray]:
        """Compute (thrust_N, torque_Nm[3]) using geometric SE(3) tracking control."""
        pos = np.asarray(uav_pos, dtype=np.float64).reshape(3)
        vel = np.asarray(uav_vel, dtype=np.float64).reshape(3)
        omega = np.asarray(uav_angvel, dtype=np.float64).reshape(3)
        p_d = np.asarray(pos_des, dtype=np.float64).reshape(3)
        v_d = np.asarray(vel_des, dtype=np.float64).reshape(3)
        a_d = np.asarray(acc_des, dtype=np.float64).reshape(3)

        # Outer translational loop: PD + feedforward + anti-swing accel + gravity comp
        e_p = p_d - pos
        e_v = v_d - vel
        a_cmd = (
            self.kp_pos * e_p
            + self.kv_pos * e_v
            + a_d
            + np.array([float(extra_acc_xy[0]), float(extra_acc_xy[1]), 0.0], dtype=np.float64)
            + np.array([0.0, 0.0, self.g], dtype=np.float64)
        )

        # Keep vertical thrust positive and clamp horizontal accel to max_tilt_deg
        a_cmd[2] = max(float(a_cmd[2]), 0.25 * self.g)
        a_xy_max = a_cmd[2] * self._tan_max_tilt
        a_xy_norm = float(np.hypot(a_cmd[0], a_cmd[1]))
        if a_xy_norm > a_xy_max and a_xy_norm > 1e-9:
            scale = a_xy_max / a_xy_norm
            a_cmd[0] *= scale
            a_cmd[1] *= scale

        m_eff = max(float(m_eff_kg), 1.0)
        f_des = m_eff * a_cmd

        # Current rotation matrix and thrust projection onto body +Z axis
        R = quat_wxyz_to_rotmat(uav_quat_wxyz)
        b3 = R[:, 2]
        thrust_N = float(np.clip(np.dot(f_des, b3), 0.0, self.max_thrust_N))

        # Construct desired rotation matrix R_des = [b1_des, b2_des, b3_des]
        f_norm = float(np.linalg.norm(f_des))
        if f_norm < 1e-6:
            b3_des = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            b3_des = f_des / f_norm

        b1_c = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0], dtype=np.float64)
        b2_raw = np.cross(b3_des, b1_c)
        b2_norm = float(np.linalg.norm(b2_raw))
        if b2_norm < 1e-6:
            b2_raw = np.cross(b3_des, np.array([0.0, 1.0, 0.0], dtype=np.float64))
            b2_norm = float(np.linalg.norm(b2_raw))
        b2_des = b2_raw / max(b2_norm, 1e-9)
        b1_des = np.cross(b2_des, b3_des)
        R_des = np.column_stack((b1_des, b2_des, b3_des))

        # Geometric attitude tracking error on SO(3)
        err_mat = 0.5 * (R_des.T @ R - R.T @ R_des)
        e_R = np.array([err_mat[2, 1], err_mat[0, 2], err_mat[1, 0]], dtype=np.float64)
        e_omega = omega  # Body-frame angular rate damping (omega_des = 0)

        # Inertia-scaled geometric torque with gyroscopic decoupling
        I_omega = self.inertia * omega
        torque_Nm = (
            self.inertia * (-self.k_R * e_R - self.k_omega * e_omega)
            + np.cross(omega, I_omega)
        )
        torque_Nm = np.clip(torque_Nm, -self.max_torque_Nm, self.max_torque_Nm)

        return thrust_N, torque_Nm
