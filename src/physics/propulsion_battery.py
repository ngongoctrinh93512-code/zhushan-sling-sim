"""Propulsion actuator lag and physics-based battery/power model calibrated to whitebox_v2."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import mujoco
import numpy as np

from contracts.schema import CONSTANTS, MJCF_NAMES, SimConfig


class PropulsionBatteryModel:
    """First-order coaxial propulsion dynamics and whitebox_v2-calibrated power/SOC model.

    Calibration anchors (DJI Agras T100 & 川渝吊运台账 whitebox_v2):
        - Battery: 2.132 kWh nominal, 0.90 DoD -> 1.9188 kWh (1918.8 Wh) usable
        - Hover @ 148.4 kg: ~19.2 kW (range 18.5-19.5 kW)
        - 250 m round-trip cycle mean power: ~11.0 kW (empirical P_eff median 11.0 kW)
    """

    TAU_MOTOR_S: float = 0.05
    THRUST_MIN_N: float = 0.0
    THRUST_MAX_N: float = 3200.0
    TORQUE_LIMIT_NM: float = 600.0

    # Calibrated aerodynamic/propulsion constants
    A_EFF_M2: float = 5.80
    K_INDUCED: float = 1.20
    P_PROFILE_KW: float = 0.70
    P_AVIONICS_KW: float = 0.30
    K_PARASITIC_EMPTY: float = 0.43e-3   # kW / (m/s)^3
    K_PARASITIC_LOADED: float = 0.56e-3  # kW / (m/s)^3

    def __init__(self, config: SimConfig, initial_thrust_N: float = 0.0) -> None:
        self.config = config
        self.rho_air = float(CONSTANTS["rho_air"])
        self.usable_energy_Wh = float(CONSTANTS["battery_usable_kwh"]) * 1000.0
        self.ref_cycle_s = float(CONSTANTS["cycle_intercept_s"]) + 2.0 * 250.0 / float(
            CONSTANTS["cruise_speed_ms"]
        )

        self._initial_thrust_N = float(np.clip(initial_thrust_N, self.THRUST_MIN_N, self.THRUST_MAX_N))
        self._act_ids: Optional[Tuple[int, int, int, int]] = None
        self._uav_body_id: Optional[int] = None

        self.thrust_N: float = self._initial_thrust_N
        self.torque_Nm: np.ndarray = np.zeros(3, dtype=np.float64)
        self.power_kW: float = self.P_AVIONICS_KW
        self.energy_Wh: float = 0.0
        self.soc: float = 1.0
        self.elapsed_s: float = 0.0
        self.mean_power_kW: float = 0.0
        self.laps_per_battery: float = 0.0

    def reset(self, initial_thrust_N: Optional[float] = None) -> None:
        """Reset motor filter states and battery energy counters."""
        if initial_thrust_N is not None:
            self._initial_thrust_N = float(
                np.clip(initial_thrust_N, self.THRUST_MIN_N, self.THRUST_MAX_N)
            )
        self.thrust_N = self._initial_thrust_N
        self.torque_Nm = np.zeros(3, dtype=np.float64)
        self.power_kW = self.P_AVIONICS_KW
        self.energy_Wh = 0.0
        self.soc = 1.0
        self.elapsed_s = 0.0
        self.mean_power_kW = 0.0
        self.laps_per_battery = 0.0

    def _resolve_ids(self, model: mujoco.MjModel) -> Tuple[Tuple[int, int, int, int], int]:
        if self._act_ids is None:
            names = MJCF_NAMES["actuators"]
            ids = tuple(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, nm) for nm in names
            )
            if any(i < 0 for i in ids):
                ids = (0, 1, 2, 3)
            self._act_ids = ids  # type: ignore[assignment]
        if self._uav_body_id is None:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
            self._uav_body_id = bid if bid >= 0 else 1
        return self._act_ids, self._uav_body_id

    def compute_power_kW(
        self,
        thrust_N: float,
        vel_world: Sequence[float] = (0.0, 0.0, 0.0),
        is_loaded: bool = False,
    ) -> float:
        """Compute instantaneous electrical power (kW) from thrust and 3D airspeed/velocity."""
        T = float(max(0.0, thrust_N))
        vel = np.asarray(vel_world, dtype=np.float64)[:3]
        v_xy = float(math.hypot(vel[0], vel[1]))
        v_z = float(vel[2])
        v_mag = float(np.linalg.norm(vel))

        if T < 1.0:
            return self.P_AVIONICS_KW

        # Hover induced velocity v_h = sqrt(T / (2 rho A_eff))
        denom = 2.0 * self.rho_air * self.A_EFF_M2
        v_h = math.sqrt(T / denom)
        p_ind_hover_kW = (self.K_INDUCED * (T**1.5) / math.sqrt(denom)) / 1000.0

        # Exact closed-form Glauert translational lift factor v_i / v_h
        vh4 = v_h**4
        vxy2 = v_xy**2
        v_i = math.sqrt((2.0 * vh4) / (vxy2 + math.sqrt(vxy2**2 + 4.0 * vh4)))
        phi_trans = v_i / max(v_h, 1e-9)
        p_ind_kW = p_ind_hover_kW * phi_trans

        # Rotor profile power (ramps on smoothly above motor spin-up threshold) + parasitic drag k_p v^3
        spin_gate = min(1.0, T / 150.0)
        k_p = self.K_PARASITIC_LOADED if is_loaded else self.K_PARASITIC_EMPTY
        p_prof_drag_kW = self.P_PROFILE_KW * spin_gate + k_p * (v_mag**3)

        # Climb / descent power (in kW)
        if v_z >= 0.0:
            p_climb_kW = 0.55 * (T * v_z) / 1000.0
        else:
            p_climb_kW = max(-0.25 * p_ind_kW, 0.25 * (T * v_z) / 1000.0)

        total_kW = self.P_AVIONICS_KW + p_ind_kW + p_prof_drag_kW + p_climb_kW
        return float(max(self.P_AVIONICS_KW, total_kW))

    def estimate_laps_per_battery(self, cycle_time_s: Optional[float] = None) -> float:
        """Project laps per battery from accumulated consumption or reference 250 m cycle."""
        if self.energy_Wh <= 1e-9 or self.elapsed_s <= 1e-9:
            return 0.0
        if cycle_time_s is not None and cycle_time_s > 0.0:
            cyc_Wh = (self.mean_power_kW * 1000.0) * (float(cycle_time_s) / 3600.0)
        else:
            cyc_Wh = (self.mean_power_kW * 1000.0) * (self.ref_cycle_s / 3600.0)
        if cyc_Wh <= 1e-9:
            return 0.0
        return float(self.usable_energy_Wh / cyc_Wh)

    def step_actuators_and_power(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        thrust_cmd_N: float,
        torque_cmd_Nm: Sequence[float],
        dt: float,
        is_loaded: bool = False,
    ) -> Dict[str, Any]:
        """Advance 1st-order motor lag, write `data.ctrl[:]`, and integrate power/SOC."""
        dt = float(max(dt, 1e-6))
        act_ids, uav_id = self._resolve_ids(model)

        t_cmd = float(np.clip(thrust_cmd_N, self.THRUST_MIN_N, self.THRUST_MAX_N))
        tau_cmd = np.clip(
            np.asarray(torque_cmd_Nm, dtype=np.float64)[:3],
            -self.TORQUE_LIMIT_NM,
            self.TORQUE_LIMIT_NM,
        )

        alpha = 1.0 - math.exp(-dt / self.TAU_MOTOR_S)
        self.thrust_N = float(
            np.clip(self.thrust_N + alpha * (t_cmd - self.thrust_N), self.THRUST_MIN_N, self.THRUST_MAX_N)
        )
        self.torque_Nm = np.clip(
            self.torque_Nm + alpha * (tau_cmd - self.torque_Nm),
            -self.TORQUE_LIMIT_NM,
            self.TORQUE_LIMIT_NM,
        )

        data.ctrl[act_ids[0]] = self.thrust_N
        data.ctrl[act_ids[1]] = float(self.torque_Nm[0])
        data.ctrl[act_ids[2]] = float(self.torque_Nm[1])
        data.ctrl[act_ids[3]] = float(self.torque_Nm[2])

        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, uav_id, vel6, 0)
        vel_world = vel6[3:6]

        self.power_kW = self.compute_power_kW(self.thrust_N, vel_world, is_loaded=is_loaded)
        delta_wh = self.power_kW * 1000.0 * (dt / 3600.0)
        self.energy_Wh += delta_wh
        self.elapsed_s += dt
        self.soc = float(max(0.0, 1.0 - self.energy_Wh / self.usable_energy_Wh))
        self.mean_power_kW = float((self.energy_Wh * 3.6) / self.elapsed_s)
        self.laps_per_battery = self.estimate_laps_per_battery()

        return {
            "thrust_N": self.thrust_N,
            "torque_Nm": self.torque_Nm.copy(),
            "power_kW": self.power_kW,
            "delta_energy_Wh": delta_wh,
            "energy_Wh": self.energy_Wh,
            "soc": self.soc,
            "mean_power_kW": self.mean_power_kW,
            "laps_per_battery": self.laps_per_battery,
        }
