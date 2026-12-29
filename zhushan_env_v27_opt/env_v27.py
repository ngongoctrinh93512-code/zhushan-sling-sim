"""zhushan_env_v27.env_v27: Non-invasive .std-calibrated v2.7 MuJoCo simulation environment.

Strictly subclasses frozen `zhushan_env.env_gym.ZhushanSlingEnv` without modifying a single byte
of v2.6 `env_gym.py` or `manifest_20sites.json`. Integrates four .std-grounded upgrades:
  1. Real 10Hz V*I electrical power + V_oc(SOC) - I*R_int voltage sag + 60 C battery thermal model
  2. Airframe-specific real .std attitude tilt envelope (T100S / T100 / T70)
  3. 16-sector 3D spherical canopy/terrain obstacle radar sensor (matching DJI .std f7.1)
  4. Mandatory A + B + P (Pilot/RC Standing Position) 3-point recommender + live O4 LOS link tracking
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from zhushan_env.env_gym import ZhushanSlingEnv
from .pilot_station_v27 import PilotStationRecommenderV27
from .propulsion_v27 import V27StdPropulsionBattery, load_v27_calibration
from .radar3d_v27 import Radar3DSensorV27


class ZhushanSlingEnvV27(ZhushanSlingEnv):
    """v2.7 .std-calibrated bamboo sling-load simulation environment (100% isolated from frozen v2.6)."""

    def __init__(
        self,
        *args: Any,
        ambient_temp_c: float = 24.0,
        enable_radar3d: bool = True,
        enable_pilot_station: bool = True,
        pilot_station_mode: str = "recommended",  # "recommended" | "pad_a" | "custom"
        custom_pilot_xy: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.ambient_temp_c = float(ambient_temp_c)
        self.enable_radar3d = bool(enable_radar3d)
        self.enable_pilot_station = bool(enable_pilot_station)
        self.pilot_station_mode = str(pilot_station_mode)
        self.custom_pilot_xy = tuple(float(v) for v in custom_pilot_xy[:2]) if custom_pilot_xy is not None else None

        self.radar3d: Optional[Radar3DSensorV27] = None
        self.pilot_recommender: Optional[PilotStationRecommenderV27] = None
        self.pilot_station_plan: Optional[Dict[str, Any]] = None
        self.active_pilot_xy: Optional[Tuple[float, float]] = None

        self._v27_link_steps: int = 0
        self._v27_link_clear_steps: int = 0
        self._v27_link_dropout_risk_steps: int = 0
        self._v27_min_o4_bars: int = 5
        self._v27_min_radar3d_m: float = 100.0
        self._v27_radar3d_hit_steps: int = 0
        self._v27_radar3d_steps: int = 0

    def _compute_dwell_hover_powers_kw(self) -> Tuple[float, float]:
        """Use .std-calibrated real empty/release hover power instead of legacy 10.6 kW heuristic."""
        if isinstance(self._propulsion, V27StdPropulsionBattery):
            g = 9.80665
            m_empty = float(self._spec.get("empty_kg", 54.9))
            p_empty = self._propulsion.compute_power_kW(m_empty * g, (0.0, 0.0, 0.0), is_loaded=False)
            p_rel = 1.15 * p_empty
            return float(p_empty), float(p_rel)
        return super()._compute_dwell_hover_powers_kw()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Any:
        ret = super().reset(seed=seed, options=options)
        obs = ret[0] if isinstance(ret, tuple) else ret
        info = ret[1] if (isinstance(ret, tuple) and len(ret) >= 2 and isinstance(ret[1], dict)) else None

        # 1) Swap in .std-calibrated electro-thermal propulsion model (avoid double-counting old v2.6 hand-tuned sag!)
        old_tmax = getattr(self._propulsion, "THRUST_MAX_N", None)
        v27_prop = V27StdPropulsionBattery(
            self._config,
            airframe_name=self.airframe,
            start_soc_pct=self.start_soc_pct,
            ambient_temp_c=self.ambient_temp_c,
        )
        if old_tmax is not None and self._pphys.get("fixed_thrust_ceiling", False):
            v27_prop.THRUST_MAX_N = float(old_tmax)
        self._propulsion = v27_prop
        # Prevent frozen _step_mujoco from double-applying legacy ad-hoc sag on top of real V_oc - I*R_int
        self._pphys = dict(self._pphys)
        self._pphys["sag_enabled"] = False

        # 2) Apply airframe-specific .std real attitude tilt envelope to SE3Controller
        cal = load_v27_calibration()
        te = cal.get("tilt_envelopes", {}).get(self.airframe)
        if te and getattr(self, "_se3", None) is not None:
            max_tilt = float(te.get("recommended_max_tilt_deg", 24.0))
            self._se3.max_tilt_deg = max_tilt
            self._se3._tan_max_tilt = math.tan(math.radians(max_tilt))

        # 3) Attach 16-sector 3D spherical obstacle radar
        if self.enable_radar3d and self.radar3d is None:
            self.radar3d = Radar3DSensorV27(self.scene_dir)

        # 4) Compute A + B + P 3-Point Pilot/RC Standing Position Recommendation
        if self.enable_pilot_station:
            if self.pilot_recommender is None:
                self.pilot_recommender = PilotStationRecommenderV27(self.scene_dir)
            pad_a_xy = (float(self._pad_A_pos[0]), float(self._pad_A_pos[1]))
            pad_b_xy = (float(self._pad_B_pos[0]), float(self._pad_B_pos[1]))
            self.pilot_station_plan = self.pilot_recommender.recommend(pad_a_xy, pad_b_xy, top_k=3)
            if self.pilot_station_mode == "custom" and self.custom_pilot_xy is not None:
                self.active_pilot_xy = self.custom_pilot_xy
            elif self.pilot_station_mode == "pad_a":
                self.active_pilot_xy = pad_a_xy
            else:
                # Default "recommended": stand at A if A is clear, else move pilot to Top-1 recommended mountain station P!
                if self.pilot_station_plan["stand_at_a"]["ok"]:
                    self.active_pilot_xy = pad_a_xy
                elif self.pilot_station_plan["recommended_pilot_station"] is not None:
                    bp = self.pilot_station_plan["recommended_pilot_station"]
                    self.active_pilot_xy = (float(bp["x"]), float(bp["y"]))
                else:
                    self.active_pilot_xy = pad_a_xy

        self._v27_link_steps = 0
        self._v27_link_clear_steps = 0
        self._v27_link_dropout_risk_steps = 0
        self._v27_min_o4_bars = 5
        self._v27_min_radar3d_m = 100.0
        self._v27_radar3d_hit_steps = 0
        self._v27_radar3d_steps = 0

        if isinstance(obs, dict):
            self._enrich_obs_v27(obs)
        if info is not None:
            info["v27_pilot_station_plan"] = self.pilot_station_plan
        return ret

    def _enrich_obs_v27(self, obs: Dict[str, Any]) -> None:
        """Attach v2.7 electro-thermal, 16-sector 3D radar, and live P->UAV O4 link telemetry to obs."""
        if isinstance(self._propulsion, V27StdPropulsionBattery):
            obs["v27_voltage_V"] = round(self._propulsion.voltage_V, 2)
            obs["v27_current_A"] = round(self._propulsion.current_A, 1)
            obs["v27_batt_temp_c"] = round(self._propulsion.batt_temp_c, 1)
            obs["v27_power_kW"] = round(self._propulsion.power_kW, 2)

        uav_pos = obs.get("uav_pos")
        if uav_pos is not None:
            pos_arr = np.asarray(uav_pos, dtype=np.float64)
            vel_arr = np.asarray(obs.get("uav_vel", (1.0, 0.0, 0.0)), dtype=np.float64)
            yaw_rad = math.atan2(float(vel_arr[1]), float(vel_arr[0])) if math.hypot(vel_arr[0], vel_arr[1]) > 0.5 else 0.0

            if self.radar3d is not None:
                r_scan = self.radar3d.scan(pos_arr, yaw_rad=yaw_rad)
                obs["v27_radar3d_min_m"] = r_scan["min_dist_m"]
                obs["v27_radar3d_front_m"] = r_scan["front_min_m"]
                obs["v27_radar3d_side_m"] = r_scan["side_min_m"]
                obs["v27_radar3d_n_hits"] = r_scan["n_hits"]
                obs["v27_radar3d_sectors"] = r_scan["sector_dist_m"].tolist()
                self._v27_radar3d_steps += 1
                if r_scan["n_hits"] > 0:
                    self._v27_radar3d_hit_steps += 1
                    self._v27_min_radar3d_m = min(self._v27_min_radar3d_m, float(r_scan["min_dist_m"]))

            if self.pilot_recommender is not None and self.active_pilot_xy is not None:
                lk = self.pilot_recommender.evaluate_live_link(self.active_pilot_xy, pos_arr)
                obs["v27_pilot_xy"] = list(self.active_pilot_xy)
                obs["v27_o4_bars_est"] = lk["o4_bars_est"]
                obs["v27_link_canopy_clr_m"] = lk["canopy_clr_m"]
                obs["v27_link_los_clear"] = lk["los_clear"]
                self._v27_link_steps += 1
                if lk["los_clear"]:
                    self._v27_link_clear_steps += 1
                if lk["o4_bars_est"] <= 1:
                    self._v27_link_dropout_risk_steps += 1
                self._v27_min_o4_bars = min(self._v27_min_o4_bars, int(lk["o4_bars_est"]))

    def step(self, action: Any):
        res = super().step(action)
        if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], dict):
            self._enrich_obs_v27(res[0])
        elif isinstance(res, dict):
            self._enrich_obs_v27(res)
        return res

    def run_episode(self, policy: Any, telemetry_hz: float = 1.0, seed: Optional[int] = None) -> Dict[str, Any]:
        """Run full episode and append v2.7 electro-thermal, 3D radar, and A+B+P link metrics."""
        # Wrap policy.step_control lightly to sample 1Hz v2.7 radar & live P->UAV link during episode
        orig_step = policy.step_control
        last_sample_t = [-999.0]

        def wrapped_step(obs: Dict[str, Any]):
            t_now = float(obs.get("t_s", 0.0))
            if t_now - last_sample_t[0] >= 1.0:
                last_sample_t[0] = t_now
                self._enrich_obs_v27(obs)
            return orig_step(obs)

        policy.step_control = wrapped_step
        try:
            out = super().run_episode(policy, telemetry_hz=telemetry_hz, seed=seed)
        finally:
            policy.step_control = orig_step

        if isinstance(self._propulsion, V27StdPropulsionBattery):
            out["v27_battery"] = {
                "min_voltage_V": round(self._propulsion.min_voltage_V, 2),
                "max_current_A": round(self._propulsion.max_current_A, 1),
                "max_batt_temp_c": round(self._propulsion.max_batt_temp_c, 1),
                "voltage_sag_warn_s": round(self._propulsion.voltage_sag_warn_s, 1),
                "thermal_warn_s": round(self._propulsion.thermal_warn_s, 1),
                "wh_per_pct_used": round(self._propulsion.wh_per_pct, 2),
            }
        out["v27_radar3d"] = {
            "sample_steps": self._v27_radar3d_steps,
            "hit_frac": round(self._v27_radar3d_hit_steps / max(1, self._v27_radar3d_steps), 3),
            "min_obstacle_m": round(self._v27_min_radar3d_m, 2) if self._v27_min_radar3d_m < 99.0 else None,
        }
        out["v27_pilot_station"] = {
            "mode": self.pilot_station_mode,
            "active_pilot_xy": list(self.active_pilot_xy) if self.active_pilot_xy is not None else None,
            "stand_at_a_ok": self.pilot_station_plan["stand_at_a"]["ok"] if self.pilot_station_plan else None,
            "recommended_station": self.pilot_station_plan["recommended_pilot_station"] if self.pilot_station_plan else None,
            "top_pilot_stations": self.pilot_station_plan["top_pilot_stations"] if self.pilot_station_plan else [],
            "live_link_clear_frac": round(self._v27_link_clear_steps / max(1, self._v27_link_steps), 3),
            "live_link_dropout_risk_steps": self._v27_link_dropout_risk_steps,
            "live_min_o4_bars": self._v27_min_o4_bars,
        }
        return out
