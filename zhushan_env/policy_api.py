"""Hierarchical Pilot Policy SDK for Zhushan UAV Bamboo-Sling Platform.

Provides three clean pluggable decision tiers:
  1. Site / pad selection: select_start_pad(site_info)
  2. Lap-level economic & trajectory planning: plan_next_lap(lap_obs)
  3. 20 Hz real-time flight control override: step_control(rt_obs)

Includes two ready-to-run reference policies:
  - V5BaselinePolicy: Frozen calibrated V5.0 Rust-IRL Bellman pilot
    (piece_ton, c_swap=18.66 RMB, b_safe=20.88%) using exact
    rust_irl.solve_bellman (p_cont >= 0.5) + built-in V5 anti-swing controller.
  - Heuristic90DoDPolicy: Naive engineering baseline flying until SOC <= 15%.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[1]
V5_IRL_ROOT = SIM_ROOT / "v5_irl"
DEFAULT_V5_RESULTS_PATH = V5_IRL_ROOT / "v5_results.json"


def _ensure_v5_paths() -> None:
    for p in (str(SIM_ROOT), str(V5_IRL_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _default_payload_for_airframe(airframe: str) -> float:
    defaults = {
        "T100S": 72.0,
        "T100": 67.0,
        "T70": 51.0,
        "Future120": 100.0,
    }
    return float(defaults.get(str(airframe), 72.0))


class BasePilotPolicy:
    """Base class for collaborator policies with 3 pluggable hierarchical hooks."""

    name: str = "BasePilotPolicy"

    def reset(self, site_info: Optional[Dict[str, Any]] = None) -> None:
        """Optional hook invoked at the start of every episode."""
        return None

    def select_start_pad(self, site_info: Dict[str, Any]) -> Dict[str, Any]:
        """Tier-1 hook: choose staging pad A coordinates and UAV vs ground mode.

        Args:
            site_info: Dict with site geometry (pad_a_xy or pad_A, pad_B,
                d_m, dh_m, slope_far_deg, elev_base_m, scene_id).

        Returns:
            Dict {"pad_a_xy": (x, y), "use_uav": bool}.
        """
        pad_a = site_info.get("pad_a_xy")
        if pad_a is None:
            pad_a_full = site_info.get("pad_A", (0.0, 0.0, 0.0))
            pad_a = (float(pad_a_full[0]), float(pad_a_full[1]))
        else:
            pad_a = (float(pad_a[0]), float(pad_a[1]))
        return {
            "pad_a_xy": pad_a,
            "use_uav": True,
        }

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Tier-2 hook: decide after each lap whether to continue, swap battery, or stop.

        Args:
            lap_obs: Dict with soc_pct, lap_idx, max_laps, airframe,
                d_m, dh_m, slope_far_deg, elev_base_m, wind_ms,
                payload_kg, cap_kg, nominal_kwh, last_lap_stats.

        Returns:
            Dict with keys:
              - action: "continue" | "swap_battery" | "stop_job"
              - payload_kg: float mass for the next lap
              - v_cruise_ms: Optional[float] cruise speed override (None = airframe default)
              - h_margin_m: Optional[float] terrain clearance margin override
              - waypoints_xyz: Optional[list] custom corridor waypoints
        """
        soc_pct = float(lap_obs.get("soc_pct", 0.0))
        lap_idx = int(lap_obs.get("lap_idx", 1))
        max_laps = int(lap_obs.get("max_laps", 6))
        airframe = str(lap_obs.get("airframe", "T100S"))
        payload_kg = float(lap_obs.get("payload_kg", _default_payload_for_airframe(airframe)))

        action = "continue" if (soc_pct > 25.0 and lap_idx < max_laps) else "swap_battery"
        return {
            "action": action,
            "payload_kg": payload_kg,
            "v_cruise_ms": None,
            "h_margin_m": None,
            "waypoints_xyz": None,
        }

    def step_control(self, rt_obs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Tier-3 hook (20 Hz): optional low-level flight control override.

        Return None to use the verified built-in V5 ZVD + active anti-swing
        waypoint tracker, OR return one of:
          - {"vel_cmd_xyz": [vx, vy, vz]} (world-frame velocity command, safely clipped)
          - {"acc_cmd_xyz": [ax, ay, az]} (world-frame acceleration command, safely clipped)
          - {"residual_action": [dvx, dvy, dvz, anti_swing_gain_scale]} (normalized [-1, 1]^4)
        """
        return None


class V5BaselinePolicy(BasePilotPolicy):
    """Frozen calibrated V5.0 Rust-IRL Bellman pilot policy.

    Loads calibrated structural parameters from v5_results.json
    (piece_ton, c_swap=18.66 RMB, b_safe=20.88%) and evaluates
    rust_irl.solve_bellman exactly at every post-lap decision point.
    """

    name: str = "V5BaselinePolicy"

    def __init__(
        self,
        v5_results_path: Union[str, Path] = DEFAULT_V5_RESULTS_PATH,
        regime: Optional[str] = None,
        c_swap: Optional[float] = None,
        p_cont_threshold: float = 0.5,
        min_rem_soc_pct: float = 10.5,
    ) -> None:
        _ensure_v5_paths()
        import physics_layer as pl
        import rust_irl as ri

        self._pl = pl
        self._ri = ri
        self.v5_results_path = Path(v5_results_path)
        with self.v5_results_path.open("r", encoding="utf-8") as f:
            res = json.load(f)

        self.theta_main: Dict[str, Any] = dict(res["theta_main"])
        self.phi_models: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in res["phi_models"].items()
        }
        self.regime: str = str(regime if regime is not None else self.theta_main.get("regime", "piece_ton"))
        self.c_swap: float = float(c_swap if c_swap is not None else self.theta_main.get("c_swap", 18.66))
        self.b_safe: float = float(self.theta_main.get("b_safe", 20.87774770490189))
        self.p_cont_threshold: float = float(p_cont_threshold)
        self.min_rem_soc_pct: float = float(min_rem_soc_pct)
        self._bellman_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def _get_phi(self, airframe: str) -> Dict[str, Any]:
        if airframe in self.phi_models:
            return self.phi_models[airframe]
        return self.phi_models["T100S"]

    def evaluate_bellman(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Solve or fetch cached 51-state Rust Bellman curves and interpolate at current SOC."""
        airframe = str(lap_obs.get("airframe", "T100S"))
        phi = self._get_phi(airframe)

        d_m = float(lap_obs.get("d_m", 255.0))
        dh_m = float(lap_obs.get("dh_m", -50.4))
        slope_far_deg = float(lap_obs.get("slope_far_deg", 24.5))
        elev_base_m = float(lap_obs.get("elev_base_m", 580.0))
        wind_ms = float(lap_obs.get("wind_ms", 4.0))
        payload_kg = float(lap_obs.get("payload_kg", _default_payload_for_airframe(airframe)))
        b_start = float(lap_obs.get("start_soc_pct", self._ri.B_START_DEFAULT))
        soc_pct = float(np.clip(lap_obs.get("soc_pct", b_start), 0.0, 100.0))
        nom_kwh = float(lap_obs.get("nominal_kwh", phi.get("nominal_kwh", 2.1525)))

        cache_key = (
            airframe,
            round(d_m, 1),
            round(dh_m, 1),
            round(slope_far_deg, 1),
            round(elev_base_m, 0),
            round(wind_ms, 2),
            round(payload_kg, 1),
            round(b_start, 1),
            round(nom_kwh, 4),
            self.regime,
            round(self.c_swap, 3),
        )
        cached = self._bellman_cache.get(cache_key)
        if cached is None:
            z_dict = {
                "d_m": d_m,
                "dh_m": dh_m,
                "slope_far_deg": slope_far_deg,
                "elev_base_m": elev_base_m,
                "wind_ms": wind_ms,
                "payload_kg": payload_kg,
                "b_start": b_start,
            }
            sol = self._ri.solve_bellman(
                z_dict,
                phi,
                self.theta_main,
                regime=self.regime,
                c_swap=self.c_swap,
                nominal_kwh=nom_kwh,
            )
            _, e_wh_nom = self._pl.predict_lap_physics(
                d_m, dh_m, slope_far_deg, elev_base_m, wind_ms, payload_kg, phi
            )
            cached = {
                "v1": np.asarray(sol["v1"][0], dtype=np.float64),
                "v0": np.asarray(sol["v0"][0], dtype=np.float64),
                "p_cont": np.asarray(sol["p_cont"][0], dtype=np.float64),
                "e_wh_nom": float(e_wh_nom),
            }
            self._bellman_cache[cache_key] = cached

        soc_grid = self._ri.SOC_GRID
        v_cont = float(np.interp(soc_pct, soc_grid, cached["v1"]))
        v_swap = float(np.interp(soc_pct, soc_grid, cached["v0"]))
        p_cont = float(np.interp(soc_pct, soc_grid, cached["p_cont"]))

        last_stats = lap_obs.get("last_lap_stats") or {}
        e_est = float(last_stats.get("lap_energy_wh", cached["e_wh_nom"]))
        drop_next = float(self._pl.soc_drop(e_est, soc_pct, nominal_kwh=nom_kwh))
        rem_soc = soc_pct - drop_next
        feasible = rem_soc >= self.min_rem_soc_pct

        return {
            "v_cont": v_cont,
            "v_swap": v_swap,
            "p_cont": p_cont if feasible else 0.0,
            "delta_soc_next": drop_next,
            "projected_soc_next": rem_soc,
            "feasible": bool(feasible),
        }

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Continue iff Rust Bellman continuation probability p_cont >= 0.5 and feasible."""
        airframe = str(lap_obs.get("airframe", "T100S"))
        lap_idx = int(lap_obs.get("lap_idx", 1))
        max_laps = int(lap_obs.get("max_laps", 6))
        payload_kg = float(lap_obs.get("payload_kg", _default_payload_for_airframe(airframe)))

        ev = self.evaluate_bellman(lap_obs)
        can_cont = (
            ev["feasible"]
            and ev["p_cont"] >= self.p_cont_threshold
            and lap_idx < max_laps
        )
        return {
            "action": "continue" if can_cont else "swap_battery",
            "payload_kg": payload_kg,
            "v_cruise_ms": None,
            "h_margin_m": None,
            "waypoints_xyz": None,
            "v_cont": ev["v_cont"],
            "v_swap": ev["v_swap"],
            "p_cont": ev["p_cont"],
        }


class Heuristic90DoDPolicy(BasePilotPolicy):
    """Engineering 90%-DoD heuristic baseline: keeps flying until SOC <= 15%."""

    name: str = "Heuristic90DoDPolicy"

    def __init__(self, soc_threshold_pct: float = 15.0) -> None:
        self.soc_threshold_pct = float(soc_threshold_pct)

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        soc_pct = float(lap_obs.get("soc_pct", 0.0))
        lap_idx = int(lap_obs.get("lap_idx", 1))
        max_laps = int(lap_obs.get("max_laps", 6))
        airframe = str(lap_obs.get("airframe", "T100S"))
        payload_kg = float(lap_obs.get("payload_kg", _default_payload_for_airframe(airframe)))

        cont = (soc_pct > self.soc_threshold_pct) and (lap_idx < max_laps)
        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": payload_kg,
            "v_cruise_ms": None,
            "h_margin_m": None,
            "waypoints_xyz": None,
        }
