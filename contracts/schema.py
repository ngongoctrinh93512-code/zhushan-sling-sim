from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

MJCF_NAMES = {
    'hfield': 'terrain_hfield',
    'terrain_geom': 'terrain_geom',
    'site_A': 'pad_A',
    'site_B': 'pad_B',
    'uav_body': 'uav_t100',
    'uav_joint': 'uav_freejoint',
    'uav_center': 'uav_center',
    'hook_top': 'hook_top',
    'sling_prefix': 'sling_seg_',
    'sling_joint_prefix': 'sling_ball_',
    'hook_body': 'sling_hook',
    'hook_site': 'hook_tip',
    'payload_body': 'bamboo_bundle',
    'payload_joint': 'bundle_freejoint',
    'payload_attach': 'bundle_attach',
    'hook_weld': 'hook_weld',
    'actuators': ('act_fz', 'act_tx', 'act_ty', 'act_tz'),
    'cameras': ('cam_overview', 'cam_chase', 'cam_sling', 'cam_topdown'),
}

CONSTANTS = {
    'g': 9.81,
    'rho_air': 1.15,
    'm_uav_kg': 78.0,
    'm_payload_kg': 70.4,
    'sling_length_m': 12.0,
    'sling_segments': 8,
    'battery_kwh': 2.132,
    'battery_dod': 0.90,
    'battery_usable_kwh': 1.9188,
    'p_eff_kw_median': 11.0,
    'hover_kw_148kg': 19.2,
    'cruise_kw_148kg': 9.5,
    'cycle_intercept_s': 74.6,
    'cruise_speed_ms': 11.98,
}

@dataclass
class SimConfig:
    m_uav_kg: float = 78.0
    m_payload_kg: float = 70.4
    sling_length_m: float = 12.0
    sling_segments: int = 8
    control_mode: str = 'anti_swing'  # 'baseline' or 'anti_swing'
    wind_speed_ms: float = 0.0
    wind_dir_deg: float = 90.0        # 90 deg = pure crosswind (+Y)
    gust_amp_ms: float = 0.0
    cruise_speed_ms: float = 11.98
    cruise_clearance_m: float = 17.0  # UAV AGL clearance (>= sling_length + 5m)
    dt: float = 0.002
    hook_dwell_s: float = 8.0
    release_dwell_s: float = 6.0
    max_time_s: float = 420.0
    telemetry_hz: float = 20.0
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class TelemetryPoint:
    t: float
    phase: str
    uav_pos: List[float]
    uav_quat: List[float]
    uav_vel: List[float]
    bundle_pos: List[float]
    swing_deg: float
    tension_N: float
    thrust_N: float
    power_kW: float
    energy_Wh: float
    soc: float
    min_clearance_m: float
    collision_flag: bool

@dataclass
class SimResult:
    scene_id: str
    success: bool
    failure_reason: str
    control_mode: str
    cycle_time_s: float
    flight_time_s: float
    hook_time_s: float
    max_swing_deg: float
    rms_swing_deg: float
    loaded_max_swing_deg: float
    max_tension_N: float
    mean_power_kW: float
    total_energy_Wh: float
    laps_per_battery: float
    min_bundle_clearance_m: float
    collision_count: int
    delivery_error_m: float
    telemetry: List[Dict[str, Any]] = field(default_factory=list)
