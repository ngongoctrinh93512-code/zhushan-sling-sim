"""Zhushan UAV Bamboo-Sling Gymnasium RL & Multi-Lap MuJoCo Simulation SDK."""

from .env_gym import (
    C_BAT_YUAN,
    C_SWAP_YUAN,
    TAU_SWAP_S,
    ZhushanSlingEnv,
    resolve_scene_dir,
)
from .policy_api import (
    BasePilotPolicy,
    Heuristic90DoDPolicy,
    V5BaselinePolicy,
)
from .spaces import (
    ID_TO_PHASE,
    MUJOCO_ACT_NAMES,
    MUJOCO_OBS_DIM,
    MUJOCO_OBS_NAMES,
    PHASE_LIST,
    PHASE_TO_ID,
    REDUCED_ACT_NAMES,
    REDUCED_OBS_DIM,
    REDUCED_OBS_NAMES,
    kg_to_payload_ratio,
    make_mujoco_action_space,
    make_mujoco_observation_space,
    make_reduced_action_space,
    make_reduced_observation_space,
    mult_to_speed_ratio,
    pack_mujoco_obs,
    pack_reduced_obs,
    payload_ratio_to_kg,
    speed_ratio_to_mult,
    unpack_mujoco_obs,
    unpack_reduced_obs,
)

__all__ = [
    "ZhushanSlingEnv",
    "BasePilotPolicy",
    "V5BaselinePolicy",
    "Heuristic90DoDPolicy",
    "resolve_scene_dir",
    "C_BAT_YUAN",
    "C_SWAP_YUAN",
    "TAU_SWAP_S",
    "PHASE_LIST",
    "PHASE_TO_ID",
    "ID_TO_PHASE",
    "REDUCED_OBS_NAMES",
    "REDUCED_OBS_DIM",
    "REDUCED_ACT_NAMES",
    "MUJOCO_OBS_NAMES",
    "MUJOCO_OBS_DIM",
    "MUJOCO_ACT_NAMES",
    "make_reduced_observation_space",
    "make_reduced_action_space",
    "make_mujoco_observation_space",
    "make_mujoco_action_space",
    "pack_reduced_obs",
    "unpack_reduced_obs",
    "pack_mujoco_obs",
    "unpack_mujoco_obs",
    "payload_ratio_to_kg",
    "kg_to_payload_ratio",
    "speed_ratio_to_mult",
    "mult_to_speed_ratio",
    "load_site_manifest",
    "get_site_spec",
    "build_dynamic_pad_scene",
    "query_point_context",
    "query_file_context",
    "save_context_bundle",
    "evaluate_policy",
    "DEFAULT_DR_AIRFRAMES",
    "DomainRandomizationWrapper",
    "ObservationNormalizeWrapper",
    "RunningMeanStd",
    "SafetyShapingWrapper",
    "make_vec_env",
    "TrainedHighLevelPolicy",
    "ResidualControlPolicy",
]

from .site_library import load_site_manifest, get_site_spec, build_dynamic_pad_scene
from .geo_context import query_point_context, query_file_context, save_context_bundle
from .evaluator import evaluate_policy

# --- VectorEnv, Domain Randomization & RL Starters ---
from .wrappers import (
    DEFAULT_DR_AIRFRAMES,
    DomainRandomizationWrapper,
    ObservationNormalizeWrapper,
    RunningMeanStd,
    SafetyShapingWrapper,
    make_vec_env,
)
from .rl_starters import (
    TrainedHighLevelPolicy,
    ResidualControlPolicy,
)

# --- v2.1 Signal Occlusion & Empirical Dwell Calibration ---
from .spaces import (
    SIGNAL_OBS_DIM,
    SIGNAL_OBS_NAMES,
    pack_signal_obs,
    unpack_signal_obs,
)
from .signal_occlusion import (
    DEFAULT_CALIBRATION_PATH,
    EmpiricalDwellSampler,
    MountainSignalModel,
    RTK_FIX,
    RTK_FLOAT,
    RTK_SINGLE,
    compute_sky_occlusion_frac,
    load_empirical_calibration,
)
__all__ += [
    "SIGNAL_OBS_DIM",
    "SIGNAL_OBS_NAMES",
    "pack_signal_obs",
    "unpack_signal_obs",
    "DEFAULT_CALIBRATION_PATH",
    "EmpiricalDwellSampler",
    "MountainSignalModel",
    "RTK_FIX",
    "RTK_FLOAT",
    "RTK_SINGLE",
    "compute_sky_occlusion_frac",
    "load_empirical_calibration",
]

from .rc_link_model import (
    RCLinkStateTracker,
    compute_rc_link_budget,
    compute_single_hop_link,
    suggest_ridge_relay_pos,
)
__all__ += [
    "RCLinkStateTracker",
    "compute_rc_link_budget",
    "compute_single_hop_link",
    "suggest_ridge_relay_pos",
]

# --- v2.3+ UAV Attitude & Euler Angle Interface (intrinsic ZYX ENU) ---
from .spaces import (
    ATTITUDE_OBS_DIM,
    ATTITUDE_OBS_NAMES,
    EULER_CONVENTION,
    euler_zyx_to_quat_wxyz,
    pack_attitude_obs,
    quat_wxyz_to_euler_zyx,
    unpack_attitude_obs,
)
__all__ += [
    "ATTITUDE_OBS_DIM",
    "ATTITUDE_OBS_NAMES",
    "EULER_CONVENTION",
    "euler_zyx_to_quat_wxyz",
    "pack_attitude_obs",
    "quat_wxyz_to_euler_zyx",
    "unpack_attitude_obs",
]

# --- v2.4 Downward mmWave Radar, Sling Tension q_std & Altitude Limit Regimes ---
from .spaces import (
    RADAR_MMWAVE_MAX_RANGE_M,
    RADAR_TENSION_OBS_DIM,
    RADAR_TENSION_OBS_NAMES,
    pack_radar_tension_obs,
    unpack_radar_tension_obs,
)
from .env_gym import (
    ALT_LIMIT_REGIMES,
    ANTI_SWING_MODES,
    V26_PRESETS,
    make_v26_onboard_env,
    make_v26_oracle_env,
    resolve_alt_limit_config,
)
__all__ += [
    "RADAR_MMWAVE_MAX_RANGE_M",
    "RADAR_TENSION_OBS_DIM",
    "RADAR_TENSION_OBS_NAMES",
    "pack_radar_tension_obs",
    "unpack_radar_tension_obs",
    "ALT_LIMIT_REGIMES",
    "ANTI_SWING_MODES",
    "V26_PRESETS",
    "resolve_alt_limit_config",
    "make_v26_onboard_env",
    "make_v26_oracle_env",
]
