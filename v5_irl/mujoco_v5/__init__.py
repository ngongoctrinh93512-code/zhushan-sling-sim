"""V5.0 MuJoCo 3D Physics, Upgraded Scene, Airframes, and Closed-Loop Sortie Package."""

from .airframes_v5 import (
    V5_ACTION_PROFILES,
    V5_AIRFRAMES,
    V5PropulsionBattery,
    build_v5_world_mjcf,
    get_airframe_spec,
    v5_soc_drop_to_wh,
    v5_wh_to_soc_drop,
)
from .mujoco_closed_loop import (
    V5MissionRunner,
    run_closed_loop_sortie,
    run_mujoco_physics_grid,
)
from .scene_v5_builder import DEFAULT_V5_SCENE_DIR, build_v5_case80505_scene

__all__ = [
    "DEFAULT_V5_SCENE_DIR",
    "V5_ACTION_PROFILES",
    "V5_AIRFRAMES",
    "V5MissionRunner",
    "V5PropulsionBattery",
    "build_v5_case80505_scene",
    "build_v5_world_mjcf",
    "get_airframe_spec",
    "run_closed_loop_sortie",
    "run_mujoco_physics_grid",
    "v5_soc_drop_to_wh",
    "v5_wh_to_soc_drop",
]
