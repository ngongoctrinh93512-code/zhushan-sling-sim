#!/usr/bin/env python3
"""Unit & regression tests for elevation optimization v2.4 (E2).

Covers:
  - TerrainQuery & _FastTerrainQuery new interfaces, vector/scalar parity, OOB clamp, graceful fallback
  - ZhushanSlingEnv radar_surface_mode (empirical_3m / cop30_bare / legacy_chm) and canopy_safety_mode
  - K1-audited Bugs 1..5 regression assertions (incl. canopy failure reason & priority, same-point
    canopy clearance, elev_base_m alignment, CHM row0=y_min orientation, reduced radar lock cap)
  - mmwave_f14_6 <-> dem30m_f14_8 handoff on real cop30_z_grid and 30m deterministic cell rounding
  - Observation/action space 100% compatibility, real scenes_20 & mock-scene MuJoCo rollout smoke

Run (CPU only):
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/data/bamboo_mujoco_sim \
    /data/bamboo_mujoco_sim/.venv/bin/python /data/bamboo_mujoco_sim/zhushan_env/test_elevation_v24.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
if str(SIM_ROOT / "v5_irl") not in sys.path:
    sys.path.insert(0, str(SIM_ROOT / "v5_irl"))

import zhushan_env as ze  # noqa: E402
from src.terrain.elevation import TerrainQuery  # noqa: E402
from v5_irl.mujoco_v5.mujoco_closed_loop import _FastTerrainQuery  # noqa: E402
from zhushan_env.env_gym import ZhushanSlingEnv, slope_tol_m  # noqa: E402
from zhushan_env.spaces import RADAR_MMWAVE_MAX_RANGE_M, unpack_radar_tension_obs  # noqa: E402

SCENES_20 = SIM_ROOT / "zhushan_env" / "scenes_20"
CASE_V5_DIR = SIM_ROOT / "v5_irl" / "scenes" / "case80505_v5"
BACKUP_DIR = SIM_ROOT / ".bak_pre_elev_v24_20261226"

# Files we must NEVER symlink into a temp dir (they are written as fresh independent files).
_NEVER_SYMLINK = {
    "scene_meta.json",
    "z_grid.npy",
    "cop30_z_grid.npy",
    "radar_offset_3m.npy",
    "radar_weight_3m.npy",
    "radar_surface_meta.json",
}


def _manual_bilinear(field: np.ndarray, x: float, y: float, x_min: float, x_max: float, y_min: float, y_max: float) -> float:
    ny, nx = field.shape
    fx = min(max((x - x_min) / (x_max - x_min) * (nx - 1), 0.0), float(nx - 1))
    fy = min(max((y - y_min) / (y_max - y_min) * (ny - 1), 0.0), float(ny - 1))
    ix = min(int(math.floor(fx)), nx - 2)
    iy = min(int(math.floor(fy)), ny - 2)
    tx, ty = fx - ix, fy - iy
    return float(
        (1 - tx) * (1 - ty) * field[iy, ix]
        + tx * (1 - ty) * field[iy, ix + 1]
        + (1 - tx) * ty * field[iy + 1, ix]
        + tx * ty * field[iy + 1, ix + 1]
    )


def _make_synthetic_tq_dir(td: Path, with_optional: bool = True, with_weight: bool = True) -> tuple[Path, np.ndarray, np.ndarray]:
    x_min, x_max, y_min, y_max = -20.0, 60.0, -30.0, 30.0
    nx, ny = 17, 13
    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    xx, yy = np.meshgrid(xs, ys)
    z = (0.2 * xx - 0.1 * yy + 12.0).astype(np.float32)
    meta = {
        "scene_id": "mock_tq_v24",
        "z_grid_path": "z_grid.npy",
        "x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max,
        "nx": nx, "ny": ny, "dx": (x_max - x_min) / (nx - 1), "dy": (y_max - y_min) / (ny - 1),
        "z_origin": 500.0, "z_span": 20.0,
        "pad_A": [0.0, 0.0, 10.0], "pad_B": [40.0, 10.0, 12.0],
    }
    (td / "scene_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.save(td / "z_grid.npy", z)
    np.save(td / "chm_grid_1m.npy", np.full((61, 81), 9.0, dtype=np.float32))

    if with_optional:
        # Deliberately non-square 3m-like grid whose resolution differs from z_grid
        nx3, ny3 = 27, 21
        x3 = np.linspace(x_min, x_max, nx3)
        y3 = np.linspace(y_min, y_max, ny3)
        gx3, gy3 = np.meshgrid(x3, y3)
        offset = (2.5 + 0.03 * gx3 - 0.02 * gy3).astype(np.float32)
        weight = (0.3 + 0.1 * np.ones_like(gx3) * ((gx3 - x_min) / (x_max - x_min))).astype(np.float32)
        cop30 = (z.astype(np.float64) + 6.5 - 0.04 * xx).astype(np.float32)
        np.save(td / "cop30_z_grid.npy", cop30)
        np.save(td / "radar_offset_3m.npy", offset)
        if with_weight:
            np.save(td / "radar_weight_3m.npy", weight)
        (td / "radar_surface_meta.json").write_text(
            json.dumps({"version": "mock_v24", "grid_3m": {"nx": nx3, "ny": ny3}}), encoding="utf-8"
        )
    return td / "scene_meta.json", z, np.load(td / "cop30_z_grid.npy") if with_optional else None


def _make_mock_mujoco_scene(td: Path, base_scene_dir: Path, offset_val: float = 8.0, cop30_delta: float = -5.0) -> Path:
    """Clone a real scene into a temp dir via symlinks for assets + fresh copies of mutable grids.

    Never writes anything into base_scene_dir or scenes_20.
    """
    for item in base_scene_dir.iterdir():
        if item.name in _NEVER_SYMLINK:
            continue
        os.symlink(str(item), str(td / item.name))
    meta = json.loads((base_scene_dir / "scene_meta.json").read_text(encoding="utf-8"))
    z = np.load(base_scene_dir / "z_grid.npy").astype(np.float32)
    np.save(td / "z_grid.npy", z)  # independent real file, never a symlink
    meta["z_grid_path"] = str(td / "z_grid.npy")
    meta["terrain_xml_path"] = str((base_scene_dir / "terrain.xml").resolve())
    (td / "scene_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    ny, nx = z.shape
    nx3 = int(round((meta["x_max"] - meta["x_min"]) / 3.0)) + 1
    ny3 = int(round((meta["y_max"] - meta["y_min"]) / 3.0)) + 1
    np.save(td / "cop30_z_grid.npy", (z.astype(np.float64) + cop30_delta).astype(np.float32))
    np.save(td / "radar_offset_3m.npy", np.full((ny3, nx3), offset_val, dtype=np.float32))
    np.save(td / "radar_weight_3m.npy", np.full((ny3, nx3), 0.42, dtype=np.float32))
    (td / "radar_surface_meta.json").write_text(
        json.dumps({"version": "mock_env_v24", "offset_const_m": offset_val}), encoding="utf-8"
    )
    return td


def _assert_no_nan_tree(obj, where: str = "root") -> None:
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite float at {where}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_tree(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_tree(v, f"{where}[{i}]")
    elif isinstance(obj, np.ndarray) and np.issubdtype(obj.dtype, np.floating):
        assert np.all(np.isfinite(obj)), f"Non-finite array at {where}"


def test_01_terrain_query_interfaces_and_fallback() -> None:
    xs_probe = np.array([-999.0, -10.0, 0.0, 13.7, 40.0, 999.0])
    ys_probe = np.array([999.0, 5.0, -12.3, 4.5, -30.0, -999.0])

    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        meta_p, z, cop = _make_synthetic_tq_dir(td, with_optional=True)
        tq = TerrainQuery(meta_p)
        ftq = _FastTerrainQuery(tq)

        assert tq.has_cop30_ground is True and ftq.has_cop30_ground is True
        assert tq.has_empirical_radar_surface is True and ftq.has_empirical_radar_surface is True
        assert tq.radar_surface_meta["version"] == "mock_v24"
        assert ftq.radar_surface_meta["version"] == "mock_v24"

        for x, y in zip(xs_probe, ys_probe):
            ref_cop = _manual_bilinear(cop, x, y, tq.x_min, tq.x_max, tq.y_min, tq.y_max)
            v_tq = tq.get_elevation_cop30(float(x), float(y))
            v_f = ftq.get_elevation_cop30(float(x), float(y))
            assert isinstance(v_tq, float) and isinstance(v_f, float)
            assert abs(v_tq - ref_cop) < 1e-5 and abs(v_f - ref_cop) < 1e-5, (x, y, v_tq, v_f, ref_cop)

            ref_off = _manual_bilinear(tq.radar_offset_3m, x, y, tq.x_min, tq.x_max, tq.y_min, tq.y_max)
            o_tq = tq.get_radar_surface_offset(float(x), float(y))
            o_f = ftq.get_radar_surface_offset(float(x), float(y))
            assert abs(o_tq - ref_off) < 1e-5 and abs(o_f - ref_off) < 1e-5

            ref_w = _manual_bilinear(tq.radar_weight_3m, x, y, tq.x_min, tq.x_max, tq.y_min, tq.y_max)
            w_tq = tq.get_radar_surface_weight(float(x), float(y))
            w_f = ftq.get_radar_surface_weight(float(x), float(y))
            assert abs(w_tq - ref_w) < 1e-5 and abs(w_f - ref_w) < 1e-5

            assert abs(tq.get_radar_surface_elevation(x, y) - (tq.get_elevation(x, y) + ref_off)) < 1e-5
            assert abs(ftq.get_radar_surface_elevation(x, y) - (ftq.get_elevation(x, y) + ref_off)) < 1e-5

        # Vector parity & exact equality between the two classes
        v_cop_tq, v_cop_f = tq.get_elevation_cop30(xs_probe, ys_probe), ftq.get_elevation_cop30(xs_probe, ys_probe)
        v_off_tq, v_off_f = tq.get_radar_surface_offset(xs_probe, ys_probe), ftq.get_radar_surface_offset(xs_probe, ys_probe)
        v_w_tq, v_w_f = tq.get_radar_surface_weight(xs_probe, ys_probe), ftq.get_radar_surface_weight(xs_probe, ys_probe)
        v_rs_tq, v_rs_f = tq.get_radar_surface_elevation(xs_probe, ys_probe), ftq.get_radar_surface_elevation(xs_probe, ys_probe)
        assert np.allclose(v_cop_tq, v_cop_f, atol=1e-9)
        assert np.allclose(v_off_tq, v_off_f, atol=1e-9)
        assert np.allclose(v_w_tq, v_w_f, atol=1e-9)
        assert np.allclose(v_rs_tq, v_rs_f, atol=1e-9)
        # Out-of-bounds clamping matches edge values
        assert abs(float(tq.get_elevation_cop30(-999.0, 0.0)) - float(tq.get_elevation_cop30(tq.x_min, 0.0))) < 1e-12
        assert abs(float(tq.get_radar_surface_offset(999.0, 999.0)) - float(tq.get_radar_surface_offset(tq.x_max, tq.y_max))) < 1e-12

        # Precomputed slope grid bilinear interpolation: slope of plane 0.2*x - 0.1*y + const is constant
        dz_dy, dz_dx = np.gradient(tq.z_grid.astype(np.float64), tq.dy, tq.dx)
        slope_grid = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
        for x, y in [(0.0, 0.0), (13.7, 4.5), (-999.0, 999.0), (999.0, -999.0)]:
            ref_s = _manual_bilinear(slope_grid, x, y, tq.x_min, tq.x_max, tq.y_min, tq.y_max)
            s_tq, s_f = tq.get_terrain_slope_deg(x, y), ftq.get_terrain_slope_deg(x, y)
            assert abs(s_tq - ref_s) < 1e-9 and abs(s_f - ref_s) < 1e-9
        s_arr_tq = tq.get_terrain_slope_deg(xs_probe, ys_probe)
        s_arr_f = ftq.get_terrain_slope_deg(xs_probe, ys_probe)
        assert isinstance(s_arr_tq, np.ndarray) and np.allclose(s_arr_tq, s_arr_f, atol=1e-9)

        # Only weight present without offset -> empirical surface flag False, weight still readable
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        meta_p, _, _ = _make_synthetic_tq_dir(td, with_optional=True, with_weight=True)
        (td / "radar_offset_3m.npy").unlink()
        (td / "cop30_z_grid.npy").unlink()
        tq = TerrainQuery(meta_p)
        ftq = _FastTerrainQuery(tq)
        assert not tq.has_empirical_radar_surface and not ftq.has_empirical_radar_surface
        assert not tq.has_cop30_ground and not ftq.has_cop30_ground
        assert tq.get_radar_surface_offset(5.0, 5.0) == 0.0 and ftq.get_radar_surface_offset(5.0, 5.0) == 0.0
        assert np.all(tq.get_radar_surface_offset(xs_probe, ys_probe) == 0.0)
        assert np.all(ftq.get_radar_surface_offset(xs_probe, ys_probe) == 0.0)
        assert abs(tq.get_radar_surface_weight(5.0, 5.0) - ftq.get_radar_surface_weight(5.0, 5.0)) < 1e-9
        assert abs(tq.get_elevation_cop30(5.0, 5.0) - tq.get_elevation(5.0, 5.0)) < 1e-12

    # Fully missing optional rasters + real legacy scene case80505_v5
    with tempfile.TemporaryDirectory() as td_s:
        meta_p, _, _ = _make_synthetic_tq_dir(Path(td_s), with_optional=False)
        tq = TerrainQuery(meta_p)
        ftq = _FastTerrainQuery(tq)
        assert tq.radar_surface_meta == {} and ftq.radar_surface_meta == {}
        assert tq.get_radar_surface_weight(1.0, 2.0) == 0.0 and ftq.get_radar_surface_weight(1.0, 2.0) == 0.0

    tq_legacy = TerrainQuery(CASE_V5_DIR / "scene_meta.json")
    ftq_legacy = _FastTerrainQuery(tq_legacy)
    assert tq_legacy.has_cop30_ground is False and ftq_legacy.has_cop30_ground is False
    assert tq_legacy.has_empirical_radar_surface is False and ftq_legacy.has_empirical_radar_surface is False
    assert np.allclose(tq_legacy.get_elevation_cop30(xs_probe, ys_probe), tq_legacy.get_elevation(xs_probe, ys_probe))
    assert np.allclose(ftq_legacy.get_elevation_cop30(xs_probe, ys_probe), tq_legacy.get_elevation(xs_probe, ys_probe))
    assert np.all(ftq_legacy.get_radar_surface_weight(xs_probe, ys_probe) == 0.0)
    print("[PASS] test_01_terrain_query_interfaces_and_fallback")


def test_02_env_modes_obs_shape_and_space_compatibility() -> None:
    expected_reduced = {(False, False): 9, (True, False): 13, (False, True): 13, (True, True): 17}
    for (sig, rt), dim in expected_reduced.items():
        for mode in ("empirical_3m", "cop30_bare", "legacy_chm"):
            env = ZhushanSlingEnv(
                backend="reduced", scene_dir=CASE_V5_DIR, include_signal_obs=sig,
                include_radar_tension_obs=rt, radar_surface_mode=mode, seed=42,
            )
            try:
                obs, info = env.reset(seed=42)
                assert obs.shape == (dim,) and env.observation_space.contains(obs)
                assert env.action_space.shape == (3,)
                obs2, _, _, _, info2 = env.step(np.array([0.8, 0.85, 0.6], dtype=np.float32))
                assert obs2.shape == (dim,) and env.observation_space.contains(obs2)
                assert np.all(np.isfinite(obs2))
                for k in ("radar_surface_mode_active", "radar_surface_weight", "uav_agl_cop30_m", "uav_agl_radar_surface_m", "terrain_slope_deg"):
                    assert k in info and k in info2
                # case80505_v5 has no radar_offset_3m.npy -> empirical_3m gracefully falls back to legacy_chm
                assert info2["radar_surface_mode_active"] == ("legacy_chm" if mode == "empirical_3m" else mode)
            finally:
                env.close()

    # MuJoCo space dims for 22..36D across modes on case80505_v5 (no new rasters -> legacy fallback)
    for (sig, att, rt, dim) in [
        (False, False, False, 22), (False, False, True, 26), (True, False, True, 30),
        (False, True, True, 32), (True, True, True, 36),
    ]:
        for mode in ("empirical_3m", "cop30_bare", "legacy_chm"):
            env = ZhushanSlingEnv(
                backend="mujoco", scene_dir=CASE_V5_DIR, max_laps=1,
                include_signal_obs=sig, include_attitude_obs=att, include_radar_tension_obs=rt,
                radar_surface_mode=mode, seed=42,
            )
            try:
                obs, info = env.reset(seed=42)
                assert obs.shape == (dim,) and env.observation_space.contains(obs)
                assert env.action_space.shape == (4,)
                assert info["radar_surface_mode_active"] == ("legacy_chm" if mode == "empirical_3m" else mode)
                obs, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))
                assert obs.shape == (dim,) and env.observation_space.contains(obs) and np.all(np.isfinite(obs))
            finally:
                env.close()

    # Mock scene WITH rasters: empirical_3m auto-activates; all 3 modes keep identical spaces
    with tempfile.TemporaryDirectory() as td_s:
        tmp_scene = _make_mock_mujoco_scene(Path(td_s), SCENES_20 / "A0009_S0026", offset_val=8.0, cop30_delta=-5.0)
        shapes = {}
        for mode in ("empirical_3m", "cop30_bare", "legacy_chm"):
            env = ZhushanSlingEnv(
                backend="mujoco", scene_dir=tmp_scene, max_laps=1,
                radar_surface_mode=mode, canopy_safety_mode="slope_aware",
                include_radar_tension_obs=True, seed=42,
            )
            try:
                obs, info = env.reset(seed=42)
                shapes[mode] = (obs.shape, env.observation_space.shape, env.action_space.shape)
                exp_active = mode
                assert info["radar_surface_mode_active"] == exp_active, (mode, info["radar_surface_mode_active"])
                assert env._terrain_query.has_empirical_radar_surface
                for _ in range(5):
                    obs, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))
                    assert np.all(np.isfinite(obs))
                assert info["radar_surface_mode_active"] == exp_active
            finally:
                env.close()
        assert len(set(shapes.values())) == 1, shapes

    # spaces.py untouched byte-for-byte vs pre-upgrade backup (100% RL/WAM weight compatibility)
    assert (SIM_ROOT / "zhushan_env" / "spaces.py").read_bytes() == (BACKUP_DIR / "zhushan_env" / "spaces.py").read_bytes()
    print("[PASS] test_02_env_modes_obs_shape_and_space_compatibility")


def test_03_radar_surface_modes_and_cop30_dem30m_handoff() -> None:
    with tempfile.TemporaryDirectory() as td_s:
        # offset = 8.0 m constant, cop30 = z_grid - 5.0 m, weight = 0.42
        tmp_scene = _make_mock_mujoco_scene(Path(td_s), SCENES_20 / "A0009_S0026", offset_val=8.0, cop30_delta=-5.0)
        env = ZhushanSlingEnv(
            backend="mujoco", scene_dir=tmp_scene, max_laps=1, wind_ms=0.0,
            canopy_aware_clearance=True, include_radar_tension_obs=True,
            radar_surface_mode="empirical_3m", radar_mmwave_range_m=58.8, seed=42,
        )
        try:
            env.reset(seed=42)
            ux, uy = 80.0, 12.0
            zg = env._ground_z(ux, uy)
            assert abs(zg - env._terrain_query.get_elevation(ux, uy)) < 1e-9
            assert env._terrain_query.has_cop30_ground and env._terrain_query.has_empirical_radar_surface

            # 1) empirical_3m mmWave locked: surface = z_grid + 8.0; ignores legacy canopy_h_uav argument
            uz = (zg + 8.0) + 20.0  # uav_agl_radar_surface = 20.0 m, uav_agl_ground = 28.0 m
            env._update_radar_tension_sensors(np.array([ux, uy, uz]), 28.0, 25.0, is_init=True)
            assert env._last_radar_locked is True and env._last_radar_source_mode == "mmwave_f14_6"
            assert abs(env._last_radar_obs_m - 20.0) < 1e-9, env._last_radar_obs_m
            assert abs(env._last_uav_agl_radar_surface_m - 20.0) < 1e-9
            assert abs(env._last_radar_surface_weight - 0.42) < 1e-5
            # uav_agl_cop30 = uz - (zg - 5.0) = 28 + 8 + 5 = 33.0
            assert abs(env._last_uav_agl_cop30_m - 33.0) < 1e-6, env._last_uav_agl_cop30_m
            fields = env._radar_tension_info_fields()
            assert fields["radar_surface_mode_active"] == "empirical_3m"
            assert abs(fields["radar_surface_weight"] - 0.42) < 1e-5
            assert abs(fields["uav_agl_cop30_m"] - 33.0) < 1e-6
            assert abs(fields["uav_agl_radar_surface_m"] - 20.0) < 1e-9
            assert math.isfinite(fields["terrain_slope_deg"]) and fields["terrain_slope_deg"] >= 0.0
            # Frame/telemetry dict also carries the new fields
            fdict = env._build_frame_dict()
            for k in ("radar_surface_mode_active", "radar_surface_weight", "uav_agl_cop30_m", "uav_agl_radar_surface_m", "terrain_slope_deg"):
                assert k in fdict

            # Boundary at exact radar_mmwave_range_m (58.8 m) stays locked
            uz_edge = (zg + 8.0) + env.radar_mmwave_range_m
            env._update_radar_tension_sensors(np.array([ux, uy, uz_edge]), 66.8, 0.0, is_init=True)
            assert env._last_radar_locked is True and env._last_radar_source_mode == "mmwave_f14_6"
            assert abs(env._last_radar_obs_m - env.radar_mmwave_range_m) < 1e-9

            # Above range -> dem30m_f14_8 using Cop30 ground at deterministic 30m grid cell
            uz_high = (zg + 8.0) + (env.radar_mmwave_range_m + 10.0)
            env._update_radar_tension_sensors(np.array([ux, uy, uz_high]), uz_high - zg, 0.0, is_init=True)
            assert env._last_radar_locked is False and env._last_radar_source_mode == "dem30m_f14_8"
            gx30 = math.floor(ux / 30.0 + 0.5) * 30.0
            gy30 = math.floor(uy / 30.0 + 0.5) * 30.0
            exp_dem = float(np.clip(uz_high - env._ground_z_cop30(gx30, gy30), 0.0, 250.0))
            assert abs(env._last_radar_obs_m - exp_dem) < 1e-9, (env._last_radar_obs_m, exp_dem)

            # Prove dem30m uses Cop30 (which is -5m vs FABDEM) and non-banker half-up 30m rounding
            # ux = 15.0 -> Python round(15/30)*30 = 0 (banker's), while floor(15/30+0.5)*30 = 30
            ux2, uy2 = 15.0, 15.0
            assert math.floor(ux2 / 30.0 + 0.5) * 30.0 == 30.0 and round(ux2 / 30.0) * 30.0 == 0.0
            zg2 = env._ground_z(ux2, uy2)
            uz2 = (zg2 + 8.0) + 100.0  # well above lock range -> dem30m
            env._update_radar_tension_sensors(np.array([ux2, uy2, uz2]), uz2 - zg2, 0.0, is_init=True)
            exp_dem2 = uz2 - env._ground_z_cop30(30.0, 30.0)
            exp_fabdem_at_cop30cell = uz2 - env._ground_z(30.0, 30.0)
            assert abs(env._last_radar_obs_m - exp_dem2) < 1e-6, (env._last_radar_obs_m, exp_dem2)
            assert abs(env._last_radar_obs_m - exp_fabdem_at_cop30cell) > 2.0  # Cop30 differs by 5m from z_grid here
            # is_init=True has zero DEM noise; configurable noise param works when >0
            env.dem30m_radar_noise_std_m = 0.4
            env._update_radar_tension_sensors(np.array([ux2, uy2, uz2]), uz2 - zg2, 0.0, is_init=False)
            assert math.isfinite(env._last_radar_obs_m) and abs(env._last_radar_obs_m - exp_dem2) < 2.0
            env.dem30m_radar_noise_std_m = 0.0

            # cop30_bare mode: lock AGL = uav_z - cop30_ground
            env.radar_surface_mode = "cop30_bare"
            uz_cb = env._ground_z_cop30(ux, uy) + 30.0
            env._update_radar_tension_sensors(np.array([ux, uy, uz_cb]), 40.0, 9.0, is_init=True)
            assert abs(env._last_uav_agl_radar_surface_m - 30.0) < 1e-6
            assert abs(env._last_radar_obs_m - 30.0) < 1e-6 and env._last_radar_locked is True
            assert env._last_radar_surface_weight == 0.0

            # legacy_chm mode: keeps legacy uav_agl_ground - canopy_h formula
            env.radar_surface_mode = "legacy_chm"
            env._update_radar_tension_sensors(np.array([ux, uy, uz]), 28.0, 8.0, is_init=True)
            assert abs(env._last_uav_agl_radar_surface_m - 20.0) < 1e-9
            assert abs(env._last_radar_obs_m - 20.0) < 1e-9 and env._last_radar_locked is True
        finally:
            env.close()

    # Without cop30_z_grid, dem30m gracefully falls back to z_grid (case80505_v5)
    env_leg = ZhushanSlingEnv(backend="mujoco", scene_dir=CASE_V5_DIR, max_laps=1, radar_surface_mode="empirical_3m")
    try:
        env_leg.reset(seed=42)
        ux, uy = 30.0, 30.0
        uz = env_leg._ground_z(ux, uy) + 100.0
        env_leg._update_radar_tension_sensors(np.array([ux, uy, uz]), 100.0, 0.0, is_init=True)
        assert env_leg._last_radar_locked is False and env_leg._last_radar_source_mode == "dem30m_f14_8"
        exp_leg = uz - env_leg._ground_z(30.0, 30.0)
        assert abs(env_leg._last_radar_obs_m - exp_leg) < 1e-6
        assert env_leg._last_radar_surface_weight == 0.0
    finally:
        env_leg.close()
    print("[PASS] test_03_radar_surface_modes_and_cop30_dem30m_handoff")


class _CanopyRig:
    """Controlled ground/CHM/slope harness driving the real post-step canopy method on a live env."""

    def __init__(self, env: ZhushanSlingEnv) -> None:
        self.env = env
        self.ground_fn = lambda x, y: 0.0
        self.chm_fn = lambda x, y: 10.0
        self.slope_fn = lambda x, y: 10.0
        self._orig_ground = env._ground_z
        self._orig_chm = env._effective_canopy_h
        self._orig_slope = env._terrain_slope_deg_at
        env._ground_z = lambda x, y: self.ground_fn(x, y)
        env._effective_canopy_h = lambda x, y: self.chm_fn(x, y)
        env._terrain_slope_deg_at = lambda x, y: self.slope_fn(x, y)

    def close(self) -> None:
        self.env._ground_z = self._orig_ground
        self.env._effective_canopy_h = self._orig_chm
        self.env._terrain_slope_deg_at = self._orig_slope

    def run(self, uav_pos, hook_pos, bundle_pos, *, is_loaded: bool, phase: str, failure_reason: str = ""):
        env = self.env
        env._is_loaded = bool(is_loaded)
        env._phase = str(phase)
        env._failure_reason = failure_reason
        env._global_min_canopy_clr = float("inf")
        env._safety_passed = True
        old_b = env._data.xpos[env._bundle_body_id].copy()
        old_h = env._data.site_xpos[env._hook_tip_id].copy()
        try:
            env._data.xpos[env._bundle_body_id] = bundle_pos
            env._data.site_xpos[env._hook_tip_id] = hook_pos
            step_events: list = []
            reward, terminated = env._update_canopy_safety_post_step(
                np.asarray(uav_pos, dtype=np.float64), step_events, 0.0, False
            )
        finally:
            env._data.xpos[env._bundle_body_id] = old_b
            env._data.site_xpos[env._hook_tip_id] = old_h
        return step_events, reward, terminated


def test_04_bug1_bug2_canopy_fixes_and_slope_tolerance() -> None:
    assert slope_tol_m(10.0) == 0.0 and slope_tol_m(15.0) == 0.0
    assert abs(slope_tol_m(20.0) - 0.24) < 0.01
    assert abs(slope_tol_m(25.0) - 0.50) < 0.01
    assert abs(slope_tol_m(30.0) - 0.77) < 0.01
    assert abs(slope_tol_m(35.0) - 1.08) < 0.01
    assert slope_tol_m(85.0) == 4.0

    env = ZhushanSlingEnv(
        backend="mujoco", scene_dir=SCENES_20 / "A0009_S0026", max_laps=1,
        canopy_aware_clearance=True, strict_canopy_collision=True,
        terminate_on_canopy_collision=False, radar_surface_mode="legacy_chm", seed=42,
    )
    rig = _CanopyRig(env)
    try:
        env.reset(seed=42)

        # Bug 2: unloaded CRUISE_TO_B uses each point's own AGL minus its own CHM (not mixed XY)
        # ground at uav (100,0) = 50m, at hook (140,10) = 70m (20m ground step along slope)
        rig.ground_fn = lambda x, y: 0.5 * x
        rig.chm_fn = lambda x, y: 4.0 if abs(x - 100.0) < 1.0 else 15.0
        rig.slope_fn = lambda x, y: 10.0
        # uav z = 50 + 18 = 68 -> uav_agl = 18, uav_clr = 18 - 4 = 14
        # hook z = 70 + 40 = 110 -> hook_agl = 40, hook_clr = 40 - 15 = 25
        # Legacy buggy formula min(uav_agl, hook_agl) - chm(hook) = min(18,40) - 15 = 3 (wrong!)
        ev, _, _ = rig.run([100.0, 0.0, 68.0], [140.0, 10.0, 110.0], [105.0, 0.0, 60.0],
                           is_loaded=False, phase="CRUISE_TO_B")
        assert abs(env._last_canopy_clearance_m - 14.0) < 1e-9, env._last_canopy_clearance_m
        assert abs(env._last_canopy_h_m - 4.0) < 1e-9  # records corresponding reference point's CHM (uav)
        assert all(e["type"] != "CANOPY_COLLISION" for e in ev)

        # Reverse branch: hook has smaller same-point canopy clearance -> hook wins and hook CHM recorded
        rig.chm_fn = lambda x, y: 5.0 if abs(x - 100.0) < 1.0 else 20.0
        # uav z = 50 + 50 = 100 -> uav_clr = 50 - 5 = 45; hook z = 70 + 22 = 92 -> hook_agl = 22, hook_clr = 22 - 20 = 2
        ev, _, _ = rig.run([100.0, 0.0, 100.0], [140.0, 10.0, 92.0], [105.0, 0.0, 60.0],
                           is_loaded=False, phase="CRUISE_TO_B")
        assert abs(env._last_canopy_clearance_m - 2.0) < 1e-9, env._last_canopy_clearance_m
        assert abs(env._last_canopy_h_m - 20.0) < 1e-9
        assert any(e["type"] == "CANOPY_CLEARANCE_WARN" for e in ev)

        # Bug 1: canopy penetration records _failure_reason == "canopy_collision" (was dead `is None` branch)
        env.canopy_safety_mode = "legacy_strict"
        rig.chm_fn = lambda x, y: 20.0
        # hook z = 70 + 15 = 85 -> hook_agl = 15, hook_clr = 15 - 20 = -5.0
        ev, reward_pen, term = rig.run([100.0, 0.0, 100.0], [140.0, 10.0, 85.0], [105.0, 0.0, 60.0],
                                      is_loaded=False, phase="CRUISE_TO_B")
        assert env._last_canopy_clearance_m == -5.0  # raw value unbeautified
        assert any(e["type"] == "CANOPY_COLLISION" for e in ev)
        assert env._failure_reason == "canopy_collision", env._failure_reason
        assert env._safety_passed is False and reward_pen < 0.0 and term is False

        # Priority: pre-existing more severe terrain crash reasons are NOT overwritten
        for severe in ("bundle_terrain_collision", "uav_terrain_crash"):
            rig.run([100.0, 0.0, 100.0], [140.0, 10.0, 85.0], [105.0, 0.0, 60.0],
                    is_loaded=False, phase="CRUISE_TO_B", failure_reason=severe)
            assert env._failure_reason == severe, (severe, env._failure_reason)
        # And when a terrain crash happens AFTER canopy_collision in substep loop, substep code overwrites unconditionally
        # (verified directly at source level: terrain crash assignments are unconditional `self._failure_reason = ...`).
        src = (SIM_ROOT / "zhushan_env" / "env_gym.py").read_text(encoding="utf-8")
        assert 'self._failure_reason = "bundle_terrain_collision"' in src
        assert 'self._failure_reason = "uav_terrain_crash"' in src

        # Loaded branch uses bundle same-point AGL & CHM
        env.canopy_safety_mode = "legacy_strict"
        rig.chm_fn = lambda x, y: 14.0 if abs(x - 105.0) < 2.0 else 3.0
        rig.ground_fn = lambda x, y: 0.0
        # bundle at (105, 0, 12): bundle_agl=12, chm=14 -> clr = -2.0
        rig.run([100.0, 0.0, 50.0], [120.0, 5.0, 30.0], [105.0, 0.0, 12.0],
                is_loaded=True, phase="CLIMB_CRUISE_TO_A")
        assert abs(env._last_canopy_clearance_m - (-2.0)) < 1e-9
        assert abs(env._last_canopy_h_m - 14.0) < 1e-9
        assert env._failure_reason == "canopy_collision"

        # Other unloaded phase (not CRUISE_TO_B) uses UAV same-point AGL & CHM
        env.canopy_safety_mode = "legacy_strict"
        rig.chm_fn = lambda x, y: 6.0
        rig.ground_fn = lambda x, y: 0.0
        rig.run([100.0, 0.0, 30.0], [120.0, 5.0, 5.0], [105.0, 0.0, 10.0],
                is_loaded=False, phase="TAKEOFF_A")
        assert abs(env._last_canopy_clearance_m - 24.0) < 1e-9 and abs(env._last_canopy_h_m - 6.0) < 1e-9

        # Slope-aware tolerance: steep 30 deg slope -> tol ~0.7735m
        env.canopy_safety_mode = "slope_aware"
        rig.slope_fn = lambda x, y: 30.0
        rig.ground_fn = lambda x, y: 0.0
        rig.chm_fn = lambda x, y: 10.0
        tol30 = slope_tol_m(30.0)
        # Penetration -0.5m within tol -> NO collision, WARN emitted (0 <= -0.5 + 0.7735 < 3.0), raw -0.5 preserved
        # uav z = 9.5 with ground=0, chm=10 -> uav_clr = -0.5; hook z = 50 -> hook_clr = 40 (uav is min)
        ev, r_warn, term = rig.run([100.0, 0.0, 9.5], [120.0, 5.0, 50.0], [105.0, 0.0, 20.0],
                                   is_loaded=False, phase="CRUISE_TO_B")
        assert abs(env._last_canopy_clearance_m - (-0.5)) < 1e-9
        assert all(e["type"] != "CANOPY_COLLISION" for e in ev), ev
        assert any(e["type"] == "CANOPY_CLEARANCE_WARN" for e in ev)
        assert env._failure_reason == "" and env._safety_passed is True and r_warn == 0.0
        # Beyond tol (-1.5 < -0.7735) -> CANOPY_COLLISION
        ev, _, _ = rig.run([100.0, 0.0, 8.5], [120.0, 5.0, 50.0], [105.0, 0.0, 20.0],
                           is_loaded=False, phase="CRUISE_TO_B")
        assert any(e["type"] == "CANOPY_COLLISION" for e in ev) and env._failure_reason == "canopy_collision"
        # Same -0.5m penetration in legacy_strict mode -> CANOPY_COLLISION
        env.canopy_safety_mode = "legacy_strict"
        ev, _, _ = rig.run([100.0, 0.0, 9.5], [120.0, 5.0, 50.0], [105.0, 0.0, 20.0],
                           is_loaded=False, phase="CRUISE_TO_B")
        assert any(e["type"] == "CANOPY_COLLISION" for e in ev) and env._failure_reason == "canopy_collision"
        assert tol30 > 0.7
    finally:
        rig.close()
        env.close()
    print("[PASS] test_04_bug1_bug2_canopy_fixes_and_slope_tolerance")


def test_05_bug3_elev_base_m_alignment() -> None:
    sites = sorted(p for p in SCENES_20.iterdir() if (p / "scene_meta.json").exists())[:5] + [CASE_V5_DIR]
    for sdir in sites:
        meta = json.loads((sdir / "scene_meta.json").read_text(encoding="utf-8"))
        expected = float(meta["z_origin"]) + float(meta["pad_A"][2])
        e_no = ZhushanSlingEnv(backend="reduced", scene_dir=sdir)
        e_with = ZhushanSlingEnv(
            backend="reduced",
            site_spec={"scene_dir": str(sdir), "site_id": sdir.name},
        )
        try:
            assert e_no.elev_base_m == expected, (sdir.name, e_no.elev_base_m, expected)
            assert e_with.elev_base_m == expected
            assert e_no.elev_base_m == e_with.elev_base_m
        finally:
            e_no.close()
            e_with.close()
    # At least one real site has pad_B[2] < pad_A[2] so the old min(pad_a,pad_b) bug would differ measurably
    found_downhill_pad = False
    for sdir in SCENES_20.iterdir():
        mp = sdir / "scene_meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        if float(m["pad_B"][2]) < float(m["pad_A"][2]) - 1.0:
            found_downhill_pad = True
            env = ZhushanSlingEnv(backend="reduced", scene_dir=sdir)
            try:
                assert env.elev_base_m == float(m["z_origin"]) + float(m["pad_A"][2])
                assert env.elev_base_m != float(m["z_origin"]) + min(float(m["pad_A"][2]), float(m["pad_B"][2]))
            finally:
                env.close()
            break
    assert found_downhill_pad
    print("[PASS] test_05_bug3_elev_base_m_alignment")


def test_06_bug4_chm_y_orientation_verified() -> None:
    # 1) Direct asymmetric grid test: row 0 (= y_min) has CHM=20m, last row (= y_max) has CHM=2m
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        meta_p, _, _ = _make_synthetic_tq_dir(td, with_optional=False)
        chm = np.zeros((61, 81), dtype=np.float32)
        chm[0, :] = 20.0
        chm[-1, :] = 2.0
        chm[1:-1, :] = 11.0
        np.save(td / "chm_grid_1m.npy", chm)
        tq = TerrainQuery(meta_p)
        ftq = _FastTerrainQuery(tq)
        # TerrainQuery.get_canopy_height: row 0 is y_min
        assert abs(tq.get_canopy_height(10.0, tq.y_min) - 20.0) < 1e-6
        assert abs(tq.get_canopy_height(10.0, tq.y_max) - 2.0) < 1e-6
        assert abs(ftq.get_canopy_height(10.0, tq.y_min) - 20.0) < 1e-6
        assert abs(ftq.get_canopy_height(10.0, tq.y_max) - 2.0) < 1e-6

    # 2) Fixed scripts no longer flip Y, and _bilinear_sample_chm_northup now matches TerrainQuery
    for rel in ("zhushan_env/env_gym.py", "zhushan_env/world_model_renderer.py",
                "zhushan_env/fpv_game_server.py", "zhushan_env/openwam_build_sample.py"):
        txt = (SIM_ROOT / rel).read_text(encoding="utf-8")
        assert "chm_1m[ny1 - 1 - ri" not in txt, f"Y-flip still present in {rel}"
        assert "chm_1m[ny - 1 - iy" not in txt, f"Y-flip still present in {rel}"

    from zhushan_env.openwam_build_sample import _bilinear_sample_chm_northup
    scene_dir = SCENES_20 / "A0009_S0026"
    meta = json.loads((scene_dir / "scene_meta.json").read_text(encoding="utf-8"))
    chm_1m = np.load(scene_dir / "chm_grid_1m.npy")
    tq_real = TerrainQuery(scene_dir / "scene_meta.json")
    xs = np.linspace(meta["x_min"] + 5.0, meta["x_max"] - 5.0, 40)
    ys = np.linspace(meta["y_min"] + 5.0, meta["y_max"] - 5.0, 40)
    xx, yy = np.meshgrid(xs, ys)
    vals_fixed = _bilinear_sample_chm_northup(chm_1m, meta, xx, yy)
    vals_tq = tq_real.get_canopy_height(xx, yy)
    assert np.allclose(vals_fixed, vals_tq, atol=1e-5), float(np.max(np.abs(vals_fixed - vals_tq)))

    # 3) Empirical ground-truth cross-check vs terrain.xml generated crown positions
    import xml.etree.ElementTree as ET
    root = ET.parse(scene_dir / "terrain.xml").getroot()
    z_grid = tq_real.z_grid
    xs_c, ys_c, zc = [], [], []
    xmin, xmax, ymin, ymax = meta["x_min"], meta["x_max"], meta["y_min"], meta["y_max"]
    for g in root.iter("geom"):
        if g.get("name", "").startswith("chm_crown_"):
            x, y, z = [float(v) for v in g.get("pos").split()]
            xs_c.append(x); ys_c.append(y); zc.append(z - float(tq_real.get_elevation(x, y)))
    xs_c, ys_c, zc = np.array(xs_c), np.array(ys_c), np.array(zc)
    ny1, nx1 = chm_1m.shape
    ci = np.clip(np.round((xs_c - xmin) / (xmax - xmin) * (nx1 - 1)).astype(int), 0, nx1 - 1)
    ri = np.clip(np.round((ys_c - ymin) / (ymax - ymin) * (ny1 - 1)).astype(int), 0, ny1 - 1)
    r_direct = float(np.corrcoef(zc, chm_1m[ri, ci])[0, 1])
    r_flipped = float(np.corrcoef(zc, chm_1m[ny1 - 1 - ri, ci])[0, 1])
    assert r_direct > 0.9 and r_flipped < 0.3, (r_direct, r_flipped)
    print(f"[PASS] test_06_bug4_chm_y_orientation_verified (crown corr direct={r_direct:.4f}, flipped={r_flipped:.4f})")


def test_07_bug5_reduced_radar_lock_cap_consistency() -> None:
    env = ZhushanSlingEnv(
        backend="reduced", scene_dir=SCENES_20 / "A0009_S0026",
        include_radar_tension_obs=True, radar_mmwave_range_m=58.8, seed=42,
    )
    try:
        obs, info = env.reset(seed=42)
        # Normal locked range case: obs radar_obs_m matches info and <= RADAR_MMWAVE_MAX_RANGE_M
        assert env._last_radar_locked is True and obs.shape == (13,)
        assert env.observation_space.contains(obs)
        dec = ze.unpack_reduced_obs(obs, include_signal_obs=False, include_radar_tension_obs=True)
        assert abs(dec["radar_obs_m"] - info["radar_obs_m"]) < 1e-4
        assert dec["radar_locked"] == info["radar_locked"]

        # Force an artificial lock range larger than RADAR_MMWAVE_MAX_RANGE_M to stress lock cap:
        # est_valley_agl = h_in_active + 0.25*abs(dh_m) <= radar_mmwave_range_m but > RADAR_MMWAVE_MAX_RANGE_M
        env.radar_mmwave_range_m = 200.0
        env._h_in_active = 80.0
        env.dh_m = 20.0  # est_valley_agl = 80 + 5 = 85 m (> 59.3 m max range, but <= 200 m lock threshold)
        obs, r, term, trunc, info = env.step(np.array([0.85, 0.8, 0.6], dtype=np.float32))
        assert env._last_radar_locked is True
        assert env._last_radar_obs_m <= RADAR_MMWAVE_MAX_RANGE_M + 1e-9, (env._last_radar_obs_m, RADAR_MMWAVE_MAX_RANGE_M)
        assert abs(env._last_radar_obs_m - RADAR_MMWAVE_MAX_RANGE_M) < 1e-9
        assert info["radar_locked"] is True
        assert abs(info["radar_obs_m"] - env._last_radar_obs_m) < 1e-12
        dec2 = ze.unpack_reduced_obs(obs, include_signal_obs=False, include_radar_tension_obs=True)
        assert abs(dec2["radar_obs_m"] - info["radar_obs_m"]) < 1e-4

        # Unlocked branch still reports DEM value (not truncated to mmWave max)
        env._h_in_active = 220.0  # est_valley_agl = 225 > 200 -> unlocked
        obs, _, _, _, info = env.step(np.array([0.85, 0.8, 0.6], dtype=np.float32))
        assert info["radar_locked"] is False and info["radar_obs_m"] > RADAR_MMWAVE_MAX_RANGE_M
    finally:
        env.close()
    print("[PASS] test_07_bug5_reduced_radar_lock_cap_consistency")


def test_08_real_scenes20_empirical_and_rollout_smoke() -> None:
    # Detect scenes with real E1 rasters (without ever writing to scenes_20)
    ready_sids = sorted(
        p.name for p in SCENES_20.iterdir()
        if (p / "scene_meta.json").exists() and (p / "radar_offset_3m.npy").is_file() and (p / "cop30_z_grid.npy").is_file()
    )
    print(f"  [info] scenes_20 with E1 empirical+cop30 rasters: {len(ready_sids)} ({ready_sids[:5]}...)")
    assert len(ready_sids) >= 1, "Expected at least one E1-ready scene (or mock coverage already passed)"

    sid0 = ready_sids[0]
    sdir0 = SCENES_20 / sid0
    # TerrainQuery auto-detects real rasters and reports sane meta
    tq_real = TerrainQuery(sdir0 / "scene_meta.json")
    ftq_real = _FastTerrainQuery(tq_real)
    assert tq_real.has_cop30_ground and tq_real.has_empirical_radar_surface
    assert isinstance(tq_real.radar_surface_meta, dict) and tq_real.radar_surface_meta
    pad_a = tq_real.pad_A
    assert abs(ftq_real.get_radar_surface_offset(pad_a[0], pad_a[1]) - tq_real.get_radar_surface_offset(pad_a[0], pad_a[1])) < 1e-9

    # MuJoCo rollout smoke across modes on real E1 scene + A/B legacy comparison + timing
    results = {}
    for rmode, cmode in [("empirical_3m", "slope_aware"), ("legacy_chm", "legacy_strict"), ("cop30_bare", "slope_aware")]:
        env = ZhushanSlingEnv(
            backend="mujoco", scene_dir=sdir0, max_laps=1, wind_ms=3.0,
            canopy_aware_clearance=True, include_radar_tension_obs=True,
            radar_surface_mode=rmode, canopy_safety_mode=cmode, seed=42,
        )
        try:
            t0 = time.perf_counter()
            obs0, info0 = env.reset(seed=42)
            n_steps = 120
            step_wall = []
            for i in range(n_steps):
                ts = time.perf_counter()
                obs, reward, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
                step_wall.append(time.perf_counter() - ts)
                assert np.all(np.isfinite(obs)) and env.observation_space.contains(obs)
                _assert_no_nan_tree(info, where=f"info_{rmode}_{i}")
                if term or trunc:
                    break
            dt = time.perf_counter() - t0
            exp_active = "empirical_3m" if rmode == "empirical_3m" else rmode
            assert info["radar_surface_mode_active"] == exp_active
            mean_ms = 1000.0 * float(np.mean(step_wall))
            assert mean_ms < 200.0, f"step latency regression too large: {mean_ms:.2f} ms"
            results[rmode] = (dt, mean_ms, float(env._last_canopy_clearance_m), info["radar_source_mode"])
        finally:
            env.close()

    # Full 1-lap baseline policy rollout smoke on real scene (empirical_3m default vs legacy A/B)
    for rmode in ("empirical_3m", "legacy_chm"):
        env = ZhushanSlingEnv(
            backend="mujoco", scene_dir=sdir0, max_laps=1, wind_ms=3.0,
            canopy_aware_clearance=True, include_radar_tension_obs=True,
            radar_surface_mode=rmode,
            canopy_safety_mode="slope_aware" if rmode == "empirical_3m" else "legacy_strict",
            seed=42,
        )
        try:
            summ = env.run_episode(ze.V5BaselinePolicy(), seed=42, telemetry_hz=1.0)
            _assert_no_nan_tree(summ, where=f"summ_{rmode}")
            assert summ["n_laps_completed"] >= 0
            assert math.isfinite(summ["total_flight_s"]) and summ["total_flight_s"] > 10.0
            print(f"  [info] {sid0} mode={rmode}: laps={summ['n_laps_completed']} success={summ['success']} "
                  f"flight={summ['total_flight_s']:.1f}s failure={summ['failure_reason']!r} "
                  f"min_canopy_clr={summ.get('min_canopy_clearance_m', 0.0):.2f}m")
        finally:
            env.close()
    print(f"[PASS] test_08_real_scenes20_empirical_and_rollout_smoke (step ms={ {k: round(v[1], 2) for k, v in results.items()} })")


ALL_TESTS = [
    test_01_terrain_query_interfaces_and_fallback,
    test_02_env_modes_obs_shape_and_space_compatibility,
    test_03_radar_surface_modes_and_cop30_dem30m_handoff,
    test_04_bug1_bug2_canopy_fixes_and_slope_tolerance,
    test_05_bug3_elev_base_m_alignment,
    test_06_bug4_chm_y_orientation_verified,
    test_07_bug5_reduced_radar_lock_cap_consistency,
    test_08_real_scenes20_empirical_and_rollout_smoke,
]


if __name__ == "__main__":
    t_start = time.perf_counter()
    failed = []
    for fn in ALL_TESTS:
        ts = time.perf_counter()
        try:
            fn()
            print(f"  -> {fn.__name__} OK in {time.perf_counter() - ts:.1f}s", flush=True)
        except Exception as exc:
            import traceback
            failed.append((fn.__name__, repr(exc)))
            print(f"[FAIL] {fn.__name__}: {exc!r}", flush=True)
            traceback.print_exc()
    if failed:
        print(f"ELEV_V24_TESTS_FAILED ({len(failed)}/{len(ALL_TESTS)}): {failed}")
        sys.exit(1)
    print(f"ALL_ELEV_V24_TESTS_PASSED ({len(ALL_TESTS)}/{len(ALL_TESTS)}) in {time.perf_counter() - t_start:.1f}s")
