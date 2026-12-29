#!/usr/bin/env python3
"""
Fast 16-core parallel MuJoCo 500 Hz Dual-Screen FPV Comparison Renderer:
  1. Runs Bare-Earth vs Meta-1m-CHM Canopy-Aware 500 Hz physics episodes first (~15s total),
     capturing qpos + telemetry snapshots at 3.5 Hz.
  2. Fans out OSMesa FPV + Downward Belly-Hook PiP rendering across 16 CPU workers (~30s total!).
  3. Encodes crisp 1280x420 H.264 MP4 + saves clean keyframe for Slide 33 of the 50-page deck.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco
import numpy as np
from PIL import Image

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
sys.path.insert(0, str(SIM_ROOT))
sys.path.insert(0, str(SIM_ROOT / "zhushan_env"))

import fpv_renderer as fr
from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.policy_api import V5BaselinePolicy

OUT_DIR = SIM_ROOT / "zhushan_env/experiments/fpv_showcase_20261218"
FIG50 = SIM_ROOT / "zhushan_env/experiments/beamer_50p_sim_data_20261218/figures"

_WORKER_CTX: Dict[str, Any] = {}


def _init_worker(site_id: str, main_wh: Tuple[int, int], pip_wh: Tuple[int, int]):
    scene_dir = SIM_ROOT / "zhushan_env/scenes_20" / site_id
    env = ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=scene_dir, scene_id=site_id,
        max_laps=1, start_soc_pct=99.0, wind_ms=2.0, anti_swing=True, seed=42,
    )
    env.reset(seed=42)
    m = env._model
    m.vis.global_.fovy = 64.0
    _WORKER_CTX["env"] = env
    _WORKER_CTX["m"] = m
    _WORKER_CTX["d"] = env._data
    _WORKER_CTX["r_main"] = mujoco.Renderer(m, height=main_wh[1], width=main_wh[0])
    _WORKER_CTX["r_pip"] = mujoco.Renderer(m, height=pip_wh[1], width=pip_wh[0])


def _render_one_snapshot(item):
    idx, qpos, rec = item
    m = _WORKER_CTX["m"]
    d = _WORKER_CTX["d"]
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    uav_pos = np.asarray(rec["uav_pos"], dtype=np.float64)
    load_pos = np.asarray(rec["load_pos"], dtype=np.float64)
    yaw = float(rec["cam_yaw_deg"])
    fpv = fr.render_gimbal_fpv(_WORKER_CTX["r_main"], m, d, uav_pos, yaw, pitch_deg=-19.0)
    pip = fr.render_belly_hook(_WORKER_CTX["r_pip"], m, d, uav_pos, load_pos, yaw)
    return idx, fpv, pip


def collect_physics(site_id: str, canopy_aware: bool, cap_hz: float = 3.0):
    scene_dir = SIM_ROOT / "zhushan_env/scenes_20" / site_id
    env = ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=scene_dir, scene_id=site_id,
        max_laps=1, start_soc_pct=99.0, wind_ms=2.0, gust_amp_ms=0.6,
        anti_swing=True, canopy_aware_clearance=canopy_aware, seed=42,
    )
    pol = V5BaselinePolicy()
    env.reset(seed=42)
    tq = env._terrain_query._tq
    dist_ab = float(tq.pad_B[0])
    prof = tq.get_profile_along_line(0.0, 0.0, dist_ab, 0.0, step_m=2.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = {"smooth_yaw": 0.0}
    snaps = []

    def on_frame(_fd):
        uav_pos, uav_vel, _, _ = env._get_uav_state()
        bun_pos = env._data.xpos[env._bundle_body_id].copy()
        hook_pos = env._data.site_xpos[env._hook_tip_id].copy()
        is_loaded = bool(env._is_loaded)
        load_pos = bun_pos if is_loaded else hook_pos
        phase = str(env._phase)
        target_yaw = 0.0 if phase in ("TAKEOFF_A", "RECLIMB_A", "CRUISE_TO_B", "DESCEND_HOOK_B", "HOOK_DWELL_B") else 180.0
        diff = ((target_yaw - state["smooth_yaw"] + 180.0) % 360.0) - 180.0
        state["smooth_yaw"] = (state["smooth_yaw"] + 0.22 * diff) % 360.0
        g_z = float(tq.get_elevation(float(uav_pos[0]), float(uav_pos[1])))
        rec = {
            "t_s": round(float(env._t_s), 2),
            "phase": phase,
            "is_loaded": is_loaded,
            "uav_pos": [round(float(v), 3) for v in uav_pos],
            "load_pos": [round(float(v), 3) for v in load_pos],
            "cam_yaw_deg": round(state["smooth_yaw"], 2),
            "speed_xy_ms": round(float(math.hypot(uav_vel[0], uav_vel[1])), 2),
            "uav_agl_m": round(float(uav_pos[2] - g_z), 2),
            "bare_clr_m": round(float(env._last_clearance_m), 2),
            "canopy_h_m": round(float(env._last_canopy_h_m), 2),
            "canopy_clr_m": round(float(env._last_canopy_clearance_m), 2),
            "swing_deg": round(float(env._last_swing_deg), 2),
            "soc_pct": round(float(env._soc_pct), 2),
            "payload_kg": round(float(env._payload_kg if is_loaded else 0.0), 1),
        }
        snaps.append((len(snaps), env._data.qpos.copy(), rec))

    env.run_episode(pol, frame_cb=on_frame, seed=42, telemetry_hz=2.0, frame_cb_hz=cap_hz)
    env.close()
    print(f"Physics collected ({'CHM' if canopy_aware else 'BARE'}): {len(snaps)} snaps", flush=True)
    return snaps, prof


def render_parallel(snaps, site_id: str, main_wh=(640, 420), pip_wh=(180, 125), workers=16):
    frames = [None] * len(snaps)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(site_id, main_wh, pip_wh)
    ) as ex:
        for idx, fpv, pip in ex.map(_render_one_snapshot, snaps, chunksize=4):
            frames[idx] = {"fpv": fpv, "pip": pip, "rec": snaps[idx][2]}
    return frames


def main():
    site_id = sys.argv[1] if len(sys.argv) > 1 else "A0009_S0026"
    snaps_b, prof = collect_physics(site_id, False, cap_hz=3.0)
    snaps_c, _ = collect_physics(site_id, True, cap_hz=3.0)

    print("Rendering Bare-Earth FPV across 16 CPU cores...", flush=True)
    frames_b = render_parallel(snaps_b, site_id, workers=16)
    print("Rendering Meta-CHM Canopy-Aware FPV across 16 CPU cores...", flush=True)
    frames_c = render_parallel(snaps_c, site_id, workers=16)

    # Pick the exact frame where Bare-Earth clips into bamboo canopy (most dramatic comparison keyframe!)
    clip_idx = int(len(frames_b) * 0.68)
    best_clr = 999.0
    for i, fb in enumerate(frames_b):
        r = fb["rec"]
        if r["phase"] in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A") and r["canopy_clr_m"] < best_clr:
            best_clr = r["canopy_clr_m"]
            clip_idx = i

    n_tot = max(len(frames_b), len(frames_c))
    mp4_path = OUT_DIR / f"fpv_mujoco_compare_{site_id}.mp4"
    writer = fr.FFmpegWriter(mp4_path, width=1280, height=420, fps=15)
    for i in range(n_tot):
        fb = frames_b[min(i, len(frames_b) - 1)]
        fc = frames_c[min(i, len(frames_c) - 1)]
        left = fr.compose_panel(fb, prof, f"旧版裸地仿真 (忽略树高) · {site_id}", (239, 68, 68))
        right = fr.compose_panel(fc, prof, f"新版 Meta 1m 真树高冠层感知 · {site_id}", (20, 184, 166))
        canvas = np.concatenate([left, right], axis=1)
        writer.write(canvas)
        if i == clip_idx:
            kf = OUT_DIR / f"keyframe_mujoco_fpv_{site_id}.png"
            Image.fromarray(canvas).save(kf)
            FIG50.mkdir(parents=True, exist_ok=True)
            Image.fromarray(canvas).save(FIG50 / "fpv_mujoco_keyframe.png")
            print(f"SAVED_KEYFRAME: {kf} (idx={clip_idx}, bare_canopy_clr={best_clr:.1f}m)", flush=True)
    writer.close()
    print(f"FAST_MUJOCO_FPV_DONE: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB, {n_tot} frames)", flush=True)


if __name__ == "__main__":
    main()
