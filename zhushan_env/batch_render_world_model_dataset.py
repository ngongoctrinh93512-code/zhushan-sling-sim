#!/usr/bin/env python3
"""
Parallel Multi-Process UAV World Model Dataset Generator (zhushan_env v2.3).

Orchestrates:
  1. Closed-loop 500 Hz MuJoCo v2.2 rollout driven by AeroLift_v2.2_Final (saves full trajectory JSON).
  2. Parallel Blender 4.2/4.3 CPU Cycles rendering across frame shards (4 workers x 24 threads = 96 cores,
     zero GPU touch, nice -n 10) producing CLEAN, HUD-free dual-camera RGB streams (forward_fpv + nadir_belly).
  3. Frame-synced UAV World Model package:
       - forward_clean.mp4 / nadir_clean.mp4 (H.264 CRF 18, zero HUD)
       - episode_world_model.npz (exact 6-DoF camera extrinsics, intrinsics, UAV/payload pos/vel/quat,
         swing_deg, action, canopy_h_m, canopy_clr_m, soc_pct, phase_id)
       - metadata.json
  4. Optional pixel-accurate DJI RC Plus Twin showcase MP4 via compose_dji_rc_hud.py (never touches clean streams!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path("/data/bamboo_mujoco_sim")
ZH_ENV = REPO_ROOT / "zhushan_env"
BLENDER = Path("/data/tools/blender/blender")
WM_RENDERER = ZH_ENV / "world_model_renderer.py"
HUD_COMPOSITOR = ZH_ENV / "compose_dji_rc_hud.py"
SCENES_ROOT = ZH_ENV / "scenes_20"

PHASE_IDS = {
    "TAKEOFF_A": 0,
    "CRUISE_TO_B": 1,
    "DESCEND_HOOK_B": 2,
    "LIFT_OFF_B": 3,
    "CLIMB_CRUISE_TO_A": 4,
    "SETTLE_RELEASE_A": 5,
    "RECLIMB_A": 6,
    "LAND_A": 7,
}


def rollout_mujoco_trajectory(site_id: str, airframe: str, wind_ms: float, max_laps: int, out_json: Path,
                              record_hz: float = 10.0) -> Path:
    """Run closed-loop 500 Hz MuJoCo v2.2 rollout using AeroLift_v2.2_Final & record full state stream."""
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(ZH_ENV / "deploy_real_flight"))
    from zhushan_env import ZhushanSlingEnv
    from aerolift_v22_policy import AeroLiftV22Policy

    env = ZhushanSlingEnv(
        backend="mujoco",
        scene_id=site_id,
        airframe=airframe,
        wind_ms=wind_ms,
        gust_amp_ms=0.25 * wind_ms,
        max_laps=max_laps,
        canopy_aware_clearance=True,
        strict_canopy_collision=True,
        dwell_calibration="empirical_f10_7",
    )
    ens_path = ZH_ENV / "deploy_real_flight" / "aerolift_v22_final_ensemble.npz"
    policy = AeroLiftV22Policy(weights_path=ens_path, soc_rth_floor_pct=15.0, enable_shield=True)

    meta = json.loads((SCENES_ROOT / site_id / "scene_meta.json").read_text())
    tq = env._terrain_query
    pa = np.asarray(meta["pad_A"], dtype=np.float64)
    pb = np.asarray(meta["pad_B"], dtype=np.float64)
    ab_vec = pb[:2] - pa[:2]
    ab_yaw = math.degrees(math.atan2(ab_vec[1], ab_vec[0]))
    ba_yaw = math.degrees(math.atan2(-ab_vec[1], -ab_vec[0]))

    records = []
    dt_rec = 1.0 / record_hz
    next_t = 0.0
    prev_pos = None
    prev_t = None

    def cb(frame):
        nonlocal next_t, prev_pos, prev_t
        t_s = float(frame["t_s"])
        if t_s + 1e-6 < next_t:
            return
        uav_pos = [round(float(x), 4) for x in env._data.xpos[env._uav_body_id]]
        bun_pos = [round(float(x), 4) for x in env._data.xpos[env._bundle_body_id]]
        load_pos = [round(float(x), 4) for x in (env._data.xpos[env._bundle_body_id] if env._is_loaded else env._data.site_xpos[env._hook_tip_id])]
        # Estimate velocity cleanly from state
        uav_vel = [float(x) for x in env._data.cvel[env._uav_body_id][3:6]]
        vxy = float(math.hypot(uav_vel[0], uav_vel[1]))
        vz = float(uav_vel[2])
        if prev_pos is not None and (t_s - prev_t) > 1e-3:
            dv = (np.asarray(uav_pos) - np.asarray(prev_pos)) / (t_s - prev_t)
            vxy = float(math.hypot(dv[0], dv[1]))
            vz = float(dv[2])
        prev_pos = uav_pos
        prev_t = t_s

        phase = str(frame.get("phase", env._phase))
        yaw_deg = ab_yaw if phase in ("TAKEOFF_A", "CRUISE_TO_B", "DESCEND_HOOK_B", "RECLIMB_A") else ba_yaw
        quat = [round(float(x), 5) for x in env._data.xquat[env._uav_body_id]]
        ctrl = getattr(env, "_last_ctrl_override", None)
        records.append({
            "t_s": round(t_s, 3),
            "phase": phase,
            "phase_id": int(PHASE_IDS.get(phase, -1)),
            "is_loaded": bool(env._is_loaded),
            "load_kg": round(float(env._m_payload_kg if env._is_loaded else 0.0), 2),
            "uav_pos": uav_pos,
            "uav_quat_wxyz": quat,
            "bundle_pos": bun_pos,
            "load_pos": load_pos,
            "yaw_deg": round(yaw_deg, 2),
            "vxy_ms": round(vxy, 2),
            "vz_ms": round(vz, 2),
            "speed_ms": round(math.hypot(vxy, vz), 2),
            "swing_deg": round(float(frame.get("swing_deg", env._last_swing_deg)), 2),
            "tension_N": round(float(frame.get("cable_tension_N", env._last_tension_N)), 1),
            "soc_pct": round(float(frame.get("soc_pct", env._soc_pct)), 2),
            "canopy_h_m": round(float(frame.get("canopy_height_m", env._last_canopy_h_m)), 2),
            "canopy_clr_m": round(float(frame.get("canopy_clearance_m", env._last_canopy_clearance_m)), 2),
            "power_kw": round(float(frame.get("power_kw", 0.0)), 2),
        })
        while next_t <= t_s + 1e-6:
            next_t += dt_rec

    try:
        summary = env.run_episode(policy, frame_cb=cb, seed=42, frame_cb_hz=record_hz)
    finally:
        env.close()

    # Smooth yaw transitions across phase switches (visual comfort!)
    yaws = np.unwrap(np.radians([r["yaw_deg"] for r in records]))
    for i in range(1, len(yaws)):
        yaws[i] = 0.85 * yaws[i - 1] + 0.15 * yaws[i]
    for i, r in enumerate(records):
        r["yaw_deg"] = round(float(math.degrees(yaws[i])), 2)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "site_id": site_id,
        "airframe": airframe,
        "wind_ms": wind_ms,
        "max_laps": max_laps,
        "record_hz": record_hz,
        "n_frames": len(records),
        "safety_passed": bool(summary.get("safety_passed", False)),
        "min_canopy_clearance_m": float(summary.get("min_canopy_clearance_m", 0.0)),
        "loaded_max_swing_deg": float(summary.get("loaded_max_swing_deg", 0.0)),
        "trajectory": records,
    }))
    print(f"ROLLOUT_OK: {site_id} n_frames={len(records)} safe={summary.get('safety_passed')} clr={summary.get('min_canopy_clearance_m'):.2f}m swg={summary.get('loaded_max_swing_deg'):.2f}deg", flush=True)
    return out_json


def encode_clean_mp4(frame_paths: List[str], out_mp4: Path, fps: int):
    import imageio.v2 as iio
    from PIL import Image
    first = Image.open(frame_paths[0]).convert("RGB")
    w, h = first.size
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fp in frame_paths:
        arr = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    assert rc == 0, f"ffmpeg failed for {out_mp4}"


def run_parallel_blender_episode(
    site_id: str, traj_json: Path, out_dir: Path,
    width: int, height: int, samples: int, fps: int,
    weather: str, bundle_style: str, n_workers: int, threads_per_worker: int,
    frame_stride: int = 1, build_rc_hud: bool = False, keep_pngs: bool = False,
):
    t0 = time.perf_counter()
    traj_doc = json.loads(traj_json.read_text())
    n_total = len(range(0, len(traj_doc["trajectory"]), max(1, frame_stride)))
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "_raw_frames"
    shards_dir.mkdir(exist_ok=True)

    # Split frame indices evenly across parallel Blender workers
    procs = []
    chunk = math.ceil(n_total / max(1, n_workers))
    for wi in range(n_workers):
        s0 = wi * chunk
        s1 = min(n_total, (wi + 1) * chunk)
        if s0 >= s1:
            break
        log_p = out_dir / f"blender_w{wi}.log"
        cmd = [
            "nice", "-n", "10", str(BLENDER), "-b", "--python", str(WM_RENDERER), "--",
            "--site", site_id,
            "--traj", str(traj_json),
            "--out-dir", str(shards_dir),
            "--width", str(width),
            "--height", str(height),
            "--samples", str(samples),
            "--threads", str(threads_per_worker),
            "--frame-stride", str(frame_stride),
            "--frame-start", str(s0),
            "--frame-end", str(s1),
            "--cameras", "both",
            "--weather", weather,
            "--bundle-style", bundle_style,
        ]
        lf = open(log_p, "w")
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((wi, p, lf, s0, s1))

    for wi, p, lf, s0, s1 in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            raise RuntimeError(f"Blender worker {wi} ({s0}:{s1}) failed rc={rc}; see {out_dir / f'blender_w{wi}.log'}")

    # Merge shard manifests
    records = []
    for sp in sorted(shards_dir.glob("manifest_shard_*.json")):
        records.extend(json.loads(sp.read_text())["records"])
    if not records and (shards_dir / "render_manifest.json").exists():
        records = json.loads((shards_dir / "render_manifest.json").read_text())["records"]
    records.sort(key=lambda r: int(r["frame_idx"]))
    assert len(records) == n_total, f"Expected {n_total} frames, got {len(records)}"
    (shards_dir / "render_manifest.json").write_text(json.dumps({
        "site_id": site_id, "weather": weather, "bundle_style": bundle_style,
        "width": width, "height": height, "samples": samples, "records": records,
    }))

    # Encode clean HUD-free MP4 streams (World Model ready!)
    fwd_mp4 = out_dir / f"{site_id}_world_model_forward_clean.mp4"
    nad_mp4 = out_dir / f"{site_id}_world_model_nadir_clean.mp4"
    encode_clean_mp4([r["file_forward"] for r in records], fwd_mp4, fps=fps)
    encode_clean_mp4([r["file_nadir"] for r in records], nad_mp4, fps=fps)

    # Save frame-synced World Model .npz tensors (supports BOTH real 10Hz human pilot & RL simulated rollouts!)
    npz_path = out_dir / f"{site_id}_episode_world_model.npz"
    first_rec = records[0]["rec"]
    is_real = first_rec.get("source") == "real_10hz_pilot" or traj_doc.get("source") == "real_10hz_pilot"
    npz_kwargs = dict(
        t_s=np.array([r["rec"]["t_s"] for r in records], dtype=np.float32),
        phase_id=np.array([r["rec"]["phase_id"] for r in records], dtype=np.int32),
        is_loaded=np.array([r["rec"]["is_loaded"] for r in records], dtype=bool),
        load_kg=np.array([r["rec"]["load_kg"] for r in records], dtype=np.float32),
        uav_pos=np.array([r["rec"]["uav_pos"] for r in records], dtype=np.float32),
        uav_quat_wxyz=np.array([r["rec"]["uav_quat_wxyz"] for r in records], dtype=np.float32),
        bundle_pos=np.array([r["rec"]["bundle_pos"] for r in records], dtype=np.float32),
        load_pos=np.array([r["rec"]["load_pos"] for r in records], dtype=np.float32),
        yaw_deg=np.array([r["rec"]["yaw_deg"] for r in records], dtype=np.float32),
        vxy_ms=np.array([r["rec"]["vxy_ms"] for r in records], dtype=np.float32),
        vz_ms=np.array([r["rec"]["vz_ms"] for r in records], dtype=np.float32),
        swing_deg=np.array([r["rec"]["swing_deg"] for r in records], dtype=np.float32),
        tension_N=np.array([r["rec"]["tension_N"] for r in records], dtype=np.float32),
        soc_pct=np.array([r["rec"]["soc_pct"] for r in records], dtype=np.float32),
        canopy_h_m=np.array([r["rec"]["canopy_h_m"] for r in records], dtype=np.float32),
        canopy_clr_m=np.array([r["rec"]["canopy_clr_m"] for r in records], dtype=np.float32),
        power_kw=np.array([r["rec"]["power_kw"] for r in records], dtype=np.float32),
        extrinsic_forward_c2w=np.array([r["extrinsic_forward_c2w"] for r in records], dtype=np.float32),
        extrinsic_nadir_c2w=np.array([r["extrinsic_nadir_c2w"] for r in records], dtype=np.float32),
        intrinsic_forward=np.array([
            records[0]["intrinsic_forward"]["fx"], records[0]["intrinsic_forward"]["fy"],
            records[0]["intrinsic_forward"]["cx"], records[0]["intrinsic_forward"]["cy"],
        ], dtype=np.float32),
        intrinsic_nadir=np.array([
            records[0]["intrinsic_nadir"]["fx"], records[0]["intrinsic_nadir"]["fy"],
            records[0]["intrinsic_nadir"]["cx"], records[0]["intrinsic_nadir"]["cy"],
        ], dtype=np.float32),
    )
    if is_real:
        for k, dt_np in [
            ("vx_local", np.float32), ("vy_local", np.float32), ("vz_local", np.float32),
            ("ax_local", np.float32), ("ay_local", np.float32), ("az_local", np.float32),
            ("yaw_rate_deg_s", np.float32), ("radar_alt_m", np.float32),
            ("real_lat", np.float64), ("real_lon", np.float64), ("real_rel_h_m", np.float32),
            ("f10_event", np.float32),
        ]:
            if k in first_rec:
                npz_kwargs[k] = np.array([r["rec"][k] for r in records], dtype=dt_np)
        if "mode" in first_rec:
            npz_kwargs["real_mode"] = np.array([r["rec"]["mode"] for r in records], dtype=np.int16)
        if "rtk_code" in first_rec:
            npz_kwargs["real_rtk_code"] = np.array([r["rec"]["rtk_code"] for r in records], dtype=np.int8)
        if "sat_cnt" in first_rec:
            npz_kwargs["real_sat_cnt"] = np.array([r["rec"]["sat_cnt"] for r in records], dtype=np.int16)
    np.savez_compressed(npz_path, **npz_kwargs)

    rc_mp4 = None
    if build_rc_hud:
        rc_mp4 = out_dir / f"{site_id}_dji_rc_twin_autoswitch.mp4"
        subprocess.run([
            sys.executable, str(HUD_COMPOSITOR),
            "--render-dir", str(shards_dir),
            "--site", site_id,
            "--traj-json", str(traj_json),
            "--out-mp4", str(rc_mp4),
            "--fps", str(fps),
            "--view-mode", "autoswitch",
            "--save-keyframes",
        ], check=True)
        for kf in shards_dir.glob("rc_twin_keyframe_*.png"):
            shutil.copy2(kf, out_dir / kf.name)

    if not keep_pngs:
        shutil.rmtree(shards_dir, ignore_errors=True)

    wall_s = time.perf_counter() - t0
    meta_out = {
        "site_id": site_id,
        "source_type": "real_10hz_pilot" if is_real else "rl_aerolift_v22",
        "rid": str(traj_doc.get("rid", "")),
        "airframe": traj_doc.get("airframe", traj_doc.get("drone_type", "T100S")),
        "weather": weather,
        "bundle_style": bundle_style,
        "width": width,
        "height": height,
        "fps": fps,
        "samples": samples,
        "n_frames": len(records),
        "wall_s": round(wall_s, 1),
        "sec_per_dual_frame": round(wall_s / max(len(records), 1), 3),
        "forward_clean_mp4": str(fwd_mp4),
        "nadir_clean_mp4": str(nad_mp4),
        "rc_twin_mp4": str(rc_mp4) if rc_mp4 else None,
        "world_model_npz": str(npz_path),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta_out, indent=2))
    print(f"EPISODE_DONE: {site_id} ({weather}) {len(records)} dual-frames in {wall_s:.1f}s ({wall_s/len(records):.2f}s/dual-frame)", flush=True)
    return meta_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["showcase", "starter_dataset", "single"], default="single")
    ap.add_argument("--site", default="A0009_S0026")
    ap.add_argument("--weather", default="sichuan_clear")
    ap.add_argument("--bundle-style", default="horizontal_poles")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--record-hz", type=float, default=10.0)
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--build-rc-hud", action="store_true")
    ap.add_argument("--keep-pngs", action="store_true")
    ap.add_argument("--traj-json", default="")
    ap.add_argument("--real-rid", default="", help="Optional real 10Hz flight rid to align & render")
    ap.add_argument("--real-shard", default="", help="Parquet shard under /data/dji_agras_db_20261219/tables/")
    ap.add_argument("--real-lap", type=int, default=1)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "single":
        if args.traj_json:
            tj = Path(args.traj_json)
        elif args.real_rid:
            sys.path.insert(0, str(REPO_ROOT))
            from zhushan_env.real_10hz_to_world_model import convert_real_10hz_flight_to_traj
            tj = out_root / f"traj_real_{args.site}_{args.real_rid}.json"
            convert_real_10hz_flight_to_traj(
                site_id=args.site, rid=args.real_rid, shard=args.real_shard, out_json=tj, lap_index=args.real_lap,
            )
        else:
            tj = rollout_mujoco_trajectory(
                args.site, "T100S", 3.0, 1, out_root / f"traj_{args.site}.json", record_hz=args.record_hz
            )
        run_parallel_blender_episode(
            args.site, tj, out_root, args.width, args.height, args.samples, args.fps,
            args.weather, args.bundle_style, args.n_workers, args.threads,
            frame_stride=args.frame_stride, build_rc_hud=args.build_rc_hud, keep_pngs=args.keep_pngs,
        )
    elif args.mode == "starter_dataset":
        sys.path.insert(0, str(REPO_ROOT))
        from zhushan_env.real_10hz_to_world_model import convert_real_10hz_flight_to_traj
        plan = [
            {"site": "A0061_S0057", "weather": "sichuan_clear", "bundle": "horizontal_poles",
             "source": "real", "rid": "R0728813041", "shard": "trajectories_lift/part_00055.parquet", "lap": 1},
            {"site": "A0048_S0035", "weather": "sichuan_mist", "bundle": "horizontal_poles",
             "source": "real", "rid": "R3230753090", "shard": "trajectories_lift/part_00046.parquet", "lap": 1},
            {"site": "A0060_S0030", "weather": "morning_sun", "bundle": "vertical_culms",
             "source": "rl", "wind_ms": 3.0},
            {"site": "A0009_S0026", "weather": "overcast_diffuse", "bundle": "horizontal_poles",
             "source": "rl", "wind_ms": 2.0},
        ]
        entries = []
        for item in plan:
            sid, wx, bs = item["site"], item["weather"], item["bundle"]
            if item["source"] == "real":
                ep_dir = out_root / f"{sid}_real_{item['rid']}_{wx}_{bs}"
                tj = ep_dir / f"traj_real_{sid}_{item['rid']}.json"
                convert_real_10hz_flight_to_traj(
                    site_id=sid, rid=item["rid"], shard=item["shard"], out_json=tj, lap_index=item["lap"],
                )
            else:
                ep_dir = out_root / f"{sid}_rl_{wx}_{bs}"
                tj = rollout_mujoco_trajectory(sid, "T100S", item["wind_ms"], 1, ep_dir / f"traj_{sid}.json", record_hz=args.record_hz)
            m = run_parallel_blender_episode(
                sid, tj, ep_dir, args.width, args.height, args.samples, args.fps,
                wx, bs, args.n_workers, args.threads,
                frame_stride=args.frame_stride, build_rc_hud=False, keep_pngs=False,
            )
            entries.append(m)
        (out_root / "dataset_index.json").write_text(json.dumps({
            "dataset_name": "Zhushan_UAV_WorldModel_v23_Starter",
            "total_episodes": len(entries),
            "n_real_pilot_episodes": sum(1 for e in entries if e["source_type"] == "real_10hz_pilot"),
            "n_rl_episodes": sum(1 for e in entries if e["source_type"] != "real_10hz_pilot"),
            "total_dual_frames": sum(e["n_frames"] for e in entries),
            "total_images": 2 * sum(e["n_frames"] for e in entries),
            "cameras": ["forward_fpv_clean", "nadir_belly_clean"],
            "scale_up_hint": "Iterate over datasets/real_10hz_scenes20_index.parquet (2,124 real 10Hz flights across 10 scenes) or scenes_20/manifest_20sites.json x WEATHER_PRESETS.",
            "episodes": entries,
        }, indent=2))
        print(f"STARTER_DATASET_DONE: {len(entries)} eps, {sum(e['n_frames'] for e in entries)} dual frames", flush=True)


if __name__ == "__main__":
    main()
