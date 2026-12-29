#!/usr/bin/env python3
"""
Zhushan Simulation Environment — First-Person View (FPV) & Belly-Hook Renderer (MuJoCo 500 Hz).

Provides:
  1. Gimbal-stabilized nose FPV camera (horizon-locked roll, smooth yaw tracking, -18 deg pitch)
  2. Downward belly-hook camera looking straight down at the swinging bamboo bundle & Meta 1m canopy
  3. Real-time DJI-style telemetry HUD + bare-earth & Meta 1m CHM corridor cross-section
  4. Side-by-side comparison video: Bare-Earth Unaware vs Meta-1m-CHM Canopy-Aware 500 Hz Flight
  5. Exports 30 fps 3D trajectory + bundle pose JSON for Blender photorealistic FPV rendering.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.policy_api import V5BaselinePolicy

OUT_DIR = SIM_ROOT / "zhushan_env/experiments/fpv_showcase_20261218"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    cands = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in cands:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


class FFmpegWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int = 30) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def write(self, rgb: np.ndarray) -> None:
        if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
            rgb = np.array(Image.fromarray(rgb).resize((self.width, self.height), Image.BILINEAR))
        assert self.proc.stdin is not None
        self.proc.stdin.write(rgb.tobytes())

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()


def render_gimbal_fpv(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    uav_pos: np.ndarray,
    yaw_deg: float,
    pitch_deg: float = -18.0,
) -> np.ndarray:
    """Horizon-locked 3-axis gimbal FPV camera mounted slightly ahead & below nose."""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    yaw_rad = math.radians(yaw_deg)
    pitch_rad = math.radians(pitch_deg)
    # Camera origin 0.8m forward, 0.35m below UAV center so rotors stay clear of frame
    fwd = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0])
    cam_pos = uav_pos + 0.85 * fwd + np.array([0.0, 0.0, -0.35])
    # Lookat point 25m ahead along gimbal pitch
    look_dist = 25.0
    look_dir = np.array([
        math.cos(pitch_rad) * math.cos(yaw_rad),
        math.cos(pitch_rad) * math.sin(yaw_rad),
        math.sin(pitch_rad),
    ])
    cam.lookat[:] = cam_pos + look_dist * look_dir
    cam.distance = look_dist
    cam.azimuth = (yaw_deg + 180.0) % 360.0
    cam.elevation = -pitch_deg  # MuJoCo free cam elevation looks down when negative; from cam_pos->lookat it's -pitch
    # Wait: in MuJoCo free cam, camera position = lookat + distance * [cos(el)*cos(az), cos(el)*sin(az), -sin(el)]
    # So to place camera AT cam_pos looking toward lookat (which is lower by pitch_deg < 0):
    # vector (cam_pos - lookat) has positive Z = -look_dist * sin(pitch_rad) > 0, so -sin(el) > 0 -> el = pitch_deg (<0)!
    cam.elevation = pitch_deg
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


def render_belly_hook(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    uav_pos: np.ndarray,
    load_pos: np.ndarray,
    yaw_deg: float,
) -> np.ndarray:
    """Downward belly-hook camera showing the swinging bamboo bundle and canopy below."""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    # Place camera just beneath UAV looking straight down at bundle & canopy
    look = 0.65 * load_pos + 0.35 * (uav_pos - np.array([0.0, 0.0, 12.0]))
    dist = max(9.5, float(uav_pos[2] - look[2]) - 0.6)
    cam.lookat[:] = look
    cam.distance = dist
    cam.azimuth = (yaw_deg + 180.0) % 360.0
    cam.elevation = -82.0
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


def draw_profile_inset(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    prof: Dict[str, np.ndarray],
    uav_x: float,
    uav_z: float,
    load_x: float,
    load_z: float,
    canopy_clr: float,
) -> None:
    """Draw real-time bare-earth + Meta 1m canopy cross-section with UAV & bundle markers."""
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(14, 21, 32), outline=(71, 85, 105), width=2)
    s = prof["s"]
    z_g = prof["z"]
    z_c = prof["z_canopy_top"]
    s_min, s_max = float(s[0]), float(s[-1])
    z_min = float(min(z_g.min(), load_z - 5.0)) - 4.0
    z_max = float(max(z_c.max(), uav_z + 10.0)) + 14.0
    pad_l, pad_r, pad_t, pad_b = 10, 10, 22, 10
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def to_px(sx, sz):
        px = x0 + pad_l + int(np.clip((sx - s_min) / max(s_max - s_min, 1.0), 0.0, 1.0) * pw)
        py = y0 + pad_t + int((1.0 - np.clip((sz - z_min) / max(z_max - z_min, 1.0), 0.0, 1.0)) * ph)
        return (px, py)

    # Fill bare earth (brown-slate)
    pts_g = [to_px(s[i], z_g[i]) for i in range(len(s))]
    poly_g = pts_g + [(x0 + pad_l + pw, y0 + pad_t + ph), (x0 + pad_l, y0 + pad_t + ph)]
    draw.polygon(poly_g, fill=(78, 66, 54))

    # Fill Meta 1m canopy layer (rich bamboo green)
    pts_c = [to_px(s[i], z_c[i]) for i in range(len(s))]
    poly_c = pts_c + pts_g[::-1]
    draw.polygon(poly_c, fill=(22, 130, 74))
    draw.line(pts_c, fill=(74, 222, 128), width=2)

    # UAV & suspended bundle
    pu = to_px(uav_x, uav_z)
    pl = to_px(load_x, load_z)
    draw.line([pu, pl], fill=(226, 232, 240), width=2)
    draw.ellipse([pu[0] - 4, pu[1] - 4, pu[0] + 4, pu[1] + 4], fill=(56, 189, 248), outline=(255, 255, 255))
    clr_col = (239, 68, 68) if canopy_clr < 1.0 else ((245, 158, 11) if canopy_clr < 4.0 else (34, 197, 94))
    draw.ellipse([pl[0] - 4, pl[1] - 4, pl[0] + 4, pl[1] + 4], fill=clr_col, outline=(255, 255, 255))

    f_sm = _font(12, bold=True)
    draw.text((x0 + 8, y0 + 4), "纵剖面: 裸地 + Meta 1m 树冠", fill=(203, 213, 225), font=f_sm)


def record_fpv_episode(
    site_id: str,
    canopy_aware: bool,
    max_laps: int = 1,
    speed_up: float = 2.0,
    fps: int = 30,
    main_wh: Tuple[int, int] = (800, 600),
    pip_wh: Tuple[int, int] = (240, 180),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run one 500 Hz MuJoCo episode and capture FPV + belly frames + 3D trajectory."""
    scene_dir = SIM_ROOT / "zhushan_env/scenes_20" / site_id
    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        scene_dir=scene_dir,
        scene_id=site_id,
        max_laps=max_laps,
        start_soc_pct=99.0,
        wind_ms=2.0,
        gust_amp_ms=0.6,
        anti_swing=True,
        canopy_aware_clearance=canopy_aware,
        seed=42,
    )
    pol = V5BaselinePolicy()
    # Set wider FPV FOV on default free camera via model.vis.global_.fovy
    env.reset(seed=42)
    m = env._model
    d = env._data
    tq = env._terrain_query._tq
    dist_ab = float(tq.pad_B[0])
    prof = tq.get_profile_along_line(0.0, 0.0, dist_ab, 0.0, step_m=2.0)

    r_main = mujoco.Renderer(m, height=main_wh[1], width=main_wh[0])
    r_pip = mujoco.Renderer(m, height=pip_wh[1], width=pip_wh[0])
    orig_fovy = float(m.vis.global_.fovy)
    m.vis.global_.fovy = 64.0

    state = {"smooth_yaw": 0.0}
    frames = []
    traj_3d = []

    def on_frame(fdict: Dict[str, Any]) -> None:
        t_s = float(env._t_s)
        uav_pos, uav_vel, uav_quat, _ = env._get_uav_state()
        bun_pos = env._data.xpos[env._bundle_body_id].copy()
        hook_pos = env._data.site_xpos[env._hook_tip_id].copy()
        is_loaded = bool(env._is_loaded)
        load_pos = bun_pos if is_loaded else hook_pos
        phase = str(env._phase)

        target_yaw = 0.0 if phase in ("TAKEOFF_A", "RECLIMB_A", "CRUISE_TO_B", "DESCEND_HOOK_B", "HOOK_DWELL_B") else 180.0
        diff = ((target_yaw - state["smooth_yaw"] + 180.0) % 360.0) - 180.0
        state["smooth_yaw"] = (state["smooth_yaw"] + 0.14 * diff) % 360.0
        syaw = state["smooth_yaw"]

        fpv_rgb = render_gimbal_fpv(r_main, m, env._data, uav_pos, syaw, pitch_deg=-19.0)
        pip_rgb = render_belly_hook(r_pip, m, env._data, uav_pos, load_pos, syaw)
        speed_xy = float(math.hypot(uav_vel[0], uav_vel[1]))
        g_z = float(tq.get_elevation(float(uav_pos[0]), float(uav_pos[1])))
        chm_uav = float(tq.get_canopy_height(float(uav_pos[0]), float(uav_pos[1])))
        rec = {
            "t_s": round(t_s, 3),
            "phase": phase,
            "is_loaded": is_loaded,
            "uav_pos": [round(float(v), 3) for v in uav_pos],
            "uav_quat_wxyz": [round(float(v), 5) for v in uav_quat],
            "hook_pos": [round(float(v), 3) for v in hook_pos],
            "bundle_pos": [round(float(v), 3) for v in bun_pos],
            "load_pos": [round(float(v), 3) for v in load_pos],
            "cam_yaw_deg": round(syaw, 2),
            "speed_xy_ms": round(speed_xy, 2),
            "uav_agl_m": round(float(uav_pos[2] - g_z), 2),
            "chm_under_uav_m": round(chm_uav, 2),
            "bare_clr_m": round(float(env._last_clearance_m), 2),
            "canopy_h_m": round(float(env._last_canopy_h_m), 2),
            "canopy_clr_m": round(float(env._last_canopy_clearance_m), 2),
            "swing_deg": round(float(env._last_swing_deg), 2),
            "soc_pct": round(float(env._soc_pct), 2),
            "payload_kg": round(float(env._payload_kg if is_loaded else 0.0), 1),
        }
        traj_3d.append(rec)
        frames.append({"fpv": fpv_rgb, "pip": pip_rgb, "rec": rec})

    env.run_episode(pol, frame_cb=on_frame, seed=42, telemetry_hz=2.0, frame_cb_hz=fps / speed_up)
    m.vis.global_.fovy = orig_fovy
    r_main.close()
    r_pip.close()
    env.close()

    meta_out = {
        "site_id": site_id,
        "canopy_aware": canopy_aware,
        "fps": fps,
        "speed_up": speed_up,
        "n_frames": len(frames),
        "prof": {k: v.tolist() if hasattr(v, "tolist") else v for k, v in prof.items()},
        "trajectory": traj_3d,
    }
    return frames, meta_out


def compose_panel(
    frame: Dict[str, Any],
    prof_np: Dict[str, np.ndarray],
    title: str,
    accent: Tuple[int, int, int],
) -> np.ndarray:
    img = Image.fromarray(frame["fpv"]).convert("RGB")
    w, h = img.size
    rec = frame["rec"]
    draw = ImageDraw.Draw(img, "RGBA")

    # Top HUD bar
    draw.rectangle([0, 0, w, 58], fill=(10, 17, 28, 205))
    draw.rectangle([0, 0, 6, 58], fill=accent + (255,))
    f_t = _font(17, bold=True)
    f_m = _font(14, bold=False)
    f_b = _font(15, bold=True)
    draw.text((16, 6), title, fill=(248, 250, 252), font=f_t)
    phase_cn = {
        "TAKEOFF_A": "起点起飞", "RECLIMB_A": "起点爬升", "CRUISE_TO_B": "空载飞往竹林B",
        "DESCEND_HOOK_B": "下降挂竹", "HOOK_DWELL_B": "地面挂钩", "LIFT_OFF_B": "满载离地",
        "CLIMB_CRUISE_TO_A": "满载返航A", "SETTLE_RELEASE_A": "降落脱钩",
    }.get(rec["phase"], rec["phase"])
    hud_line = (
        f"T={rec['t_s']:5.1f}s | {phase_cn} | 速 {rec['speed_xy_ms']:4.1f} m/s | "
        f"载 {rec['payload_kg']:4.0f} kg | 摆 {rec['swing_deg']:4.1f}° | 电 {rec['soc_pct']:4.1f}%"
    )
    draw.text((16, 32), hud_line, fill=(203, 213, 225), font=f_m)

    # Canopy clearance badge on top-right
    c_clr = rec["canopy_clr_m"]
    c_h = rec["canopy_h_m"]
    if c_clr < 0.0 and rec["phase"] in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
        bg = (185, 28, 28, 235)
        txt = f"冠层碰撞风险: {c_clr:+.1f}m (树高 {c_h:.0f}m)"
    elif c_clr < 3.0 and rec["phase"] in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
        bg = (180, 83, 9, 230)
        txt = f"贴梢告警: 距树顶 {c_clr:+.1f}m (树高 {c_h:.0f}m)"
    else:
        bg = (15, 118, 110, 225)
        txt = f"树顶净空安全: {c_clr:+.1f}m (树高 {c_h:.0f}m)"
    bw = 268
    draw.rectangle([w - bw - 10, 10, w - 10, 48], fill=bg, outline=(255, 255, 255, 140), width=1)
    draw.text((w - bw, 20), txt, fill=(255, 255, 255), font=f_b)

    # Subtle gimbal crosshair at center
    cx, cy = w // 2, h // 2
    draw.line([cx - 14, cy, cx - 5, cy], fill=(255, 255, 255, 130), width=1)
    draw.line([cx + 5, cy, cx + 14, cy], fill=(255, 255, 255, 130), width=1)
    draw.line([cx, cy - 10, cx, cy - 4], fill=(255, 255, 255, 130), width=1)
    draw.line([cx, cy + 4, cx, cy + 10], fill=(255, 255, 255, 130), width=1)

    # Paste downward belly-hook PiP at bottom-left
    pip = Image.fromarray(frame["pip"])
    pw, ph = pip.size
    px0, py0 = 12, h - ph - 12
    img.paste(pip, (px0, py0))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(148, 163, 184, 220), width=2)
    draw.rectangle([px0, py0, px0 + pw, py0 + 22], fill=(10, 17, 28, 195))
    draw.text((px0 + 6, py0 + 4), "机腹下视挂钩镜头 (吊绳+竹捆)", fill=(226, 232, 240), font=_font(12, bold=True))

    # Draw real-time bare-earth + Meta 1m canopy profile at bottom-right
    draw_profile_inset(
        draw, w - 280, h - 132, 268, 120, prof_np,
        rec["uav_pos"][0], rec["uav_pos"][2], rec["load_pos"][0], rec["load_pos"][2], c_clr
    )
    return np.array(img)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    site_id = sys.argv[1] if len(sys.argv) > 1 else "A0048_S0036"
    print(f"Recording Bare-Earth vs Meta-CHM Canopy-Aware 500 Hz FPV for {site_id}...", flush=True)

    frames_bare, meta_bare = record_fpv_episode(site_id, canopy_aware=False, max_laps=1, speed_up=4.0, fps=16, main_wh=(640, 420), pip_wh=(180, 125))
    frames_chm, meta_chm = record_fpv_episode(site_id, canopy_aware=True, max_laps=1, speed_up=4.0, fps=16, main_wh=(640, 420), pip_wh=(180, 125))

    # Export trajectories for Blender photorealistic rendering!
    (OUT_DIR / f"traj_{site_id}_bare.json").write_text(json.dumps(meta_bare))
    (OUT_DIR / f"traj_{site_id}_chm_aware.json").write_text(json.dumps(meta_chm))
    print(f"Saved trajectories: bare={len(frames_bare)} frames, chm_aware={len(frames_chm)} frames", flush=True)

    prof_np = {k: np.asarray(v) for k, v in meta_chm["prof"].items() if isinstance(v, list)}
    n_tot = max(len(frames_bare), len(frames_chm))

    # Side-by-side 1280x420 comparison MP4
    mp4_path = OUT_DIR / f"fpv_mujoco_compare_{site_id}.mp4"
    writer = FFmpegWriter(mp4_path, width=1280, height=420, fps=16)
    key_idxs = [int(n_tot * 0.22), int(n_tot * 0.65), int(n_tot * 0.78)]
    for i in range(n_tot):
        fb = frames_bare[min(i, len(frames_bare) - 1)]
        fc = frames_chm[min(i, len(frames_chm) - 1)]
        left = compose_panel(fb, prof_np, f"旧版裸地仿真 (忽略树高) · {site_id}", (239, 68, 68))
        right = compose_panel(fc, prof_np, f"新版 Meta 1m 真树高冠层感知 · {site_id}", (20, 184, 166))
        canvas = np.concatenate([left, right], axis=1)
        writer.write(canvas)
        if i in key_idxs:
            Image.fromarray(canvas).save(OUT_DIR / f"keyframe_mujoco_fpv_{site_id}_{i:04d}.png")
    writer.close()
    print(f"WROTE_MUJOCO_FPV_MP4: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
