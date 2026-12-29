#!/usr/bin/env python3
"""
Composite photorealistic Blender 4.2 Cycles FPV frames with a clean, unobtrusive DJI-style
cockpit HUD + real Meta 1m canopy clearance indicator + bare-earth/canopy mini cross-section,
and encode to crisp 1280x720 H.264 MP4 (with +faststart for instant Mac/QuickTime playback).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


def draw_hud(img: Image.Image, rec: dict, site_id: str, prof: dict) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img, "RGBA")

    # Sleek translucent top telemetry strip (minimal, keeps 90%+ frame open for scenic bamboo valley)
    draw.rectangle([0, 0, w, 52], fill=(8, 15, 26, 175))
    draw.rectangle([0, 0, 5, 52], fill=(20, 184, 166, 255))
    f_t = _font(18, bold=True)
    f_m = _font(14, bold=False)
    f_b = _font(15, bold=True)

    phase_cn = {
        "TAKEOFF_A": "起点起飞越冠", "RECLIMB_A": "起点爬升", "CRUISE_TO_B": "空载飞往山里竹林 B",
        "DESCEND_HOOK_B": "下降进入竹林挂钩", "HOOK_DWELL_B": "地面挂竹捆", "LIFT_OFF_B": "满载垂直离地越冠",
        "CLIMB_CRUISE_TO_A": "满载吊运返航起点 A", "SETTLE_RELEASE_A": "降落脱钩交付",
    }.get(rec["phase"], rec["phase"])

    draw.text((16, 6), f"第一人称写实视角 (FPV) · 四川屏山竹山 {site_id} · FABDEM + Meta 1m 真实树高", fill=(248, 250, 252), font=f_t)
    draw.text(
        (16, 29),
        f"T={rec['t_s']:5.1f}s | {phase_cn} | 地速 {rec['speed_xy_ms']:4.1f} m/s | 距地 {rec['uav_agl_m']:4.1f} m | 载重 {rec['payload_kg']:4.0f} kg | 摆角 {rec['swing_deg']:4.1f}° | 余电 {rec['soc_pct']:4.1f}%",
        fill=(203, 213, 225),
        font=f_m,
    )

    # Top-right canopy clearance pill
    c_clr = float(rec["canopy_clr_m"])
    c_h = float(rec["canopy_h_m"])
    if c_clr < 0.0 and rec["phase"] in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
        bg = (185, 28, 28, 225)
        lbl = f"树顶净空 {c_clr:+.1f} m (树高 {c_h:.0f}m)"
    elif c_clr < 3.5 and rec["phase"] in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
        bg = (180, 83, 9, 215)
        lbl = f"贴梢警戒 {c_clr:+.1f} m (树高 {c_h:.0f}m)"
    else:
        bg = (15, 118, 110, 215)
        lbl = f"树顶安全净空 {c_clr:+.1f} m (树高 {c_h:.0f}m)"
    bw = 265
    draw.rectangle([w - bw - 14, 9, w - 14, 43], fill=bg, outline=(255, 255, 255, 130), width=1)
    draw.text((w - bw - 4, 17), lbl, fill=(255, 255, 255), font=f_b)

    # Subtle DJI gimbal reticle at screen center
    cx, cy = w // 2, h // 2
    draw.line([cx - 18, cy, cx - 6, cy], fill=(255, 255, 255, 140), width=2)
    draw.line([cx + 6, cy, cx + 18, cy], fill=(255, 255, 255, 140), width=2)
    draw.line([cx, cy - 12, cx, cy - 4], fill=(255, 255, 255, 140), width=2)
    draw.line([cx, cy + 4, cx, cy + 12], fill=(255, 255, 255, 140), width=2)

    # Bottom-right translucent elevation + Meta 1m canopy cross-section card
    pw, ph = 310, 125
    x0, y0 = w - pw - 14, h - ph - 14
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(10, 17, 28, 180), outline=(100, 116, 139, 180), width=1)
    s = np.asarray(prof["s"])
    z_g = np.asarray(prof["z"])
    z_c = np.asarray(prof["z_canopy_top"])
    uav_x, uav_z = rec["uav_pos"][0], rec["uav_pos"][2]
    load_x, load_z = rec["load_pos"][0], rec["load_pos"][2]
    s_min, s_max = float(s[0]), float(s[-1])
    z_min = float(min(z_g.min(), load_z - 5.0)) - 4.0
    z_max = float(max(z_c.max(), uav_z + 10.0)) + 16.0
    pad_l, pad_r, pad_t, pad_b = 10, 10, 22, 10
    iw, ih = pw - pad_l - pad_r, ph - pad_t - pad_b

    def to_px(sx, sz):
        px = x0 + pad_l + int(np.clip((sx - s_min) / max(s_max - s_min, 1.0), 0.0, 1.0) * iw)
        py = y0 + pad_t + int((1.0 - np.clip((sz - z_min) / max(z_max - z_min, 1.0), 0.0, 1.0)) * ih)
        return (px, py)

    pts_g = [to_px(s[i], z_g[i]) for i in range(len(s))]
    draw.polygon(pts_g + [(x0 + pad_l + iw, y0 + pad_t + ih), (x0 + pad_l, y0 + pad_t + ih)], fill=(86, 72, 58, 220))
    pts_c = [to_px(s[i], z_c[i]) for i in range(len(s))]
    draw.polygon(pts_c + pts_g[::-1], fill=(22, 140, 78, 225))
    draw.line(pts_c, fill=(110, 231, 183, 255), width=2)
    pu = to_px(uav_x, uav_z)
    pl = to_px(load_x, load_z)
    draw.line([pu, pl], fill=(241, 245, 249, 240), width=2)
    draw.ellipse([pu[0] - 4, pu[1] - 4, pu[0] + 4, pu[1] + 4], fill=(56, 189, 248, 255), outline=(255, 255, 255, 255))
    draw.ellipse([pl[0] - 4, pl[1] - 4, pl[0] + 4, pl[1] + 4], fill=(249, 115, 22, 255), outline=(255, 255, 255, 255))
    draw.text((x0 + 8, y0 + 4), "实时航线剖面 (裸地 + Meta 1m 树冠)", fill=(226, 232, 240), font=_font(12, bold=True))

    # Bottom-left caption badge
    draw.rectangle([14, h - 42, 355, h - 14], fill=(10, 17, 28, 165))
    draw.text((22, h - 36), "500 Hz MuJoCo 动力学驱动 · Blender Cycles 写实渲染", fill=(203, 213, 225), font=_font(13, bold=False))
    return img


def main():
    render_dir = Path(sys.argv[1])
    traj_json = Path(sys.argv[2])
    out_mp4 = Path(sys.argv[3])
    fps = int(sys.argv[4]) if len(sys.argv) > 4 else 16

    traj_doc = json.loads(traj_json.read_text())
    manifest = json.loads((render_dir / "render_manifest.json").read_text())
    site_id = traj_doc["site_id"]
    prof = traj_doc["prof"]

    first = Image.open(manifest[0]["file"])
    w, h = first.size
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    key_save = {int(len(manifest) * 0.18), int(len(manifest) * 0.68), int(len(manifest) * 0.80)}
    for i, item in enumerate(manifest):
        im = Image.open(item["file"])
        im_hud = draw_hud(im, item["rec"], site_id, prof)
        if i in key_save:
            im_hud.save(render_dir / f"hud_keyframe_{i:04d}.png")
        assert proc.stdin is not None
        proc.stdin.write(np.array(im_hud).tobytes())
    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    print(f"BLENDER_HUD_MP4_DONE: {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB, {len(manifest)} frames @ {fps}fps)")


if __name__ == "__main__":
    main()
