#!/usr/bin/env python3
"""
Pixel-Accurate 1:1 DJI Agras/T100S RC Plus Twin HUD Compositor (zhushan_env v2.3).

Verified against real field DJI RC Plus recordings (31fcc134, 52a1081b, e1adf644, 896c87cc):
  - Top status bar: `<` back arrow, green flight banner (手动控制 / 自动航线), amber warning badge,
    live GNSS sat count, RTK FIX/FLOAT/SINGLE, 4-bar green RC + 4G, green battery %, payload kg,
    4-dot / gear icons, red REC mm:ss timer.
  - Top-right dark card: `货物距离` (m) & `摆动角度` (°) + `树顶净空 (冠高)` sub-pill.
  - Middle-right 3 white action pills: `弃绳` (red hook icon), `消摆` (->|<-), `添加` (pin-arrow).
  - Bottom-right 3 white DJI Agras waypoint jump cards: `装货点 A` (blue pin), `吊点 B` (orange 1),
    `起飞点 H` (purple 2), each showing live horizontal distance & height delta + `▶`.
  - Bottom-left stacked widget: Secondary camera PiP (`下视吊钩` / `前视FPV`) seamlessly above
    Esri z17 Satellite Mini-Map with accumulating purple flown trajectory polyline, blue/orange pins,
    and rotated red drone heading triangle.
  - Bottom-center 360° obstacle radar ring with directional canopy-proximity arc + numeric distance label
    and crisp 2x3 telemetry strip (`水平速度`, `垂直速度`, `水平距离`, `对地高`, `对起飞点高`, `海拔高`).
  - Center concentric white AR swing/drop reticle in Nadir mode with live swinging cargo dot.
  - Subtle bottom-right source watermark (`REAL 10Hz PILOT · <rid>` or `AeroLift v2.2 RL`).

Reads CLEAN dual-camera rendered frames WITHOUT EVER modifying clean World Model training images.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PHASE_ZH = {
    "TAKEOFF_A": "垂直起飞离坪",
    "CRUISE_TO_B": "空载飞往吊点B",
    "DESCEND_HOOK_B": "下降对准挂钩",
    "LIFT_OFF_B": "垂直起吊脱冠",
    "CLIMB_CRUISE_TO_A": "满载返航装卸A",
    "SETTLE_RELEASE_A": "稳摆下降脱钩",
    "RECLIMB_A": "空载复飞",
    "LAND_A": "返坪降落",
}

NADIR_PRIMARY_PHASES = {"TAKEOFF_A", "DESCEND_HOOK_B", "LIFT_OFF_B", "SETTLE_RELEASE_A", "LAND_A"}


def _find_zh_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    try:
        out = subprocess.check_output(["fc-list", ":lang=zh", "file"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            p = line.strip().split(":")[0]
            if p and Path(p).exists():
                return ImageFont.truetype(p, size)
    except Exception:
        pass
    return ImageFont.load_default()


def _make_minimap_base(scene_dir: Path, mw: int, mh: int) -> Image.Image:
    tex_p = scene_dir / "texture_esri_z17.png"
    if not tex_p.exists():
        tex_p = scene_dir / "texture.png"
    if tex_p.exists():
        return Image.open(tex_p).convert("RGB").resize((mw, mh), Image.BILINEAR)
    return Image.new("RGB", (mw, mh), (38, 62, 42))


def _world_to_minimap(x: float, y: float, meta: dict, mw: int, mh: int) -> Tuple[int, int]:
    x0, x1 = float(meta["x_min"]), float(meta["x_max"])
    y0, y1 = float(meta["y_min"]), float(meta["y_max"])
    px = int(np.clip((x - x0) / max(x1 - x0, 1.0), 0.0, 1.0) * mw)
    py = int(np.clip(1.0 - (y - y0) / max(y1 - y0, 1.0), 0.0, 1.0) * mh)
    return px, py


def _rtk_label_and_color(rtk_code: int) -> Tuple[str, Tuple[int, int, int, int]]:
    if rtk_code == 2:
        return "RTK FIX", (74, 222, 128, 255)
    if rtk_code == 1:
        return "RTK FLOAT", (250, 204, 21, 255)
    return "GNSS SGL", (248, 113, 113, 255)


def draw_dji_rc_hud(
    primary_rgb: Image.Image,
    pip_rgb: Optional[Image.Image],
    rec: dict,
    flown_xy: Sequence[Tuple[float, float]],
    meta: dict,
    minimap_base: Image.Image,
    active_cam: str,
    source_meta: dict,
    home_xyz: Tuple[float, float, float],
    f_xs, f_sm, f_md, f_bd, f_lg,
) -> Image.Image:
    w, h = primary_rgb.size
    sc = min(w / 1280.0, h / 720.0)
    img = primary_rgb.convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    phase = str(rec.get("phase", ""))
    phase_zh = PHASE_ZH.get(phase, phase)
    is_loaded = bool(rec.get("is_loaded", False))
    swing_deg = float(rec.get("swing_deg", 0.0))
    load_kg = float(rec.get("load_kg", 72.0 if is_loaded else 0.0))
    soc_pct = float(rec.get("soc_pct", 90.0))
    c_clr = float(rec.get("canopy_clr_m", 10.0))
    c_h = float(rec.get("canopy_h_m", 0.0))
    t_s = max(0.0, float(rec.get("t_s", 0.0)))
    sat_cnt = int(round(float(rec.get("sat_cnt", 21))))
    rtk_code = int(round(float(rec.get("rtk_code", 2))))
    rtk_lbl, rtk_col = _rtk_label_and_color(rtk_code)

    source_type = str(source_meta.get("source", "rl_sim"))
    is_real_pilot = source_type == "real_10hz_pilot"
    mode_raw = int(rec.get("mode", 0))
    if is_real_pilot:
        # DJI manual mode vs auto/trajectory replay heuristic
        ctrl_text = f"作业中，手动控制" if mode_raw in (0, 6, 17, 18) else f"作业中，自动航线"
    else:
        ctrl_text = f"作业中，自动航线 · {phase_zh}"

    uav = rec["uav_pos"]
    pad_a = meta["pad_A"]
    pad_b = meta["pad_B"]
    z_origin = float(meta.get("z_origin", 750.0))
    h_dist_home = math.hypot(uav[0] - home_xyz[0], uav[1] - home_xyz[1])
    rel_h_home = float(uav[2] - home_xyz[2])
    asl_m = z_origin + float(uav[2])
    vxy = float(rec.get("vxy_ms", rec.get("speed_ms", 0.0)))
    vz = float(rec.get("vz_ms", 0.0))
    uav_load_vec = np.asarray(rec["load_pos"], dtype=np.float64) - np.asarray(uav, dtype=np.float64)
    cable_dist = float(np.linalg.norm(uav_load_vec))

    # ==================================================================
    # 1. Top DJI Agras RC Plus Status Bar (exact layout from 31fcc134)
    # ==================================================================
    bar_h = int(40 * sc)
    d.rectangle([0, 0, w, bar_h], fill=(20, 26, 28, 208))

    # Back arrow `<`
    ax = int(14 * sc)
    ay = bar_h // 2
    d.line([(ax + int(7 * sc), ay - int(6 * sc)), (ax, ay), (ax + int(7 * sc), ay + int(6 * sc))],
           fill=(226, 232, 240, 245), width=max(2, int(2.0 * sc)))

    # Bright green active flight pill
    pill_x0 = int(30 * sc)
    pill_w = int(268 * sc) if is_real_pilot else int(300 * sc)
    d.rounded_rectangle([pill_x0, int(5 * sc), pill_x0 + pill_w, bar_h - int(5 * sc)],
                        radius=int(3 * sc), fill=(34, 165, 92, 242))
    d.text((pill_x0 + int(10 * sc), int(8 * sc)), ctrl_text, fill=(255, 255, 255, 255), font=f_md)

    # Amber warning triangle icon next to banner when swing high or canopy tight
    wx0 = pill_x0 + pill_w + int(8 * sc)
    warn_on = (swing_deg > 16.0) or (c_clr < 4.5 and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A")) or (rtk_code < 2)
    if warn_on:
        d.rounded_rectangle([wx0, int(5 * sc), wx0 + int(28 * sc), bar_h - int(5 * sc)],
                            radius=int(3 * sc), fill=(234, 128, 22, 245))
        d.text((wx0 + int(10 * sc), int(8 * sc)), "!", fill=(255, 255, 255, 255), font=f_bd)

    # Center-right telemetry icons: GNSS sat, RTK, 4-bar RC, 4G, Battery %, Load kg
    sx = int(w * 0.36)
    d.text((sx, int(10 * sc)), f"GNSS {sat_cnt:2d}", fill=(226, 232, 240, 255), font=f_sm)
    d.text((sx + int(76 * sc), int(10 * sc)), rtk_lbl, fill=rtk_col, font=f_sm)

    # 4-bar RC signal bars
    rcx = sx + int(164 * sc)
    n_bars = 4 if rtk_code == 2 else (3 if rtk_code == 1 else 2)
    for bi in range(4):
        bh = int((6 + bi * 3.8) * sc)
        bcol = (74, 222, 128, 255) if bi < n_bars else (100, 116, 139, 170)
        d.rectangle([rcx + bi * int(6 * sc), bar_h - int(11 * sc) - bh,
                     rcx + bi * int(6 * sc) + int(4 * sc), bar_h - int(11 * sc)], fill=bcol)
    d.text((rcx + int(28 * sc), int(10 * sc)), "RC", fill=(203, 213, 225, 255), font=f_xs)
    d.text((rcx + int(52 * sc), int(10 * sc)), "4G", fill=(74, 222, 128, 255), font=f_xs)

    # Green battery capsule + %
    bat_x = rcx + int(84 * sc)
    bat_col = (74, 222, 128, 255) if soc_pct > 30 else ((250, 204, 21, 255) if soc_pct > 18 else (248, 113, 113, 255))
    d.rounded_rectangle([bat_x, int(12 * sc), bat_x + int(26 * sc), int(27 * sc)], radius=2, outline=bat_col, width=1)
    fill_w = int(max(2, (22 * np.clip(soc_pct, 0.0, 100.0) / 100.0)) * sc)
    d.rectangle([bat_x + int(2 * sc), int(14 * sc), bat_x + int(2 * sc) + fill_w, int(25 * sc)], fill=bat_col)
    d.rectangle([bat_x + int(26 * sc), int(16 * sc), bat_x + int(29 * sc), int(23 * sc)], fill=bat_col)
    d.text((bat_x + int(34 * sc), int(10 * sc)), f"{soc_pct:4.0f}%", fill=bat_col, font=f_sm)

    # Load kg
    d.text((bat_x + int(82 * sc), int(10 * sc)), f"{load_kg:4.1f}kg", fill=(241, 245, 249, 255), font=f_sm)

    # Far-right 4-dot grid icon + red REC mm:ss timer
    gx = w - int(164 * sc)
    for dr in range(2):
        for dc in range(2):
            d.rectangle([gx + dc * int(8 * sc), int(12 * sc) + dr * int(8 * sc),
                         gx + dc * int(8 * sc) + int(5 * sc), int(17 * sc) + dr * int(8 * sc)],
                        fill=(226, 232, 240, 225))
    rec_x = w - int(116 * sc)
    mm = int(t_s // 60)
    ss = int(t_s % 60)
    d.ellipse([rec_x, int(14 * sc), rec_x + int(10 * sc), int(24 * sc)], fill=(239, 68, 68, 255))
    d.text((rec_x + int(15 * sc), int(10 * sc)), f"REC {mm:02d}:{ss:02d}", fill=(248, 250, 252, 255), font=f_sm)

    # ==================================================================
    # 2. Top-Right Cargo Distance & Swing Angle Card (matches 31fcc134)
    # ==================================================================
    cw, ch = int(218 * sc), int(62 * sc)
    cx0, cy0 = w - cw - int(14 * sc), bar_h + int(10 * sc)
    bad_cable = (cable_dist > 12.5) or (cable_dist < 1.0)
    bad_swing = swing_deg > 24.0
    warn_col = (185, 28, 28, 225) if (bad_swing or (c_clr < 0.0 and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"))) else (18, 24, 32, 200)
    d.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=int(6 * sc),
                        fill=warn_col, outline=(255, 255, 255, 115), width=1)
    d.text((cx0 + int(12 * sc), cy0 + int(7 * sc)), f"{cable_dist:4.1f}m",
           fill=(252, 165, 165, 255) if bad_cable else (255, 255, 255, 255), font=f_lg)
    d.text((cx0 + int(12 * sc), cy0 + int(37 * sc)), "货物距离", fill=(203, 213, 225, 255), font=f_xs)
    d.text((cx0 + int(116 * sc), cy0 + int(7 * sc)), f"{swing_deg:4.1f}度",
           fill=(253, 224, 71, 255) if swing_deg > 16.0 else (255, 255, 255, 255), font=f_lg)
    d.text((cx0 + int(116 * sc), cy0 + int(37 * sc)), "摆动角度", fill=(203, 213, 225, 255), font=f_xs)

    # Canopy clearance sub-pill
    clr_bg = (185, 28, 28, 228) if (c_clr < 0.0 and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A")) else (
        (180, 83, 9, 218) if (c_clr < 3.5 and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A")) else (15, 118, 110, 215)
    )
    d.rounded_rectangle([cx0, cy0 + ch + int(6 * sc), cx0 + cw, cy0 + ch + int(33 * sc)], radius=int(5 * sc), fill=clr_bg)
    d.text((cx0 + int(12 * sc), cy0 + ch + int(10 * sc)), f"树顶净空 {c_clr:+.1f}m  (冠高 {c_h:.0f}m)", fill=(255, 255, 255, 255), font=f_xs)

    # ==================================================================
    # 3. Center Concentric White AR Drop Reticle (Nadir mode)
    # ==================================================================
    mx, my = w // 2, h // 2
    if active_cam == "nadir":
        for rad_px, alpha in [(int(134 * sc), 155), (int(82 * sc), 192), (int(36 * sc), 225)]:
            d.ellipse([mx - rad_px, my - rad_px, mx + rad_px, my + rad_px],
                      outline=(255, 255, 255, alpha), width=max(1, int(1.6 * sc)))
        d.line([mx - int(158 * sc), my, mx + int(158 * sc), my], fill=(255, 255, 255, 115), width=1)
        d.line([mx, my - int(158 * sc), mx, my + int(158 * sc)], fill=(255, 255, 255, 115), width=1)
        dx_m, dy_m = float(uav_load_vec[0]), float(uav_load_vec[1])
        yaw_r = math.radians(float(rec.get("yaw_deg", 0.0)))
        fwd_off = dx_m * math.cos(yaw_r) + dy_m * math.sin(yaw_r)
        right_off = dx_m * math.sin(yaw_r) - dy_m * math.cos(yaw_r)
        px_off = int(np.clip(right_off * 24.0 * sc, -124 * sc, 124 * sc))
        py_off = int(np.clip(-fwd_off * 24.0 * sc, -124 * sc, 124 * sc))
        d.ellipse([mx + px_off - int(8 * sc), my + py_off - int(8 * sc),
                   mx + px_off + int(8 * sc), my + py_off + int(8 * sc)],
                  fill=(56, 189, 248, 220), outline=(255, 255, 255, 255), width=2)
    else:
        d.line([mx - int(18 * sc), my, mx - int(6 * sc), my], fill=(255, 255, 255, 175), width=2)
        d.line([mx + int(6 * sc), my, mx + int(18 * sc), my], fill=(255, 255, 255, 175), width=2)
        d.line([mx, my - int(12 * sc), mx, my - int(4 * sc)], fill=(255, 255, 255, 175), width=2)
        d.line([mx, my + int(4 * sc), mx, my + int(12 * sc)], fill=(255, 255, 255, 175), width=2)

    # ==================================================================
    # 4. Middle-Right 3 White Action Pills (`弃绳`, `消摆`, `添加`)
    # ==================================================================
    bw, bh = int(116 * sc), int(34 * sc)
    bx = w - bw - int(14 * sc)
    by_start = int(h * 0.36)
    actions = [
        ("弃绳", (220, 38, 38, 245), "hook"),
        ("消摆", (51, 65, 85, 235), "damp"),
        ("添加", (30, 41, 59, 235), "pin"),
    ]
    for bi, (label, icol, ikind) in enumerate(actions):
        by = by_start + bi * (bh + int(7 * sc))
        d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=int(5 * sc),
                            fill=(246, 248, 251, 228), outline=(255, 255, 255, 195), width=1)
        ix, iy = bx + int(20 * sc), by + bh // 2
        if ikind == "hook":
            d.line([(ix, iy - int(8 * sc)), (ix, iy + int(2 * sc))], fill=icol, width=2)
            d.arc([ix - int(5 * sc), iy - int(1 * sc), ix + int(5 * sc), iy + int(9 * sc)], start=0, end=210, fill=icol, width=2)
        elif ikind == "damp":
            d.line([(ix - int(8 * sc), iy), (ix - int(2 * sc), iy)], fill=icol, width=2)
            d.line([(ix + int(2 * sc), iy), (ix + int(8 * sc), iy)], fill=icol, width=2)
            d.line([(ix, iy - int(7 * sc)), (ix, iy + int(7 * sc))], fill=icol, width=2)
        else:
            d.polygon([(ix - int(6 * sc), iy + int(6 * sc)), (ix + int(6 * sc), iy - int(6 * sc)), (ix + int(1 * sc), iy + int(6 * sc))], fill=icol)
        d.text((bx + int(44 * sc), by + int(8 * sc)), label, fill=(24, 30, 38, 255), font=f_sm)

    # ==================================================================
    # 5. Bottom-Right 3 White Waypoint Jump Cards (exact 31fcc134 feature!)
    # ==================================================================
    wp_cards = [
        ("A", "装货点", pad_a, (14, 165, 233, 255)),
        ("1", "吊点B", pad_b, (249, 115, 22, 255)),
        ("2", "起飞H", home_xyz, (168, 85, 247, 255)),
    ]
    wpc_w, wpc_h = int(134 * sc), int(42 * sc)
    wpc_x = w - wpc_w - int(14 * sc)
    wpc_y0 = by_start + 3 * (bh + int(7 * sc)) + int(14 * sc)
    for wi, (badge, _lbl, target_xyz, bcol) in enumerate(wp_cards):
        wy = wpc_y0 + wi * (wpc_h + int(6 * sc))
        d.rounded_rectangle([wpc_x, wy, wpc_x + wpc_w, wy + wpc_h], radius=int(5 * sc),
                            fill=(248, 250, 252, 230), outline=(226, 232, 240, 210), width=1)
        # Colored circle badge
        br = int(12 * sc)
        bcx, bcy = wpc_x + int(19 * sc), wy + wpc_h // 2
        d.ellipse([bcx - br, bcy - br, bcx + br, bcy + br], fill=bcol)
        d.text((bcx, bcy), badge, fill=(255, 255, 255, 255), font=f_xs, anchor="mm")
        hd = math.hypot(uav[0] - target_xyz[0], uav[1] - target_xyz[1])
        dz = float(target_xyz[2] - uav[2])
        d.text((wpc_x + int(38 * sc), wy + int(5 * sc)), f"{hd:5.1f}m", fill=(15, 23, 42, 255), font=f_sm)
        d.text((wpc_x + int(38 * sc), wy + int(22 * sc)), f"{dz:+5.1f}m", fill=(71, 85, 105, 255), font=f_xs)
        # Play `▶` triangle
        px_t, py_t = wpc_x + wpc_w - int(18 * sc), wy + wpc_h // 2
        d.polygon([(px_t - int(4 * sc), py_t - int(6 * sc)), (px_t - int(4 * sc), py_t + int(6 * sc)),
                   (px_t + int(6 * sc), py_t)], fill=(30, 41, 59, 235))

    # ==================================================================
    # 6. Bottom-Left Stacked Widget: Secondary Camera PiP + Satellite Mini-Map
    # ==================================================================
    mw, mh = int(206 * sc), int(118 * sc)
    mx0 = int(14 * sc)
    map_y0 = h - mh - int(14 * sc)

    mm = minimap_base.copy().convert("RGBA")
    mmd = ImageDraw.Draw(mm)
    pa_px = _world_to_minimap(pad_a[0], pad_a[1], meta, mw, mh)
    pb_px = _world_to_minimap(pad_b[0], pad_b[1], meta, mw, mh)
    pu_px = _world_to_minimap(uav[0], uav[1], meta, mw, mh)
    # Planned thin baseline A->B
    mmd.line([pa_px, pb_px], fill=(148, 163, 184, 175), width=max(1, int(1.5 * sc)))
    # Live accumulating purple flown trajectory polyline!
    if len(flown_xy) >= 2:
        pts_px = [_world_to_minimap(fx, fy, meta, mw, mh) for fx, fy in flown_xy]
        mmd.line(pts_px, fill=(192, 132, 252, 245), width=max(2, int(2.6 * sc)))
    mmd.ellipse([pa_px[0] - 5, pa_px[1] - 5, pa_px[0] + 5, pa_px[1] + 5], fill=(14, 165, 233, 255), outline=(255, 255, 255, 255))
    mmd.ellipse([pb_px[0] - 5, pb_px[1] - 5, pb_px[0] + 5, pb_px[1] + 5], fill=(249, 115, 22, 255), outline=(255, 255, 255, 255))
    mmd.text((max(2, pa_px[0] - 18), max(2, pa_px[1] - 18)), "装货点", fill=(255, 255, 255, 255), font=f_xs)
    mmd.text((max(2, pb_px[0] - 8), max(2, pb_px[1] - 18)), "B", fill=(253, 186, 116, 255), font=f_xs)
    yr = math.radians(float(rec.get("yaw_deg", 0.0)))
    tip = (pu_px[0] + int(8 * sc * math.cos(yr)), pu_px[1] - int(8 * sc * math.sin(yr)))
    lpt = (pu_px[0] + int(6 * sc * math.cos(yr + 2.4)), pu_px[1] - int(6 * sc * math.sin(yr + 2.4)))
    rpt = (pu_px[0] + int(6 * sc * math.cos(yr - 2.4)), pu_px[1] - int(6 * sc * math.sin(yr - 2.4)))
    mmd.polygon([tip, lpt, rpt], fill=(239, 68, 68, 255), outline=(255, 255, 255, 255))

    if pip_rgb is not None:
        pip_y0 = map_y0 - mh - int(8 * sc)
        pip_im = pip_rgb.resize((mw, mh), Image.BILINEAR).convert("RGBA")
        ov.paste(pip_im, (mx0, pip_y0))
        d.rectangle([mx0, pip_y0, mx0 + mw, pip_y0 + mh], outline=(255, 255, 255, 200), width=2)
        pip_lbl = "下视吊钩" if active_cam == "forward" else "前视FPV"
        d.rectangle([mx0 + 2, pip_y0 + 2, mx0 + int(72 * sc), pip_y0 + int(20 * sc)], fill=(15, 23, 42, 190))
        d.text((mx0 + int(7 * sc), pip_y0 + int(3 * sc)), pip_lbl, fill=(241, 245, 249, 255), font=f_xs)

    ov.paste(mm, (mx0, map_y0))
    d.rectangle([mx0, map_y0, mx0 + mw, map_y0 + mh], outline=(255, 255, 255, 200), width=2)

    # ==================================================================
    # 7. Bottom-Center 360° Obstacle Radar + Numeric Sector + 2x3 Telemetry
    # ==================================================================
    rc_r = int(50 * sc)
    rc_x = int(w * 0.39)
    rc_y = h - rc_r - int(16 * sc)
    d.ellipse([rc_x - rc_r, rc_y - rc_r, rc_x + rc_r, rc_y + rc_r],
              fill=(10, 18, 28, 192), outline=(148, 163, 184, 190), width=2)
    d.ellipse([rc_x - int(rc_r * 0.66), rc_y - int(rc_r * 0.66), rc_x + int(rc_r * 0.66), rc_y + int(rc_r * 0.66)],
              outline=(100, 116, 139, 120), width=1)
    d.ellipse([rc_x - int(rc_r * 0.33), rc_y - int(rc_r * 0.33), rc_x + int(rc_r * 0.33), rc_y + int(rc_r * 0.33)],
              outline=(100, 116, 139, 120), width=1)
    arc_col = (239, 68, 68, 230) if c_clr < 0.0 else ((250, 204, 21, 225) if c_clr < 6.0 else (34, 197, 94, 200))
    d.arc([rc_x - rc_r + 3, rc_y - rc_r + 3, rc_x + rc_r - 3, rc_y + rc_r - 3],
          start=225, end=315, fill=arc_col, width=max(3, int(6 * sc)))
    obs_dist_show = max(0.5, min(30.0, c_clr + 2.0))
    d.text((rc_x, rc_y - rc_r + int(17 * sc)), f"{obs_dist_show:3.1f}", fill=(255, 255, 255, 235), font=f_xs, anchor="mm")
    d.polygon([(rc_x, rc_y - int(8 * sc)), (rc_x - int(6 * sc), rc_y + int(7 * sc)), (rc_x + int(6 * sc), rc_y + int(7 * sc))],
              fill=(239, 68, 68, 255))

    tw, th = int(336 * sc), int(80 * sc)
    tx0, ty0 = rc_x + rc_r + int(12 * sc), h - th - int(14 * sc)
    d.rounded_rectangle([tx0, ty0, tx0 + tw, ty0 + th], radius=int(6 * sc),
                        fill=(10, 18, 28, 190), outline=(100, 116, 139, 155), width=1)
    agl_m = max(0.0, c_clr + c_h)
    cols = [
        ("水平速度", f"{vxy:4.1f} m/s", "对地高", f"{agl_m:4.1f} m"),
        ("垂直速度", f"{vz:+4.1f} m/s", "对起飞点高", f"{rel_h_home:+4.1f} m"),
        ("水平距离", f"{h_dist_home:5.1f} m", "海拔高", f"{asl_m:5.1f} m"),
    ]
    for ci, (l1, v1, l2, v2) in enumerate(cols):
        cx_i = tx0 + int(12 * sc) + ci * int(109 * sc)
        d.text((cx_i, ty0 + int(7 * sc)), l1, fill=(148, 163, 184, 255), font=f_xs)
        d.text((cx_i, ty0 + int(20 * sc)), v1, fill=(248, 250, 252, 255), font=f_sm)
        d.text((cx_i, ty0 + int(43 * sc)), l2, fill=(148, 163, 184, 255), font=f_xs)
        d.text((cx_i, ty0 + int(56 * sc)), v2, fill=(248, 250, 252, 255), font=f_sm)

    # Subtle bottom-right provenance watermark (distinguishes REAL 10Hz pilot vs RL policy cleanly!)
    if is_real_pilot:
        rid_str = str(source_meta.get("rid", ""))
        dt_str = str(source_meta.get("drone_type", "T100S"))
        wm_text = f"REAL 10Hz PILOT · {rid_str} ({dt_str})"
    else:
        wm_text = "AeroLift v2.2 RL · DJI RC Plus Twin"
    d.text((w - int(252 * sc), h - int(22 * sc)), wm_text, fill=(226, 232, 240, 210), font=f_xs)

    return Image.alpha_composite(img, ov).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-dir", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--scenes-root", default="/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
    ap.add_argument("--traj-json", default="", help="Optional trajectory JSON for source/rid/drone_type metadata")
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--view-mode", choices=["autoswitch", "forward_primary", "nadir_primary", "dual_side_by_side"], default="autoswitch")
    ap.add_argument("--save-keyframes", action="store_true")
    args = ap.parse_args()

    render_dir = Path(args.render_dir)
    scene_dir = Path(args.scenes_root) / args.site
    meta = json.loads((scene_dir / "scene_meta.json").read_text())

    source_meta = {"source": "rl_sim", "rid": "", "drone_type": "T100S"}
    if args.traj_json and Path(args.traj_json).exists():
        td = json.loads(Path(args.traj_json).read_text())
        source_meta["source"] = str(td.get("source", "rl_sim"))
        source_meta["rid"] = str(td.get("rid", ""))
        source_meta["drone_type"] = str(td.get("drone_type", td.get("airframe", "T100S")))

    manifest_p = render_dir / "render_manifest.json"
    if manifest_p.exists():
        records = json.loads(manifest_p.read_text())["records"]
    else:
        shards = sorted(render_dir.glob("manifest_shard_*.json"))
        records = []
        for sp in shards:
            records.extend(json.loads(sp.read_text())["records"])
        records.sort(key=lambda r: int(r["frame_idx"]))
    assert len(records) > 0, f"No rendered frame records found in {render_dir}"

    # Infer source metadata from first record if traj_json omitted
    if source_meta["source"] == "rl_sim" and records[0]["rec"].get("source") == "real_10hz_pilot":
        source_meta["source"] = "real_10hz_pilot"
        source_meta["rid"] = str(records[0]["rec"].get("rid", ""))
        source_meta["drone_type"] = str(records[0]["rec"].get("drone_type", "T100S"))

    sample_path = records[0]["file_forward"] or records[0]["file_nadir"]
    sample_im = Image.open(sample_path)
    w, h = sample_im.size
    out_w = w * 2 if args.view_mode == "dual_side_by_side" else w
    out_h = h
    sc = min(w / 1280.0, h / 720.0)
    f_xs = _find_zh_font(max(10, int(11 * sc)), False)
    f_sm = _find_zh_font(max(11, int(13 * sc)), False)
    f_md = _find_zh_font(max(12, int(15 * sc)), True)
    f_bd = _find_zh_font(max(13, int(16 * sc)), True)
    f_lg = _find_zh_font(max(15, int(20 * sc)), True)

    minimap_base = _make_minimap_base(scene_dir, int(206 * sc), int(118 * sc))
    home_xyz = tuple(float(v) for v in records[0]["rec"]["uav_pos"])
    all_xy: List[Tuple[float, float]] = [(float(r["rec"]["uav_pos"][0]), float(r["rec"]["uav_pos"][1])) for r in records]

    out_mp4 = Path(args.out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", str(args.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    key_idxs = {int(len(records) * 0.16), int(len(records) * 0.44), int(len(records) * 0.72)}
    for i, item in enumerate(records):
        rec = item["rec"]
        phase = str(rec.get("phase", ""))
        im_f = Image.open(item["file_forward"]).convert("RGB") if item.get("file_forward") else None
        im_n = Image.open(item["file_nadir"]).convert("RGB") if item.get("file_nadir") else None

        if args.view_mode == "dual_side_by_side":
            canvas = Image.new("RGB", (w * 2, h), (10, 14, 18))
            if im_f is not None:
                canvas.paste(im_f, (0, 0))
            if im_n is not None:
                canvas.paste(im_n, (w, 0))
            frame = canvas
        else:
            if args.view_mode == "forward_primary":
                use_nadir = False
            elif args.view_mode == "nadir_primary":
                use_nadir = True
            else:
                use_nadir = (phase in NADIR_PRIMARY_PHASES) and (im_n is not None)
            prim = im_n if (use_nadir and im_n is not None) else im_f
            pip = im_f if (use_nadir and im_f is not None) else (im_n if not use_nadir else None)
            frame = draw_dji_rc_hud(
                prim, pip, rec, all_xy[: i + 1], meta, minimap_base,
                "nadir" if use_nadir else "forward", source_meta, home_xyz,
                f_xs, f_sm, f_md, f_bd, f_lg,
            )

        if args.save_keyframes and i in key_idxs:
            frame.save(render_dir / f"rc_twin_keyframe_{i:04d}.png")
        assert proc.stdin is not None
        proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())

    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    assert rc == 0, f"ffmpeg failed with rc={rc}"
    print(f"DJI_RC_HUD_MP4_DONE: {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB, {len(records)} frames @ {args.fps}fps)")


if __name__ == "__main__":
    main()
