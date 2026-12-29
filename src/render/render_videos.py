"""HD multi-view OSMesa + ffmpeg video renderer with dynamic MjvCamera tracking."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from contracts.schema import MJCF_NAMES, SimConfig
from src.terrain import TerrainQuery, build_case80505_scene
from src.physics import build_world_mjcf, WindField, PropulsionBatteryModel
from src.control.mission_fsm import MissionRunner
from src.data_eval import load_zhushan_v2_tracks, compute_cte_metrics

ROOT = Path("/data/bamboo_mujoco_sim")
OUT_DIR = ROOT / "outputs"
KF_DIR = OUT_DIR / "keyframes"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_MD = _load_font(16, bold=True)
FONT_SM = _load_font(13, bold=False)


class FFmpegPipeWriter:
    """Stream RGB24 numpy frames straight to ffmpeg H.264 yuv420p MP4."""

    def __init__(self, out_path: Path, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path = out_path
        self.width = width
        self.height = height
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20",
            "-movflags", "+faststart", str(out_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, rgb: np.ndarray) -> None:
        assert self.proc.stdin is not None
        if rgb.shape != (self.height, self.width, 3):
            img = Image.fromarray(rgb).resize((self.width, self.height), Image.BILINEAR)
            rgb = np.asarray(img, dtype=np.uint8)
        self.proc.stdin.write(rgb.astype(np.uint8, copy=False).tobytes())

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with code {rc} for {self.out_path}")


def _make_kml_overlay_xml(base_world_xml: Path, out_xml: Path, kml_xy: np.ndarray, tq: TerrainQuery) -> None:
    tree = ET.parse(str(base_world_xml))
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None
    step = max(1, len(kml_xy) // 50)
    for i, pt in enumerate(kml_xy[::step]):
        x, y = float(pt[0]), float(pt[1])
        gz = float(tq.get_elevation(x, y))
        ET.SubElement(wb, "site", {
            "name": f"kml_gnd_{i}", "pos": f"{x:.2f} {y:.2f} {gz + 0.45:.2f}",
            "type": "sphere", "size": "0.80", "rgba": "1.0 0.22 0.12 0.90",
        })
        ET.SubElement(wb, "site", {
            "name": f"kml_air_{i}", "pos": f"{x:.2f} {y:.2f} {gz + 17.5:.2f}",
            "type": "sphere", "size": "0.45", "rgba": "1.0 0.85 0.10 0.75",
        })
    tree.write(str(out_xml), encoding="utf-8")


class DynamicCaptureProxy:
    """Renders dynamic MjvCamera views every `capture_every_n` physics steps."""

    def __init__(
        self,
        base_prop: PropulsionBatteryModel,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        view_specs: List[Tuple[str, str]],  # [(view_name, view_mode), ...]
        cam_w: int,
        cam_h: int,
        scene_meta: dict,
        capture_every_n: int = 50,  # 10 Hz sim -> 3x realtime at 30 fps
    ) -> None:
        self.base_prop = base_prop
        self.model = model
        self.data = data
        self.view_specs = view_specs
        self.renderer = mujoco.Renderer(model, height=cam_h, width=cam_w)
        self.capture_every_n = int(capture_every_n)
        self.step_idx = 0
        self.frames: Dict[str, List[np.ndarray]] = {name: [] for name, _ in view_specs}
        self.snap_stats: List[Dict[str, Any]] = []

        self.uav_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
        self.hook_top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_top"])
        self.hook_tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_site"])
        self.bundle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["payload_body"])

        pad_a = np.asarray(scene_meta["pad_A"], dtype=float)
        pad_b = np.asarray(scene_meta["pad_B"], dtype=float)
        self.mid_ab = 0.5 * (pad_a + pad_b)
        self.dist_ab = max(float(np.linalg.norm(pad_b[:2] - pad_a[:2])), 80.0)
        self.cam = mujoco.MjvCamera()

    def _render_view(self, mode: str, uav_pos: np.ndarray, load_pos: np.ndarray) -> np.ndarray:
        mujoco.mjv_defaultFreeCamera(self.model, self.cam)
        if mode == "overview":
            self.cam.lookat[:] = 0.45 * uav_pos + 0.55 * self.mid_ab
            self.cam.distance = float(min(max(0.55 * self.dist_ab, 95.0), 210.0))
            self.cam.azimuth = 112.0
            self.cam.elevation = -25.0
        elif mode == "chase":
            self.cam.lookat[:] = uav_pos + np.array([0.0, 0.0, -0.5])
            self.cam.distance = 8.0
            self.cam.azimuth = 128.0
            self.cam.elevation = -18.0
        elif mode == "sling":
            self.cam.lookat[:] = 0.5 * (uav_pos + load_pos)
            self.cam.distance = 20.5
            self.cam.azimuth = 92.0
            self.cam.elevation = -12.0
        self.renderer.update_scene(self.data, camera=self.cam)
        return self.renderer.render().copy()

    def step_actuators_and_power(self, model, data, thrust_cmd_N, torque_cmd_Nm, dt, is_loaded=False):
        res = self.base_prop.step_actuators_and_power(model, data, thrust_cmd_N, torque_cmd_Nm, dt, is_loaded=is_loaded)
        if self.step_idx % self.capture_every_n == 0:
            uav_pos = data.xpos[self.uav_id].copy()
            p_top = data.site_xpos[self.hook_top_id].copy()
            p_bdl = data.xpos[self.bundle_id].copy()
            p_hook = data.site_xpos[self.hook_tip_id].copy()
            load_pos = p_bdl if is_loaded else p_hook
            for name, mode in self.view_specs:
                self.frames[name].append(self._render_view(mode, uav_pos, load_pos))
            r = p_bdl - p_top
            sw = float(np.degrees(np.arctan2(np.hypot(r[0], r[1]), max(-float(r[2]), 1e-3)))) if is_loaded else 0.0
            self.snap_stats.append({
                "t": float(data.time),
                "uav_pos": uav_pos.tolist(),
                "bundle_pos": p_bdl.tolist(),
                "is_loaded": bool(is_loaded),
                "swing_deg": sw,
                "power_kW": float(res["power_kW"]),
                "energy_Wh": float(res["energy_Wh"]),
                "soc": float(res["soc"]),
                "thrust_N": float(res.get("thrust_actual_N", res.get("thrust_N", thrust_cmd_N))),
            })
        self.step_idx += 1
        return res

    def close(self) -> None:
        self.renderer.close()


def _draw_sparkline(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, series, y_max: float, title: str) -> None:
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(18, 24, 34), outline=(65, 82, 105), width=1)
    draw.text((x0 + 8, y0 + 4), title, fill=(210, 222, 238), font=FONT_SM)
    px0, py0, px1, py1 = x0 + 10, y0 + 24, x0 + w - 10, y0 + h - 10
    for vals, color, _ in series:
        if len(vals) < 2:
            continue
        pts = []
        n = len(vals)
        for i, v in enumerate(vals):
            tx = px0 + (px1 - px0) * (i / max(n - 1, 1))
            vy = py1 - (py1 - py0) * float(np.clip(v / max(y_max, 1e-6), 0.0, 1.0))
            pts.append((tx, vy))
        draw.line(pts, fill=color, width=2)


def _banner_label(img_arr: np.ndarray, label: str, accent=(56, 189, 248)) -> np.ndarray:
    im = Image.fromarray(img_arr)
    d = ImageDraw.Draw(im)
    d.rectangle([8, 8, min(img_arr.shape[1] - 8, 24 + len(label) * 8), 34], fill=(10, 14, 22))
    d.rectangle([8, 8, 12, 34], fill=accent)
    d.text((18, 12), label, fill=(240, 246, 252), font=FONT_SM)
    return np.asarray(im, dtype=np.uint8)


def render_case80505_demo() -> None:
    print("[Video 1] Rendering case80505_demo_hd.mp4...")
    scene_dir = ROOT / "assets" / "scenes" / "case80505"
    scene_meta = build_case80505_scene(scene_dir)
    tq = TerrainQuery(scene_dir / "scene_meta.json")
    cfg = SimConfig(control_mode="anti_swing", wind_speed_ms=6.0, gust_amp_ms=1.5, m_payload_kg=70.4, hook_dwell_s=5.5, release_dwell_s=4.5, max_time_s=200.0)

    tmp_xml = f"/tmp/vid_c8_{uuid.uuid4().hex[:8]}.xml"
    build_world_mjcf(str(scene_dir / "terrain.xml"), scene_meta, cfg, tmp_xml)
    m = mujoco.MjModel.from_xml_path(tmp_xml)
    os.remove(tmp_xml)
    d = mujoco.MjData(m)

    wf = WindField(wind_speed_ms=6.0, wind_dir_deg=90.0, gust_amp_ms=1.5)
    pb = PropulsionBatteryModel(cfg)
    proxy = DynamicCaptureProxy(
        pb, m, d,
        [("ov", "overview"), ("ch", "chase"), ("sl", "sling")],
        cam_w=640, cam_h=360, scene_meta=scene_meta, capture_every_n=50,
    )
    res = MissionRunner(m, d, scene_meta, cfg, terrain_query=tq, wind_field=wf, propulsion=proxy).run()
    proxy.close()
    print(f"  [Video 1] frames={len(proxy.snap_stats)}, success={res.success}, t={res.cycle_time_s:.1f}s")

    writer = FFmpegPipeWriter(OUT_DIR / "case80505_demo_hd.mp4", width=1280, height=720, fps=30)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    n_frames = len(proxy.snap_stats)
    sw_hist: List[float] = []
    pw_hist: List[float] = []
    kf_idx_map = {
        int(0.06 * n_frames): "kf1_takeoff_A.png",
        int(0.30 * n_frames): "kf2_hook_B.png",
        int(0.58 * n_frames): "kf3_climb_valley.png",
        int(0.84 * n_frames): "kf4_release_A.png",
    }

    for i in range(n_frames):
        st = proxy.snap_stats[i]
        sw_hist.append(st["swing_deg"])
        pw_hist.append(st["power_kW"])

        p_ov = _banner_label(proxy.frames["ov"][i], "1. Valley Overview (case80505 5m DEM)", (34, 197, 94))
        p_ch = _banner_label(proxy.frames["ch"][i], "2. DJI T100 Follow Camera", (56, 189, 248))
        p_sl = _banner_label(proxy.frames["sl"][i], "3. 12m Flexible Sling & 70.4 kg Bamboo", (251, 146, 60))

        hud = Image.new("RGB", (640, 360), (12, 17, 26))
        hd = ImageDraw.Draw(hud)
        hd.rectangle([10, 10, 630, 350], outline=(48, 64, 88), width=2)
        hd.text((22, 18), "MuJoCo Bamboo Sling Telemetry (3x Realtime | 6 m/s Wind)", fill=(248, 250, 252), font=FONT_MD)
        mode_str = "LOADED 70.4 kg CLIMB" if st["is_loaded"] else "EMPTY APPROACH/RETURN"
        mode_col = (251, 191, 36) if st["is_loaded"] else (96, 165, 250)
        hd.text((22, 48), f"State: {mode_str}", fill=mode_col, font=FONT_MD)
        hd.text((22, 78), f"Time: {st['t']:5.1f} s    Thrust: {st['thrust_N']:6.0f} N", fill=(203, 213, 225), font=FONT_MD)
        hd.text((22, 106), f"Swing: {st['swing_deg']:5.2f} deg   Power: {st['power_kW']:5.2f} kW", fill=(203, 213, 225), font=FONT_MD)
        hd.text((22, 134), f"Energy: {st['energy_Wh']:5.1f} Wh  SOC: {st['soc']*100:5.1f}%", fill=(203, 213, 225), font=FONT_MD)
        uav_p = st["uav_pos"]
        hd.text((22, 162), f"UAV ENU: ({uav_p[0]:5.1f}, {uav_p[1]:5.1f}, {uav_p[2]:5.1f}) m", fill=(148, 163, 184), font=FONT_SM)
        _draw_sparkline(hd, 22, 192, 285, 145, [(sw_hist[-150:], (52, 211, 153), "Swing")], 35.0, "Loaded Swing Angle [0-35 deg]")
        _draw_sparkline(hd, 325, 192, 290, 145, [(pw_hist[-150:], (56, 189, 248), "Power")], 24.0, "Motor Power [0-24 kW]")

        quad = np.zeros((720, 1280, 3), dtype=np.uint8)
        quad[0:360, 0:640] = p_ov
        quad[0:360, 640:1280] = p_ch
        quad[360:720, 0:640] = p_sl
        quad[360:720, 640:1280] = np.asarray(hud, dtype=np.uint8)
        writer.write(quad)
        if i in kf_idx_map:
            Image.fromarray(quad).save(KF_DIR / kf_idx_map[i])
    writer.close()
    print("[Video 1] DONE!")


def render_baseline_vs_antiswing() -> None:
    print("[Video 2] Rendering case80505_baseline_vs_antiswing_9ms.mp4...")
    scene_dir = ROOT / "assets" / "scenes" / "case80505"
    scene_meta = build_case80505_scene(scene_dir)
    tq = TerrainQuery(scene_dir / "scene_meta.json")

    runs_frames, runs_stats = {}, {}
    for mode in ("baseline", "anti_swing"):
        cfg = SimConfig(control_mode=mode, wind_speed_ms=9.0, gust_amp_ms=2.0, m_payload_kg=70.4, hook_dwell_s=5.5, release_dwell_s=4.5, max_time_s=200.0)
        tmp_xml = f"/tmp/vid_cmp_{mode}_{uuid.uuid4().hex[:8]}.xml"
        build_world_mjcf(str(scene_dir / "terrain.xml"), scene_meta, cfg, tmp_xml)
        m = mujoco.MjModel.from_xml_path(tmp_xml)
        os.remove(tmp_xml)
        d = mujoco.MjData(m)
        wf = WindField(wind_speed_ms=9.0, wind_dir_deg=90.0, gust_amp_ms=2.0)
        pb = PropulsionBatteryModel(cfg)
        proxy = DynamicCaptureProxy(pb, m, d, [("sl", "sling")], cam_w=640, cam_h=540, scene_meta=scene_meta, capture_every_n=50)
        res = MissionRunner(m, d, scene_meta, cfg, terrain_query=tq, wind_field=wf, propulsion=proxy).run()
        proxy.close()
        runs_frames[mode] = proxy.frames["sl"]
        runs_stats[mode] = proxy.snap_stats
        print(f"  [Video 2 {mode}] frames={len(proxy.snap_stats)} l_max={res.loaded_max_swing_deg:.2f}deg")

    n_max = max(len(runs_stats["baseline"]), len(runs_stats["anti_swing"]))
    writer = FFmpegPipeWriter(OUT_DIR / "case80505_baseline_vs_antiswing_9ms.mp4", width=1280, height=720, fps=30)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    b_hist, a_hist = [], []
    kf_idx = int(0.60 * n_max)

    for i in range(n_max):
        ib = min(i, len(runs_stats["baseline"]) - 1)
        ia = min(i, len(runs_stats["anti_swing"]) - 1)
        sb = runs_stats["baseline"][ib]
        sa = runs_stats["anti_swing"][ia]
        b_hist.append(sb["swing_deg"])
        a_hist.append(sa["swing_deg"])

        left = _banner_label(runs_frames["baseline"][ib], f"BASELINE PID (9 m/s Wind) | Swing: {sb['swing_deg']:.1f} deg", (239, 68, 68))
        right = _banner_label(runs_frames["anti_swing"][ia], f"ANTI-SWING ZVD+Damp (9 m/s Wind) | Swing: {sa['swing_deg']:.1f} deg", (16, 185, 129))

        bar = Image.new("RGB", (1280, 180), (14, 19, 28))
        bd = ImageDraw.Draw(bar)
        bd.text((20, 12), f"9 m/s Crosswind Side-by-Side (3x Realtime) | t_base={sb['t']:.1f}s vs t_anti={sa['t']:.1f}s", fill=(241, 245, 249), font=FONT_MD)
        bd.text((20, 40), f"Baseline E={sb['energy_Wh']:.1f} Wh | Anti-Swing E={sa['energy_Wh']:.1f} Wh | Red=Baseline, Green=Anti-Swing", fill=(148, 163, 184), font=FONT_SM)
        _draw_sparkline(bd, 20, 64, 1240, 106, [(b_hist[-250:], (239, 68, 68), "Baseline"), (a_hist[-250:], (16, 185, 129), "Anti-Swing")], 40.0, "Real-Time Loaded Swing Angle [0-40 deg]")

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[0:540, 0:640] = left
        canvas[0:540, 640:1280] = right
        canvas[540:720, 0:1280] = np.asarray(bar, dtype=np.uint8)
        writer.write(canvas)
        if i == kf_idx:
            Image.fromarray(canvas).save(KF_DIR / "kf5_9ms_baseline_vs_antiswing.png")
    writer.close()
    print("[Video 2] DONE!")


def render_v2_real_kml_replay() -> None:
    print("[Video 3] Rendering v2_real_kml_replay.mp4...")
    df_res = pd.read_csv(OUT_DIR / "exp1_v2_real_tracks_validation.csv")
    df_tracks = load_zhushan_v2_tracks(project_kml=True)
    mrg = df_tracks.merge(df_res[["record_id", "success", "cycle_time_s", "cte_median_m", "battery_used_pp_lap"]], on="record_id")
    cand = mrg[(mrg["success"] == True) & (mrg["range_m"].between(180, 360)) & (mrg["dh_m"].abs() > 25) & (mrg["cte_median_m"] < 2.0)].copy()
    if len(cand) == 0:
        cand = mrg[mrg["success"] == True].copy()
    cand["lat_span"] = cand["kml_points_xy"].apply(lambda arr: float(np.max(np.abs(np.asarray(arr)[:, 1]))) if len(arr) else 0.0)
    pick = cand.sort_values("lat_span", ascending=False).iloc[0]
    rid = str(pick["record_id"])
    print(f"  [Video 3] Picked track {rid}: range={pick['range_m']:.1f}m, dh={pick['dh_m']:+.1f}m, CTE_med={pick['cte_median_m']:.2f}m")

    scene_dir = ROOT / "assets" / "scenes" / "v2_tracks" / rid
    with open(scene_dir / "scene_meta.json", "r", encoding="utf-8") as f:
        scene_meta = json.load(f)
    tq = TerrainQuery(scene_dir / "scene_meta.json")

    cfg = SimConfig(
        control_mode="anti_swing",
        wind_speed_ms=float(pick["wind_ms"]),
        gust_amp_ms=min(1.5, 0.25 * float(pick["wind_ms"])),
        m_payload_kg=float(pick["payload_per_lap_kg"]),
        hook_dwell_s=5.5,
        release_dwell_s=4.5,
        max_time_s=320.0,
    )
    tmp_base = f"/tmp/vid_v2_base_{uuid.uuid4().hex[:8]}.xml"
    tmp_kml = f"/tmp/vid_v2_kml_{uuid.uuid4().hex[:8]}.xml"
    build_world_mjcf(str(scene_dir / "terrain.xml"), scene_meta, cfg, tmp_base)
    _make_kml_overlay_xml(Path(tmp_base), Path(tmp_kml), np.asarray(pick["kml_points_xy"]), tq)
    m = mujoco.MjModel.from_xml_path(tmp_kml)
    os.remove(tmp_base)
    os.remove(tmp_kml)
    d = mujoco.MjData(m)

    wf = WindField(wind_speed_ms=cfg.wind_speed_ms, wind_dir_deg=90.0, gust_amp_ms=cfg.gust_amp_ms)
    pb = PropulsionBatteryModel(cfg)
    proxy = DynamicCaptureProxy(pb, m, d, [("ov", "overview"), ("ch", "chase")], cam_w=640, cam_h=540, scene_meta=scene_meta, capture_every_n=50)
    wp_b = np.asarray(pick["waypoints_to_B"], dtype=float).tolist()
    wp_a = np.asarray(pick["waypoints_to_A"], dtype=float).tolist()
    res = MissionRunner(m, d, scene_meta, cfg, terrain_query=tq, wind_field=wf, propulsion=proxy, waypoints_to_B=wp_b, waypoints_to_A=wp_a).run()
    proxy.close()

    kml_segs_xy = pick["kml_segments_xy"]
    writer = FFmpegPipeWriter(OUT_DIR / "v2_real_kml_replay.mp4", width=1280, height=720, fps=30)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    n_frames = len(proxy.snap_stats)
    kf_idx = int(0.62 * n_frames)

    for i in range(n_frames):
        st = proxy.snap_stats[i]
        cte_now = compute_cte_metrics(np.array([st["uav_pos"][:2]]), kml_segs_xy)["cte_median_m"]
        left = _banner_label(proxy.frames["ov"][i], f"Real Zhushan v2.1 {rid} (Red=DJI KML, Gold=Corridor)", (245, 158, 11))
        right = _banner_label(proxy.frames["ch"][i], f"MuJoCo T100 Replay | Payload={cfg.m_payload_kg:.1f}kg | CTE={cte_now:.2f}m", (56, 189, 248))

        bar = Image.new("RGB", (1280, 180), (14, 19, 28))
        bd = ImageDraw.Draw(bar)
        bd.text((24, 16), f"Zhushan v2.1 Real Track Replay: {rid} | Span={pick['range_m']:.1f}m | dh={pick['dh_m']:+.1f}m | Wind={cfg.wind_speed_ms:.2f}m/s", fill=(248, 250, 252), font=FONT_MD)
        bd.text((24, 52), f"Duration Comparison: Sim={res.cycle_time_s:.1f}s vs Observed={pick['t_obs_lap_s']:.1f}s", fill=(52, 211, 153), font=FONT_MD)
        bd.text((24, 86), f"Battery Comparison:  Sim={res.total_energy_Wh/2132.0*100:.1f}pp vs Observed={pick['dq_obs_lap_pp']:.1f}pp  (P={st['power_kW']:.1f}kW, SOC={st['soc']*100:.1f}%)", fill=(56, 189, 248), font=FONT_MD)
        bd.text((24, 122), f"Live Cross-Track Error vs Real DJI KML: {cte_now:.2f} m (Mission Median CTE={pick['cte_median_m']:.2f} m)", fill=(251, 191, 36), font=FONT_MD)

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[0:540, 0:640] = left
        canvas[0:540, 640:1280] = right
        canvas[540:720, 0:1280] = np.asarray(bar, dtype=np.uint8)
        writer.write(canvas)
        if i == kf_idx:
            Image.fromarray(canvas).save(KF_DIR / "kf6_v2_real_kml_replay.png")
    writer.close()
    print("[Video 3] DONE!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", choices=["1", "2", "3", "all"], default="all")
    args = parser.parse_args()
    t0 = time.time()
    if args.video in ("1", "all"):
        render_case80505_demo()
    if args.video in ("2", "all"):
        render_baseline_vs_antiswing()
    if args.video in ("3", "all"):
        render_v2_real_kml_replay()
    print(f"Render finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
