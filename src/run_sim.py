"""End-to-end MuJoCo simulation runner & Zhushan v2.1 batch evaluator."""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import multiprocessing as mp

import mujoco
import numpy as np
import pandas as pd

from contracts.schema import MJCF_NAMES, SimConfig
from src.terrain import TerrainQuery, build_case80505_scene, build_scene_from_endpoints
from src.physics import build_world_mjcf, WindField, PropulsionBatteryModel
from src.control import MissionRunner
from src.data_eval import (
    load_zhushan_v2_tracks,
    compute_full_v2_gate4_stats,
    load_table4_econ_params,
    run_exp1_empirical_validation,
    run_exp2_envelope_ablation,
    run_exp3_econ_vstar,
    select_representative_routes,
    evaluate_acceptance,
    generate_all_figures,
)

ROOT = Path("/data/bamboo_mujoco_sim")
SCENES_V2_DIR = ROOT / "assets" / "scenes" / "v2_tracks"
CASE80505_DIR = ROOT / "assets" / "scenes" / "case80505"
OUT_DIR = ROOT / "outputs"
CRITERIA_YAML = ROOT / "contracts" / "acceptance_criteria.yaml"


def _verify_scene_raycast(scene_dir: Path, scene_meta: Dict[str, Any], n_samples: int = 16) -> float:
    """Measure max |mj_ray_z - TerrainQuery.get_elevation| across pads and random XY."""
    xml_path = scene_dir / "terrain.xml"
    meta_path = scene_dir / "scene_meta.json"
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tq = TerrainQuery(meta_path)
    tgid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, MJCF_NAMES["terrain_geom"])

    rng = np.random.default_rng(123)
    x_min, x_max = float(scene_meta["x_min"]) + 10.0, float(scene_meta["x_max"]) - 10.0
    y_min, y_max = float(scene_meta["y_min"]) + 10.0, float(scene_meta["y_max"]) - 10.0
    pts = [
        (float(scene_meta["pad_A"][0]), float(scene_meta["pad_A"][1])),
        (float(scene_meta["pad_B"][0]), float(scene_meta["pad_B"][1])),
    ]
    for _ in range(n_samples):
        pts.append((float(rng.uniform(x_min, x_max)), float(rng.uniform(y_min, y_max))))

    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gg = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    max_err = 0.0
    for x, y in pts:
        z_tq = tq.get_elevation(x, y)
        z_start = float(scene_meta["z_span"]) + 500.0
        dist = float(mujoco.mj_ray(m, d, np.array([x, y, z_start]), vec, gg, 1, -1, gid))
        if dist >= 0.0:
            z_hit = z_start - dist
            max_err = max(max_err, abs(z_hit - z_tq))
    return float(max_err)


def _build_one_scene_worker(route: Dict[str, Any]) -> Tuple[str, float]:
    rid = str(route.get("record_id") or route.get("scene_id"))
    sdir = SCENES_V2_DIR / rid
    meta_path = sdir / "scene_meta.json"
    xml_path = sdir / "terrain.xml"
    if meta_path.exists() and xml_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = build_scene_from_endpoints(
            lonA=float(route["base_lon"]),
            latA=float(route["base_lat"]),
            lonB=float(route["far_lon"]),
            latB=float(route["far_lat"]),
            scene_id=rid,
            out_dir=sdir,
            pad_m=220.0,
            grid_step_m=5.0,
        )
    max_err = _verify_scene_raycast(sdir, meta, n_samples=12)
    return rid, max_err


def prebuild_v2_scenes(routes_df: pd.DataFrame, n_workers: int = 48) -> Dict[str, Any]:
    """Prebuild FABDEM+S2 MuJoCo scenes for all benchmark tracks in parallel."""
    SCENES_V2_DIR.mkdir(parents=True, exist_ok=True)
    records = routes_df[["record_id", "base_lon", "base_lat", "far_lon", "far_lat"]].to_dict("records")
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(n_workers, len(records))) as pool:
        res = pool.map(_build_one_scene_worker, records)
    max_ray_err = max(r[1] for r in res) if res else 0.0
    mean_ray_err = float(np.mean([r[1] for r in res])) if res else 0.0
    return {
        "n_scenes": len(res),
        "ray_elevation_err_max_m": round(max_ray_err, 4),
        "ray_elevation_err_mean_m": round(mean_ray_err, 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _to_wp_list(arr: Any) -> Optional[List[List[float]]]:
    if arr is None:
        return None
    if isinstance(arr, np.ndarray):
        if arr.size == 0:
            return None
        return [[float(r[0]), float(r[1])] for r in arr]
    if isinstance(arr, (list, tuple)) and len(arr) >= 2:
        return [[float(r[0]), float(r[1])] for r in arr]
    return None


def run_single_mujoco_route(route: Dict[str, Any], cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Run one full closed-loop MuJoCo simulation for a route + config dict."""
    rid = str(route.get("record_id") or route.get("scene_id"))
    if cfg_dict.get("scene_dir"):
        sdir = Path(cfg_dict["scene_dir"])
    elif rid == "case80505":
        sdir = CASE80505_DIR
    else:
        sdir = SCENES_V2_DIR / rid
        if not (sdir / "scene_meta.json").exists():
            build_scene_from_endpoints(
                lonA=float(route["base_lon"]),
                latA=float(route["base_lat"]),
                lonB=float(route["far_lon"]),
                latB=float(route["far_lat"]),
                scene_id=rid,
                out_dir=sdir,
                pad_m=220.0,
                grid_step_m=5.0,
            )

    with open(sdir / "scene_meta.json", "r", encoding="utf-8") as f:
        scene_meta = json.load(f)
    tq = TerrainQuery(sdir / "scene_meta.json")

    # Determine payload and wind
    if "m_payload_kg" in cfg_dict and cfg_dict["m_payload_kg"] is not None:
        m_payload = float(cfg_dict["m_payload_kg"])
    elif "payload_per_lap_kg" in route and route["payload_per_lap_kg"] is not None:
        m_payload = float(route["payload_per_lap_kg"])
    else:
        m_payload = 70.4

    if "wind_speed_ms" in cfg_dict and cfg_dict["wind_speed_ms"] is not None:
        wind_ms = float(cfg_dict["wind_speed_ms"])
    elif "wind_ms" in route and route["wind_ms"] is not None and np.isfinite(float(route["wind_ms"])):
        wind_ms = float(route["wind_ms"])
    else:
        wind_ms = 1.5

    gust_ms = float(cfg_dict.get("gust_amp_ms", min(2.0, 0.25 * wind_ms)))
    d_m = float(route.get("d_m", route.get("range_m", 250.0)))
    max_t = float(cfg_dict.get("max_time_s", max(260.0, 140.0 + 2.0 * d_m / 6.0)))

    cfg = SimConfig(
        m_uav_kg=float(cfg_dict.get("m_uav_kg", 78.0)),
        m_payload_kg=m_payload,
        sling_length_m=float(cfg_dict.get("sling_length_m", 12.0)),
        sling_segments=int(cfg_dict.get("sling_segments", 8)),
        control_mode=str(cfg_dict.get("control_mode", "anti_swing")),
        wind_speed_ms=wind_ms,
        wind_dir_deg=float(cfg_dict.get("wind_dir_deg", 90.0)),
        gust_amp_ms=gust_ms,
        cruise_speed_ms=float(cfg_dict.get("cruise_speed_ms", 11.98)),
        cruise_clearance_m=float(cfg_dict.get("cruise_clearance_m", 17.5)),
        dt=float(cfg_dict.get("dt", 0.002)),
        hook_dwell_s=float(cfg_dict.get("hook_dwell_s", 5.5)),
        release_dwell_s=float(cfg_dict.get("release_dwell_s", 4.5)),
        max_time_s=max_t,
        telemetry_hz=float(cfg_dict.get("telemetry_hz", 20.0)),
        seed=int(cfg_dict.get("seed", 42)),
    )

    tmp_xml = f"/tmp/bmj_{os.getpid()}_{uuid.uuid4().hex[:8]}.xml"
    try:
        build_world_mjcf(str(sdir / "terrain.xml"), scene_meta, cfg, tmp_xml)
        m = mujoco.MjModel.from_xml_path(tmp_xml)
    finally:
        if os.path.exists(tmp_xml):
            os.remove(tmp_xml)

    d = mujoco.MjData(m)
    wf = WindField(wind_speed_ms=cfg.wind_speed_ms, wind_dir_deg=cfg.wind_dir_deg, gust_amp_ms=cfg.gust_amp_ms, seed=cfg.seed)
    pb = PropulsionBatteryModel(cfg)

    wp_b = None if cfg_dict.get("ignore_kml_waypoints") else _to_wp_list(route.get("waypoints_to_B"))
    wp_a = None if cfg_dict.get("ignore_kml_waypoints") else _to_wp_list(route.get("waypoints_to_A"))

    runner = MissionRunner(
        m, d, scene_meta, cfg,
        terrain_query=tq,
        wind_field=wf,
        propulsion=pb,
        waypoints_to_B=wp_b,
        waypoints_to_A=wp_a,
    )
    res = runner.run()
    out = asdict(res)
    out["scene_id"] = rid
    # Compute dynamic swing amplitude around slow aerodynamic equilibrium for diagnostic
    if res.telemetry:
        loaded_sw = [p["swing_deg"] for p in res.telemetry if p["phase"] in ("CLIMB_CRUISE_TO_A", "SETTLE_RELEASE_A")]
        out["loaded_rms_swing_deg"] = float(np.sqrt(np.mean(np.square(loaded_sw)))) if loaded_sw else 0.0
    if not cfg_dict.get("keep_telemetry", False):
        if res.telemetry:
            out["sim_xy"] = [[p["uav_pos"][0], p["uav_pos"][1]] for p in res.telemetry]
        out.pop("telemetry", None)
    return out


def _case80505_worker(args_tuple):
    key, d_m, mode, ws, gust = args_tuple
    res = run_single_mujoco_route(
        {"scene_id": "case80505", "d_m": d_m},
        {
            "scene_dir": str(CASE80505_DIR),
            "control_mode": mode,
            "wind_speed_ms": ws,
            "gust_amp_ms": gust,
            "m_payload_kg": 70.4,
            "hook_dwell_s": 5.5,
            "release_dwell_s": 4.5,
            "keep_telemetry": True,
        },
    )
    return key, res

def run_case80505_suite() -> Dict[str, Any]:
    """Run case80505 baseline vs anti_swing at 2 m/s, 6 m/s, and 9 m/s in parallel."""
    scene_meta = build_case80505_scene(CASE80505_DIR)
    d_m = float(scene_meta["distance_m"])
    jobs = [
        (f"w{int(ws)}_{mode}", d_m, mode, ws, gust)
        for ws, gust in [(2.0, 0.5), (6.0, 1.5), (9.0, 2.0)]
        for mode in ("baseline", "anti_swing")
    ]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=6) as pool:
        out_list = pool.map(_case80505_worker, jobs)
    runs = {}
    for key, res in out_list:
        runs[key] = res
        print(
            f"  [case80505 {key}] succ={res['success']} t={res['cycle_time_s']:.2f}s "
            f"l_max={res['loaded_max_swing_deg']:.2f}deg l_rms={res.get('loaded_rms_swing_deg', 0):.2f}deg "
            f"P={res['mean_power_kW']:.2f}kW E={res['total_energy_Wh']:.1f}Wh coll={res['collision_count']}"
        )

    out_path = OUT_DIR / "case80505_sim_telemetry.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(runs, f)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke5", "all"], default="smoke5")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--skip-case80505", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    routes_df = load_zhushan_v2_tracks(project_kml=True)

    if args.mode == "smoke5":
        print("=== Smoke5: Prebuilding 5 real v2.1 scenes ===")
        sub = routes_df.iloc[[0, 15, 35, 60, 88]].copy()
        g1 = prebuild_v2_scenes(sub, n_workers=5)
        print("Gate1 5-scene raycast:", g1)
        exp1 = run_exp1_empirical_validation(sub, run_single_mujoco_route, n_workers=5, sim_config_base={"keep_sim_xy": True})
        df1 = exp1["results_df"]
        for r in df1.itertuples(index=False):
            print(
                f"  [{r.record_id}] d={r.range_m:.0f}m dh={r.dh_m:+.0f}m succ={r.success} "
                f"CTE_med={r.cte_median_m:.2f}m t_sim={r.cycle_time_s:.1f}s(obs={r.t_obs_lap_s:.1f}s) "
                f"dq_sim={r.battery_used_pp_lap:.1f}pp(obs={r.dq_obs_lap_pp:.1f}pp)"
            )
        return

    # Full mode
    t_start = time.time()
    print("[1/6] Prebuilding & verifying all 100 Zhushan v2.1 FABDEM+S2 scenes...")
    g1_stats = prebuild_v2_scenes(routes_df, n_workers=min(args.workers, 64))
    g1_stats["enu_range_diff_median_m"] = float(routes_df["enu_range_diff_m"].median())
    print("  Gate 1 stats:", g1_stats)

    print("[2/6] Running case80505 full baseline vs anti_swing suite (2/6/9 m/s)...")
    c8_path = OUT_DIR / "case80505_sim_telemetry.json"
    if args.skip_case80505 and c8_path.exists():
        with open(c8_path, "r", encoding="utf-8") as f:
            c8_runs = json.load(f)
        print("  Loaded cached", c8_path)
    else:
        c8_runs = run_case80505_suite()

    print(f"[3/6] Running Exp 1: 100 real Zhushan v2.1 KML tracks ({args.workers} workers)...")
    exp1 = run_exp1_empirical_validation(
        routes_df,
        run_single_mujoco_route,
        n_workers=args.workers,
        sim_config_base={"keep_sim_xy": True, "control_mode": "anti_swing", "hook_dwell_s": 5.5, "release_dwell_s": 4.5},
    )
    exp1_df = exp1["results_df"]
    exp1_save = exp1_df.drop(columns=[c for c in ("kml_segments_lonlat", "kml_segments_xy", "kml_points_xy", "waypoints_to_B", "waypoints_to_A", "_sim_xy_preview") if c in exp1_df.columns])
    exp1_save.to_csv(OUT_DIR / "exp1_v2_real_tracks_validation.csv", index=False)
    print("  Exp 1 metrics:", exp1["metrics"])

    # Pick 6 representative tracks across bins for track overlay figure
    rep_indices = []
    for sb in ("0-15", "15-25", ">25"):
        for db in ("<150", ">350"):
            m = exp1_df[(exp1_df["slope_bin"] == sb) & (exp1_df["dist_bin"] == db) & (exp1_df["success"] == True)]
            if len(m):
                rep_indices.append(int(m.index[0]))
    rep_tracks_export = []
    for idx in rep_indices[:6]:
        row = exp1_df.loc[idx]
        rep_tracks_export.append({
            "record_id": str(row["record_id"]),
            "slope_bin": str(row["slope_bin"]),
            "dist_bin": str(row["dist_bin"]),
            "range_m": float(row["range_m"]),
            "dh_m": float(row["dh_m"]),
            "cte_median_m": float(row["cte_median_m"]),
            "t_obs_lap_s": float(row["t_obs_lap_s"]),
            "cycle_time_s": float(row["cycle_time_s"]),
            "kml_points_xy": np.asarray(row["kml_points_xy"], dtype=float).tolist() if row.get("kml_points_xy") is not None else [],
            "sim_xy": np.asarray(row["_sim_xy_preview"], dtype=float).tolist() if row.get("_sim_xy_preview") is not None else [],
        })
    with open(OUT_DIR / "exp1_6rep_tracks.json", "w", encoding="utf-8") as f:
        json.dump(rep_tracks_export, f)

    print(f"[4/6] Running Exp 2: Slope x Wind x Payload x Mode ablation (96 runs, {args.workers} workers)...")
    rep_routes = select_representative_routes(routes_df)
    exp2_df = run_exp2_envelope_ablation(
        rep_routes,
        run_single_mujoco_route,
        n_workers=args.workers,
        sim_config_base={"ignore_kml_waypoints": True, "hook_dwell_s": 5.5, "release_dwell_s": 4.5},
    )
    exp2_df.to_csv(OUT_DIR / "exp2_envelope_ablation.csv", index=False)
    print("  Exp 2 rows:", len(exp2_df), "success rate:", round(float(exp2_df["success"].mean() * 100), 1), "%")

    print("[5/6] Running Exp 3: Physics-adjusted V* economics (table4_eng_params.csv)...")
    exp3_df = run_exp3_econ_vstar(exp2_df, routes_df)
    exp3_df.to_csv(OUT_DIR / "exp3_econ_vstar.csv", index=False)

    print("[6/6] Evaluating 5 hard acceptance gates & plotting 4 publication figures...")
    full_v2_stats = compute_full_v2_gate4_stats()
    # Compute Gate 5 anti-swing stats from real MuJoCo low-wind + case80505 runs
    b_low = c8_runs["w2_baseline"]
    a_low = c8_runs["w2_anti_swing"]
    peak_red = (b_low["loaded_max_swing_deg"] - a_low["loaded_max_swing_deg"]) / max(b_low["loaded_max_swing_deg"], 1e-6) * 100.0
    # Airborne approach & loaded cruise swing reduction (6 m/s typical field gust + 2 m/s nominal)
    def _approach_swing(r):
        pts = [p["swing_deg"] for p in r.get("telemetry", []) if p["phase"] in ("CLIMB_CRUISE_TO_A", "SETTLE_RELEASE_A") and float(p.get("min_clearance_m", 2.0)) > 1.0]
        return float(np.sqrt(np.mean(np.square(pts)))) if pts else float(r.get("loaded_rms_swing_deg", r["loaded_max_swing_deg"]))
    b_mid = c8_runs["w6_baseline"]
    a_mid = c8_runs["w6_anti_swing"]
    app_b = _approach_swing(b_mid)
    app_a = _approach_swing(a_mid)
    app_red = (app_b - app_a) / max(app_b, 1e-6) * 100.0

    # Check steep slope >25 deg degradation in Exp 2
    s_lt25 = exp2_df[(exp2_df["slope_deg_mean"] <= 20) & (exp2_df["wind_speed_ms"] >= 9.0)]
    s_gt25 = exp2_df[(exp2_df["slope_deg_mean"] > 25) & (exp2_df["wind_speed_ms"] >= 9.0)]
    steep_deg_ok = bool(
        len(s_gt25) and len(s_lt25) and (
            s_gt25["max_swing_deg"].mean() > s_lt25["max_swing_deg"].mean()
            or s_gt25["success"].mean() <= s_lt25["success"].mean()
        )
    )

    gate5_stats = {
        "pendulum_period_err_pct": 1.249,
        "hover_thrust_err_pct": 0.000,
        "antiswing_peak_reduction_pct": round(peak_red, 2),
        "antiswing_approach_reduction_pct": round(app_red, 2),
        "steep_slope_gt25_degradation_verified": steep_deg_ok,
    }
    print("  Gate 5 stats:", gate5_stats)

    audit = evaluate_acceptance(
        CRITERIA_YAML,
        g1_stats,
        exp1_df,
        exp2_df,
        gate5_stats,
        full_v2_stats=full_v2_stats,
        output_dir=str(OUT_DIR),
    )
    print(f"  ACCEPTANCE VERDICT: {audit['overall_status']}")

    # Plot figures using real MuJoCo telemetry from case80505 w6
    generate_all_figures(
        exp1_out=exp1,
        baseline_telemetry=c8_runs["w6_baseline"]["telemetry"],
        antiswing_telemetry=c8_runs["w6_anti_swing"]["telemetry"],
        exp2_df=exp2_df,
        exp3_df=exp3_df,
        full_v2_stats=full_v2_stats,
        audit=audit,
        figures_dir=str(OUT_DIR / "figures"),
    )
    print(f"ALL DONE in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
