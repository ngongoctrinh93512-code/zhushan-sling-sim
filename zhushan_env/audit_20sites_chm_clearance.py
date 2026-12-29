#!/usr/bin/env python3
"""
Full 20-site 500 Hz MuJoCo Real Meta 1m Canopy Clearance Audit:
Compare across all 20 Zhushan sites (in parallel across 20 CPU workers on gpu016):
  1. bare_earth_mode: Standard bare-earth FABDEM clearance (canopy_aware_clearance=False)
  2. canopy_aware_mode: Upgraded Meta 1m CHM canopy-aware clearance (canopy_aware_clearance=True)
Measures exact bare-earth clearance vs real Meta 1m canopy-top clearance, canopy brush rate
(canopy_clearance < 1.0m), energy cost, end SoC, swing angle, and net profit/hour!
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, "/data/bamboo_mujoco_sim")
from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.policy_api import V5BaselinePolicy

SCENES_ROOT = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
OUT_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/meta_chm_20sites_500hz_audit.json")


def eval_one_site(scene_dir_str: str) -> dict:
    scene_dir = Path(scene_dir_str)
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    sid = meta["site_id"]
    chm_st = meta.get("chm_stats", {})

    def run_mode(canopy_aware: bool, wind_ms: float = 2.0):
        env = ZhushanSlingEnv(
            backend="mujoco",
            airframe="T100S",
            scene_dir=scene_dir,
            scene_id=sid,
            max_laps=2,
            start_soc_pct=99.0,
            wind_ms=wind_ms,
            gust_amp_ms=0.6,
            anti_swing=True,
            canopy_aware_clearance=canopy_aware,
            seed=42,
        )
        pol = V5BaselinePolicy()
        res = env.run_episode(pol, telemetry_hz=2.0)
        env.close()
        total_h = (float(res["total_flight_s"]) + 90.0) / 3600.0
        pph = float(res["cum_profit_yuan"]) / max(total_h, 1e-6)
        return {
            "success": bool(res["success"]),
            "safety_passed": bool(res["safety_passed"]),
            "n_laps": int(res["n_laps_completed"]),
            "total_payload_kg": round(float(res["total_payload_kg"]), 1),
            "total_flight_s": round(float(res["total_flight_s"]), 1),
            "total_energy_Wh": round(float(res["total_energy_Wh"]), 1),
            "end_soc_pct": round(float(res["end_soc_pct"]), 2),
            "profit_per_hour_yuan": round(pph, 2),
            "loaded_max_swing_deg": round(float(res["loaded_max_swing_deg"]), 2),
            "min_bare_clearance_m": round(float(res["min_clearance_m"]), 2),
            "min_canopy_clearance_m": round(float(res["min_canopy_clearance_m"]), 2),
            "canopy_clip": bool(float(res["min_canopy_clearance_m"]) < 0.0),
            "canopy_brush_lt2m": bool(float(res["min_canopy_clearance_m"]) < 2.0),
            "canopy_safe_ge3m": bool(float(res["min_canopy_clearance_m"]) >= 3.0),
        }

    t0 = time.time()
    bare = run_mode(canopy_aware=False, wind_ms=2.0)
    chm_on = run_mode(canopy_aware=True, wind_ms=2.0)
    return {
        "site_id": sid,
        "distance_m": round(float(meta["distance_m"]), 1),
        "dz_m": round(float(meta["dz_m"]), 1),
        "slope_deg_mean": round(float(meta["slope_deg_mean"]), 1),
        "corridor_chm_p90_m": chm_st.get("corridor_chm_p90_m", 0.0),
        "corridor_chm_max_m": chm_st.get("corridor_chm_max_m", 0.0),
        "corridor_canopy_cover_pct": chm_st.get("corridor_canopy_cover_pct", 0.0),
        "bare_earth_mode": bare,
        "canopy_aware_mode": chm_on,
        "delta_pph_yuan": round(chm_on["profit_per_hour_yuan"] - bare["profit_per_hour_yuan"], 2),
        "delta_canopy_clr_m": round(chm_on["min_canopy_clearance_m"] - bare["min_canopy_clearance_m"], 2),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    dirs = [str(p) for p in sorted(SCENES_ROOT.iterdir()) if p.is_dir() and (p / "scene_meta.json").exists()]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        for r in ex.map(eval_one_site, dirs):
            results.append(r)
            b, c = r["bare_earth_mode"], r["canopy_aware_mode"]
            print(
                f"{r['site_id']}: CHM_max={r['corridor_chm_max_m']:4.1f}m | "
                f"Bare(clr={b['min_bare_clearance_m']:4.1f}m, CANOPY_clr={b['min_canopy_clearance_m']:5.1f}m, pph={b['profit_per_hour_yuan']:5.1f}) -> "
                f"CHM_Aware(CANOPY_clr={c['min_canopy_clearance_m']:5.1f}m, pph={c['profit_per_hour_yuan']:5.1f}, d_pph={r['delta_pph_yuan']:+5.1f})",
                flush=True,
            )

    import numpy as np
    bare_clips = sum(1 for r in results if r["bare_earth_mode"]["canopy_clip"])
    bare_brush = sum(1 for r in results if r["bare_earth_mode"]["canopy_brush_lt2m"])
    chm_clips = sum(1 for r in results if r["canopy_aware_mode"]["canopy_clip"])
    chm_safe = sum(1 for r in results if r["canopy_aware_mode"]["canopy_safe_ge3m"])
    summary = {
        "n_sites": len(results),
        "elapsed_s": round(time.time() - t0, 1),
        "bare_earth_mode": {
            "mean_pph_yuan": round(float(np.mean([r["bare_earth_mode"]["profit_per_hour_yuan"] for r in results])), 2),
            "mean_min_bare_clr_m": round(float(np.mean([r["bare_earth_mode"]["min_bare_clearance_m"] for r in results])), 2),
            "mean_min_canopy_clr_m": round(float(np.mean([r["bare_earth_mode"]["min_canopy_clearance_m"] for r in results])), 2),
            "canopy_clip_sites_lt0m": bare_clips,
            "canopy_brush_sites_lt2m": bare_brush,
        },
        "canopy_aware_mode": {
            "mean_pph_yuan": round(float(np.mean([r["canopy_aware_mode"]["profit_per_hour_yuan"] for r in results])), 2),
            "mean_min_bare_clr_m": round(float(np.mean([r["canopy_aware_mode"]["min_bare_clearance_m"] for r in results])), 2),
            "mean_min_canopy_clr_m": round(float(np.mean([r["canopy_aware_mode"]["min_canopy_clearance_m"] for r in results])), 2),
            "canopy_clip_sites_lt0m": chm_clips,
            "canopy_safe_sites_ge3m": chm_safe,
            "mean_end_soc_pct": round(float(np.mean([r["canopy_aware_mode"]["end_soc_pct"] for r in results])), 2),
            "mean_max_swing_deg": round(float(np.mean([r["canopy_aware_mode"]["loaded_max_swing_deg"] for r in results])), 2),
        },
        "sites": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("AUDIT_COMPLETE:", json.dumps({k: v for k, v in summary.items() if k != "sites"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
