"""Comprehensive unit & 20-site integration tests for zhushan_env.ai_pad_selector (v2.1)."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from zhushan_env import ai_pad_selector
from zhushan_env.ai_pad_selector import (
    DEFAULT_ROAD_HIST_DIR,
    DEFAULT_SCENES_DIR,
    recommend_pads,
)


def _get_scenes_dir() -> Path:
    env_root = os.environ.get("ZHUSHAN_SIM_ROOT")
    if env_root:
        return Path(env_root) / "zhushan_env" / "scenes_20"
    return DEFAULT_SCENES_DIR


def _get_road_hist_dir() -> Path:
    env_root = os.environ.get("ZHUSHAN_SIM_ROOT")
    if env_root:
        return Path(env_root) / "outputs" / "ai_pad_road_hist"
    return DEFAULT_ROAD_HIST_DIR


def _discover_site_ids(scenes_dir: Path) -> List[str]:
    mp = scenes_dir / "manifest_20sites.json"
    if mp.is_file():
        raw = json.loads(mp.read_text(encoding="utf-8"))
        sites = raw["sites"] if isinstance(raw, dict) and "sites" in raw else raw
        ids = [str(s["site_id"]) for s in sites if isinstance(s, dict) and "site_id" in s]
        if ids:
            return ids
    return sorted(
        p.name for p in scenes_dir.iterdir() if p.is_dir() and (p / "scene_meta.json").is_file()
    )


def _assert_no_numpy_types(obj: Any, path: str = "root") -> None:
    if isinstance(obj, (np.generic, np.ndarray)):
        raise AssertionError(f"Found numpy type {type(obj).__name__} at {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-str dict key {k!r} at {path}"
            _assert_no_numpy_types(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_numpy_types(v, f"{path}[{i}]")
    else:
        assert isinstance(obj, (int, float, bool, str, type(None))), (
            f"Unexpected type {type(obj).__name__} at {path}"
        )


def _validate_result_schema(
    tc: unittest.TestCase,
    res: Dict[str, Any],
    expected_site: str,
    expected_mode: str,
    expected_k: int,
) -> None:
    _assert_no_numpy_types(res)
    serialized = json.dumps(res, ensure_ascii=False)
    tc.assertIsInstance(serialized, str)
    tc.assertGreater(len(serialized), 100)

    required_top = {
        "site_id",
        "mode",
        "default_pad_A",
        "default_pad_B",
        "bounds",
        "roads_local",
        "hist_yards",
        "hist_loading_spots",
        "candidates",
        "heatmap",
        "compute_ms",
        "summary_zh",
    }
    tc.assertTrue(required_top.issubset(res.keys()), f"Missing keys: {required_top - set(res.keys())}")
    tc.assertEqual(res["site_id"], expected_site)
    tc.assertEqual(res["mode"], expected_mode)
    tc.assertEqual(len(res["default_pad_A"]), 3)
    tc.assertEqual(len(res["default_pad_B"]), 3)
    tc.assertIsInstance(res["roads_local"], list)
    tc.assertIsInstance(res["hist_yards"], list)
    tc.assertIsInstance(res["hist_loading_spots"], list)
    tc.assertIsInstance(res["compute_ms"], float)
    tc.assertGreaterEqual(res["compute_ms"], 0.0)
    tc.assertTrue(isinstance(res["summary_zh"], str) and len(res["summary_zh"]) >= 15)
    tc.assertIn("距路", res["summary_zh"])

    b = res["bounds"]
    for bk in ("x_min", "x_max", "y_min", "y_max"):
        tc.assertIn(bk, b)
    x_min, x_max, y_min, y_max = b["x_min"], b["x_max"], b["y_min"], b["y_max"]
    tc.assertLess(x_min, x_max)
    tc.assertLess(y_min, y_max)

    cands = res["candidates"]
    tc.assertEqual(len(cands), expected_k)

    req_cand = {
        "rank",
        "pad_a_xy",
        "pad_a_z",
        "pad_b_xy",
        "pad_b_z",
        "distance_m",
        "dz_m",
        "slope_a_deg",
        "slope_b_deg",
        "flatness_a_m",
        "flatness_b_m",
        "canopy_clearance_a_m",
        "canopy_clearance_b_m",
        "road_dist_m",
        "hard_road_dist_m",
        "yard_dist_m",
        "nearest_yard_sorties",
        "near_road_ok",
        "near_yard_ok",
        "is_hist_yard_anchored",
        "road_vec_xy",
        "tags",
        "score",
        "subscores",
        "reason_zh",
        "warnings",
        "pad_a_slope_ok",
        "pad_clearance_ok",
        "in_bounds",
    }
    req_sub = {"slope", "flatness", "canopy", "economy", "signal", "road", "history"}

    for idx, c in enumerate(cands, start=1):
        tc.assertTrue(req_cand.issubset(c.keys()), f"Candidate {idx} missing keys: {req_cand - set(c.keys())}")
        tc.assertEqual(c["rank"], idx)
        if idx > 1:
            tc.assertLessEqual(
                c["score"],
                cands[idx - 2]["score"] + 1e-9,
                f"Candidates not sorted descending by score at rank {idx}",
            )
        ax, ay = c["pad_a_xy"]
        bx, by = c["pad_b_xy"]
        tc.assertTrue(x_min <= ax <= x_max, f"pad_a x={ax} out of [{x_min},{x_max}]")
        tc.assertTrue(y_min <= ay <= y_max, f"pad_a y={ay} out of [{y_min},{y_max}]")
        tc.assertTrue(x_min <= bx <= x_max, f"pad_b x={bx} out of [{x_min},{x_max}]")
        tc.assertTrue(y_min <= by <= y_max, f"pad_b y={by} out of [{y_min},{y_max}]")
        tc.assertAlmostEqual(c["distance_m"], math.hypot(bx - ax, by - ay), delta=0.1)
        tc.assertGreaterEqual(c["score"], 0.0)
        tc.assertLessEqual(c["score"], 100.0)
        tc.assertEqual(set(c["subscores"].keys()), req_sub)
        for sk, sv in c["subscores"].items():
            tc.assertGreaterEqual(sv, 0.0, f"subscore {sk}={sv} < 0")
            tc.assertLessEqual(sv, 100.0, f"subscore {sk}={sv} > 100")

        # Road & history fields type validation
        if c["road_dist_m"] is not None:
            tc.assertIsInstance(c["road_dist_m"], float)
            tc.assertGreaterEqual(c["road_dist_m"], 0.0)
        if c["hard_road_dist_m"] is not None:
            tc.assertIsInstance(c["hard_road_dist_m"], float)
            tc.assertGreaterEqual(c["hard_road_dist_m"], 0.0)
        if c["yard_dist_m"] is not None:
            tc.assertIsInstance(c["yard_dist_m"], float)
            tc.assertGreaterEqual(c["yard_dist_m"], 0.0)
        tc.assertIsInstance(c["nearest_yard_sorties"], int)
        tc.assertGreaterEqual(c["nearest_yard_sorties"], 0)
        tc.assertIsInstance(c["near_road_ok"], bool)
        tc.assertIsInstance(c["near_yard_ok"], bool)
        tc.assertIsInstance(c["is_hist_yard_anchored"], bool)
        if c["road_vec_xy"] is not None:
            tc.assertIsInstance(c["road_vec_xy"], list)
            tc.assertEqual(len(c["road_vec_xy"]), 2)
            for v in c["road_vec_xy"]:
                tc.assertIsInstance(v, float)
                tc.assertTrue(math.isfinite(v))
        tc.assertIsInstance(c["tags"], list)
        tc.assertLessEqual(len(c["tags"]), 3)
        for t in c["tags"]:
            tc.assertIsInstance(t, str)
            tc.assertGreater(len(t), 0)

        tc.assertIsInstance(c["pad_a_slope_ok"], bool)
        tc.assertIsInstance(c["pad_clearance_ok"], bool)
        tc.assertIsInstance(c["in_bounds"], bool)
        tc.assertIsInstance(c["warnings"], list)
        tc.assertTrue(isinstance(c["reason_zh"], str) and len(c["reason_zh"]) >= 6)

    # Heatmap checks
    hm = res["heatmap"]
    tc.assertEqual(hm["target"], "pad_a")
    tc.assertEqual(hm["nx"], 64)
    tc.assertEqual(hm["ny"], 64)
    tc.assertEqual(hm["x_min"], x_min)
    tc.assertEqual(hm["x_max"], x_max)
    tc.assertEqual(hm["y_min"], y_min)
    tc.assertEqual(hm["y_max"], y_max)
    vals = hm["values"]
    tc.assertEqual(len(vals), 4096)
    for v in vals:
        tc.assertTrue(v == -1.0 or (0.0 <= v <= 100.0), f"Invalid heatmap value: {v}")

    if (x_max - x_min) / 128.0 < 12.0 or (y_max - y_min) / 128.0 < 12.0:
        tc.assertEqual(vals[0], -1.0, "Corner cell within 12m edge margin should be -1.0")
        tc.assertEqual(vals[63 * 64 + 63], -1.0, "Top-right corner cell within edge margin should be -1.0")

    top_c = cands[0]
    if top_c["in_bounds"] and top_c["slope_a_deg"] < 44.0:
        ax0, ay0 = top_c["pad_a_xy"]
        ci = min(63, max(0, int((ax0 - x_min) / (x_max - x_min) * 64.0)))
        cj = min(63, max(0, int((ay0 - y_min) / (y_max - y_min) * 64.0)))
        hm_at_top = vals[cj * 64 + ci]
        tc.assertGreaterEqual(
            hm_at_top, 0.0, f"Heatmap at top candidate ({ax0:.1f},{ay0:.1f}) cell ({ci},{cj}) was {hm_at_top}"
        )


class TestAIPadSelector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenes_dir = _get_scenes_dir()
        cls.road_hist_dir = _get_road_hist_dir()
        cls.site_ids = _discover_site_ids(cls.scenes_dir)
        assert len(cls.site_ids) == 20, (
            f"Expected 20 scenes in {cls.scenes_dir}, found {len(cls.site_ids)}"
        )

    def test_01_fast_clean_import(self) -> None:
        """ai_pad_selector.py imports standalone in <1s and only imports stdlib + numpy."""
        mod_path = Path(ai_pad_selector.__file__).resolve()
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        for forbidden in ("mujoco", "rasterio", "site_library", "scipy", "pandas", "fastapi", "zhushan_env"):
            self.assertNotIn(forbidden, imported_roots, f"Forbidden top-level import: {forbidden}")

        code = (
            "import importlib.util, sys, time; "
            "t0 = time.perf_counter(); "
            f"spec = importlib.util.spec_from_file_location('ai_pad_selector_standalone', {str(mod_path)!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(mod); "
            "dt = time.perf_counter() - t0; "
            "banned = [k for k in ('mujoco', 'rasterio', 'site_library', 'zhushan_env.site_library') if k in sys.modules]; "
            "print(f'{dt:.4f}|{banned}')"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=os.environ.copy(),
        )
        line = proc.stdout.strip().splitlines()[-1]
        dt_str, banned_str = line.split("|", 1)
        self.assertLess(float(dt_str), 1.0, f"Import took {dt_str}s >= 1.0s")
        self.assertEqual(banned_str, "[]", f"Forbidden modules imported: {banned_str}")

    def test_02_road_and_history_score_curves(self) -> None:
        """Verify piecewise road and history scoring curves satisfy contract checkpoints."""
        # Road curve checkpoints
        d_pts = np.array([0.0, 0.5, 1.5, 4.0, 10.0, 22.0, 30.0, 40.0, 60.0, 100.0, 200.0])
        s_rd = ai_pad_selector._score_road_arr(d_pts)
        self.assertTrue(65.0 <= s_rd[0] <= 75.0)
        self.assertTrue(65.0 <= s_rd[1] <= 75.0)
        self.assertGreaterEqual(s_rd[2], 85.0)   # 1.5m >= 85
        self.assertGreaterEqual(s_rd[3], 95.0)   # 4m ~ 100
        self.assertAlmostEqual(s_rd[4], 100.0, delta=0.5)  # 10m == 100
        self.assertGreaterEqual(s_rd[5], 93.0)   # 22m ~ 100
        self.assertGreaterEqual(s_rd[6], 85.0)   # 30m >= 85
        self.assertTrue(48.0 <= s_rd[7] <= 62.0)  # 40m ~ 55
        self.assertTrue(18.0 <= s_rd[8] <= 32.0)  # 60m ~ 25
        self.assertLessEqual(s_rd[9], 8.0)       # 100m <= 8
        self.assertLessEqual(s_rd[10], 5.0)      # 200m <= 5

        # History curve checkpoints (high-heat cluster n=100 at origin)
        xs = np.array([0.0, 25.0, 50.0, 80.0, 190.0])
        ys = np.zeros_like(xs)
        s_hy = ai_pad_selector._score_history_points_arr(xs, ys, [(0.0, 0.0, 100)])
        self.assertGreaterEqual(s_hy[0], 98.0)
        self.assertGreaterEqual(s_hy[1], 97.0)
        self.assertTrue(72.0 <= s_hy[2] <= 84.0)  # 50m ~ 78
        self.assertTrue(52.0 <= s_hy[3] <= 64.0)  # 80m ~ 58
        self.assertLessEqual(s_hy[4], 20.0)       # >180m <= 20

        # Empty yards -> neutral 50.0
        s_empty = ai_pad_selector._score_history_points_arr(xs, ys, [])
        self.assertTrue(np.allclose(s_empty, 50.0))

    def test_03_all_20_sites_auto_mode_and_hard_metrics(self) -> None:
        """All 20 real scenes: schema, cold/warm <2.5s, 20/20 adaptive road limit, median road <=15m, slope <=18 deg, heatmap top-5% road aligned."""
        ai_pad_selector._SCENE_CACHE.clear()
        ai_pad_selector._ROAD_HIST_CACHE.clear()

        rows = []
        top1_road_dists: List[float] = []
        top1_slopes: List[float] = []
        hm_top5_medians: List[float] = []
        hm_all_medians: List[float] = []

        for sid in self.site_ids:
            r_cold = recommend_pads(
                sid, mode="auto", top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
            )
            r_warm = recommend_pads(
                sid, mode="auto", top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
            )
            _validate_result_schema(self, r_warm, sid, "auto", 5)
            self.assertLess(r_cold["compute_ms"], 2500.0, f"{sid} cold exceeded 2.5s: {r_cold['compute_ms']}ms")
            self.assertLess(r_warm["compute_ms"], 2500.0, f"{sid} warm exceeded 2.5s: {r_warm['compute_ms']}ms")

            # Verify roads_local populated for all 20 real scenes
            self.assertGreater(len(r_warm["roads_local"]), 0, f"{sid} expected non-empty roads_local")

            def_b = r_warm["default_pad_B"][:2]
            cands = r_warm["candidates"]
            for c in cands:
                self.assertAlmostEqual(c["pad_b_xy"][0], def_b[0], delta=1e-6)
                self.assertAlmostEqual(c["pad_b_xy"][1], def_b[1], delta=1e-6)
                self.assertTrue(c["in_bounds"], f"{sid} rank {c['rank']} out of 12m margin")

            # NMS spatial separation >= 30m
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    da = math.hypot(
                        cands[i]["pad_a_xy"][0] - cands[j]["pad_a_xy"][0],
                        cands[i]["pad_a_xy"][1] - cands[j]["pad_a_xy"][1],
                    )
                    self.assertGreaterEqual(da, 30.0, f"{sid} NMS violation: {da:.1f}m < 30m")

            # Load ground-truth road/hist cache for hard assertions
            rh_json = json.loads((self.road_hist_dir / f"{sid}.json").read_text(encoding="utf-8"))
            def_a_rd = float(rh_json["default_padA_road_dist_m"])
            adaptive_limit = max(28.0, def_a_rd * 1.25 + 3.0)

            top1 = cands[0]
            self.assertIsNotNone(top1["road_dist_m"], f"{sid} Top-1 road_dist_m unexpectedly None")
            self.assertIsNotNone(top1["road_vec_xy"], f"{sid} Top-1 road_vec_xy unexpectedly None")
            self.assertIn("距真实道路", top1["reason_zh"])
            self.assertLessEqual(
                top1["road_dist_m"],
                adaptive_limit,
                f"{sid} Top-1 road_dist_m={top1['road_dist_m']}m > adaptive limit {adaptive_limit:.1f}m (defaultA={def_a_rd}m)",
            )
            self.assertLessEqual(
                top1["slope_a_deg"],
                24.0,
                f"{sid} Top-1 slope_a_deg={top1['slope_a_deg']}° > 24° cliff guard",
            )
            if top1["slope_a_deg"] > 18.0:
                self.assertTrue(
                    any("坡度" in w for w in top1["warnings"]),
                    f"{sid} slope {top1['slope_a_deg']}° > 18° must emit slope warning",
                )

            # Heatmap top-5% alignment with real road grid
            hm = r_warm["heatmap"]
            vals = np.array(hm["values"], dtype=np.float64).reshape(64, 64)
            xs_h = hm["x_min"] + (np.arange(64) + 0.5) / 64.0 * (hm["x_max"] - hm["x_min"])
            ys_h = hm["y_min"] + (np.arange(64) + 0.5) / 64.0 * (hm["y_max"] - hm["y_min"])
            hx, hy = np.meshgrid(xs_h, ys_h)
            with np.load(self.road_hist_dir / f"{sid}.npz") as npz:
                d_any = npz["d_any_grid"].astype(np.float64)
            hm_rd = ai_pad_selector._bilinear_array(
                d_any, hx, hy, hm["x_min"], hm["x_max"], hm["y_min"], hm["y_max"]
            )
            vmask = vals >= 0.0
            p95 = float(np.percentile(vals[vmask], 95))
            top5_mask = vmask & (vals >= p95)
            hm5_med = float(np.median(hm_rd[top5_mask]))
            all_med = float(np.median(hm_rd[vmask]))
            self.assertLess(
                hm5_med,
                all_med * 0.55,
                f"{sid} heatmap top-5% road median {hm5_med:.1f}m not much closer than full map {all_med:.1f}m",
            )

            # Verify heatmap cell right on default B is masked (-1.0) when dist < 20m
            bx, by = def_b
            bi = min(63, max(0, int((bx - hm["x_min"]) / (hm["x_max"] - hm["x_min"]) * 64.0)))
            bj = min(63, max(0, int((by - hm["y_min"]) / (hm["y_max"] - hm["y_min"]) * 64.0)))
            cx_b = hm["x_min"] + (bi + 0.5) / 64.0 * (hm["x_max"] - hm["x_min"])
            cy_b = hm["y_min"] + (bj + 0.5) / 64.0 * (hm["y_max"] - hm["y_min"])
            if math.hypot(cx_b - bx, cy_b - by) < 20.0:
                self.assertEqual(hm["values"][bj * 64 + bi], -1.0)

            top1_road_dists.append(float(top1["road_dist_m"]))
            top1_slopes.append(float(top1["slope_a_deg"]))
            hm_top5_medians.append(hm5_med)
            hm_all_medians.append(all_med)
            rows.append(
                (
                    sid,
                    r_cold["compute_ms"],
                    r_warm["compute_ms"],
                    def_a_rd,
                    top1["road_dist_m"],
                    top1["slope_a_deg"],
                    top1["yard_dist_m"],
                    top1["score"],
                    hm5_med,
                )
            )

        med_rd = float(np.median(top1_road_dists))
        med_slp = float(np.median(top1_slopes))
        med_hm5 = float(np.median(hm_top5_medians))
        mean_hm5 = float(np.mean(hm_top5_medians))

        print("\n=== v2.1 20-Site Timing & Road/Slope Summary (mode='auto') ===")
        print(f"{'site_id':<14} {'cold':>6} {'warm':>6} {'defA_r':>6} {'v2_rd':>6} {'slpA':>6} {'yrd_d':>6} {'score':>6} {'hm5_r':>6}")
        for r in rows:
            yd_s = f"{r[6]:5.1f}m" if r[6] is not None else "  None"
            print(f"{r[0]:<14} {r[1]:5.1f}  {r[2]:5.1f}  {r[3]:5.1f}m {r[4]:5.1f}m {r[5]:5.1f}° {yd_s} {r[7]:6.1f} {r[8]:5.1f}m")
        print(
            f"Aggregate: median road_dist={med_rd:.2f}m (<=15m), median slope={med_slp:.2f}° (<=18°), "
            f"heatmap top5% road median={med_hm5:.2f}m / mean={mean_hm5:.2f}m (<25m)"
        )

        self.assertLessEqual(med_rd, 15.0, f"20-site median Top-1 road_dist_m={med_rd:.2f}m > 15m")
        self.assertLessEqual(med_slp, 18.0, f"20-site median Top-1 slope_a_deg={med_slp:.2f}° > 18°")
        self.assertLess(med_hm5, 25.0, f"20-site heatmap top-5% median road dist {med_hm5:.2f}m >= 25m")
        self.assertLess(mean_hm5, 25.0, f"20-site heatmap top-5% mean road dist {mean_hm5:.2f}m >= 25m")

    def test_04_special_no_history_site_A0058_S0141(self) -> None:
        """Site A0058_S0141 has n_hist_base_points=0; must score history=50 and annotate honestly."""
        res = recommend_pads(
            "A0058_S0141", mode="auto", top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
        )
        _validate_result_schema(self, res, "A0058_S0141", "auto", 5)
        self.assertEqual(res["hist_yards"], [])
        top1 = res["candidates"][0]
        self.assertEqual(top1["subscores"]["history"], 50.0)
        self.assertIsNone(top1["yard_dist_m"])
        self.assertEqual(top1["nearest_yard_sorties"], 0)
        self.assertFalse(top1["near_yard_ok"])
        self.assertFalse(top1["is_hist_yard_anchored"])
        self.assertTrue(
            any("无实测起降样本" in w for w in top1["warnings"])
            or any("无实测起降样本" in t for t in top1["tags"])
        )
        self.assertIn("无实测起降样本", top1["reason_zh"])

    def test_05_all_four_modes(self) -> None:
        """Cover auto, fix_b, fix_a (default & custom off-road A), and joint modes."""
        sid = "A0055_S0021"

        # 1) fix_b with explicit pad_b_xy
        custom_b = [145.5, 35.25]
        res_fb = recommend_pads(
            sid, mode="fix_b", pad_b_xy=custom_b, top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
        )
        _validate_result_schema(self, res_fb, sid, "fix_b", 5)
        self.assertLess(res_fb["compute_ms"], 2500.0)
        for c in res_fb["candidates"]:
            self.assertAlmostEqual(c["pad_b_xy"][0], custom_b[0], delta=1e-6)
            self.assertAlmostEqual(c["pad_b_xy"][1], custom_b[1], delta=1e-6)

        # 2) fix_a with custom off-road A: preserves exact A, returns real road_dist_m and off-road warning
        custom_a = [250.0, 120.0]
        res_fa = recommend_pads(
            sid, mode="fix_a", pad_a_xy=custom_a, top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
        )
        _validate_result_schema(self, res_fa, sid, "fix_a", 5)
        self.assertLess(res_fa["compute_ms"], 2500.0)
        for c in res_fa["candidates"]:
            self.assertAlmostEqual(c["pad_a_xy"][0], custom_a[0], delta=1e-6)
            self.assertAlmostEqual(c["pad_a_xy"][1], custom_a[1], delta=1e-6)
            self.assertIsNotNone(c["road_dist_m"])
            if c["road_dist_m"] > 35.0:
                self.assertFalse(c["near_road_ok"])
                self.assertTrue(any("距真实道路" in w for w in c["warnings"]))
        for i in range(len(res_fa["candidates"])):
            for j in range(i + 1, len(res_fa["candidates"])):
                db = math.hypot(
                    res_fa["candidates"][i]["pad_b_xy"][0] - res_fa["candidates"][j]["pad_b_xy"][0],
                    res_fa["candidates"][i]["pad_b_xy"][1] - res_fa["candidates"][j]["pad_b_xy"][1],
                )
                self.assertGreaterEqual(db, 30.0)

        # 3) fix_a with default Pad A
        res_fa_def = recommend_pads(
            sid, mode="fix_a", top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
        )
        _validate_result_schema(self, res_fa_def, sid, "fix_a", 5)
        def_a = res_fa_def["default_pad_A"][:2]
        for c in res_fa_def["candidates"]:
            self.assertAlmostEqual(c["pad_a_xy"][0], def_a[0], delta=1e-6)
            self.assertAlmostEqual(c["pad_a_xy"][1], def_a[1], delta=1e-6)

        # 4) joint mode
        res_j = recommend_pads(
            sid, mode="joint", top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
        )
        _validate_result_schema(self, res_j, sid, "joint", 5)
        self.assertLess(res_j["compute_ms"], 2500.0)
        jc = res_j["candidates"]
        self.assertIn("b_road_dist_m", jc[0])
        self.assertIn("b_loading_dist_m", jc[0])
        self.assertTrue(jc[0]["near_road_ok"], "Joint Top-1 Pad A should be near real road")
        for i in range(len(jc)):
            for j in range(i + 1, len(jc)):
                da = math.hypot(jc[i]["pad_a_xy"][0] - jc[j]["pad_a_xy"][0], jc[i]["pad_a_xy"][1] - jc[j]["pad_a_xy"][1])
                db = math.hypot(jc[i]["pad_b_xy"][0] - jc[j]["pad_b_xy"][0], jc[i]["pad_b_xy"][1] - jc[j]["pad_b_xy"][1])
                self.assertGreaterEqual(max(da, db), 30.0)

    def test_06_all_six_prefers(self) -> None:
        """Cover all 6 prefers: balanced, flat, economy, signal, road, history."""
        # A0060_S0030 has road and high-sortie historical yard separated, clearly separating road vs history
        sid = "A0060_S0030"
        results = {}
        for pref in ("balanced", "flat", "economy", "signal", "road", "history"):
            res = recommend_pads(
                sid,
                mode="auto",
                constraints={"prefer": pref, "payload_kg": 80.0},
                top_k=5,
                scenes_dir=self.scenes_dir,
                road_hist_dir=self.road_hist_dir,
            )
            _validate_result_schema(self, res, sid, "auto", 5)
            self.assertLess(res["compute_ms"], 2500.0)
            results[pref] = res

        road_top = results["road"]["candidates"][0]
        hist_top = results["history"]["candidates"][0]
        self.assertLessEqual(road_top["road_dist_m"], 25.0)
        self.assertGreaterEqual(road_top["subscores"]["road"], 85.0)
        self.assertLessEqual(hist_top["yard_dist_m"], 45.0)
        self.assertGreaterEqual(hist_top["subscores"]["history"], 80.0)
        self.assertTrue(hist_top["is_hist_yard_anchored"])

        # Also test prefer weights contract invariants
        self.assertGreaterEqual(ai_pad_selector._PREFER_WEIGHTS["road"]["road"], 0.40)
        self.assertGreaterEqual(ai_pad_selector._PREFER_WEIGHTS["history"]["history"], 0.38)
        for p, w in ai_pad_selector._PREFER_WEIGHTS.items():
            self.assertAlmostEqual(sum(w.values()), 1.0, delta=1e-6, msg=f"Weights for {p} do not sum to 1")

    def test_07_determinism_and_topk_extremes(self) -> None:
        """Identical inputs give deterministic output; top_k=1 and top_k=10 work properly."""
        sid = "A0009_S0026"
        r1 = recommend_pads(sid, mode="auto", top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir)
        r2 = recommend_pads(sid, mode="auto", top_k=5, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir)
        r1.pop("compute_ms")
        r2.pop("compute_ms")
        self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))

        r_k1 = recommend_pads(sid, mode="auto", top_k=1, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir)
        _validate_result_schema(self, r_k1, sid, "auto", 1)

        r_k10 = recommend_pads(sid, mode="auto", top_k=10, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir)
        _validate_result_schema(self, r_k10, sid, "auto", 10)
        for i in range(10):
            for j in range(i + 1, 10):
                da = math.hypot(
                    r_k10["candidates"][i]["pad_a_xy"][0] - r_k10["candidates"][j]["pad_a_xy"][0],
                    r_k10["candidates"][i]["pad_a_xy"][1] - r_k10["candidates"][j]["pad_a_xy"][1],
                )
                self.assertGreaterEqual(da, 30.0)

    def test_08_soft_relaxation_with_warnings(self) -> None:
        """Ultra-tight constraints on steep site A0023_S0006 must soft-relax and emit Chinese warnings."""
        res = recommend_pads(
            "A0023_S0006",
            mode="auto",
            constraints={"max_slope_deg": 3.0, "min_dist_m": 100.0, "max_dist_m": 130.0},
            top_k=5,
            scenes_dir=self.scenes_dir,
            road_hist_dir=self.road_hist_dir,
        )
        _validate_result_schema(self, res, "A0023_S0006", "auto", 5)
        any_warn = any(len(c["warnings"]) > 0 for c in res["candidates"])
        self.assertTrue(any_warn, "Expected soft-relaxation warnings under extreme steep-site constraints")

    def test_09_missing_road_hist_graceful_degradation(self) -> None:
        """Missing road/history cache degrades gracefully with road_dist_m=None and Chinese warning."""
        with tempfile.TemporaryDirectory() as empty_rh:
            res = recommend_pads(
                "A0055_S0021",
                mode="auto",
                top_k=5,
                scenes_dir=self.scenes_dir,
                road_hist_dir=empty_rh,
            )
            _validate_result_schema(self, res, "A0055_S0021", "auto", 5)
            self.assertEqual(res["roads_local"], [])
            self.assertEqual(res["hist_yards"], [])
            self.assertEqual(res["hist_loading_spots"], [])
            for c in res["candidates"]:
                self.assertIsNone(c["road_dist_m"])
                self.assertIsNone(c["hard_road_dist_m"])
                self.assertIsNone(c["road_vec_xy"])
                self.assertFalse(c["near_road_ok"])
                self.assertEqual(c["subscores"]["road"], 50.0)
                self.assertEqual(c["subscores"]["history"], 50.0)
                self.assertTrue(any("道路矢量缓存缺失" in w for w in c["warnings"]))

    def test_10_partial_constraints_and_error_defense(self) -> None:
        """Partial constraints succeed; illegal inputs raise clear ValueError."""
        sid = "A0009_S0026"
        for partial in (
            {},
            {"max_slope_deg": 12.0},
            {"max_road_dist_m": 25.0},
            {"prefer": "road"},
            {"prefer": "history"},
            {"min_dist_m": 90, "extra_ignored": 1},
        ):
            res = recommend_pads(
                sid, constraints=partial, top_k=3, scenes_dir=self.scenes_dir, road_hist_dir=self.road_hist_dir
            )
            _validate_result_schema(self, res, sid, "auto", 3)

        for bad_sid in ("NON_EXISTENT_9999", "", "../etc/passwd", 123):
            with self.assertRaises(ValueError):
                recommend_pads(bad_sid, scenes_dir=self.scenes_dir)  # type: ignore[arg-type]

        for bad_mode in ("unknown", "AUTO", "", 42):
            with self.assertRaises(ValueError):
                recommend_pads(sid, mode=bad_mode, scenes_dir=self.scenes_dir)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            recommend_pads(sid, mode="fix_b", pad_b_xy=[9999.0, 0.0], scenes_dir=self.scenes_dir)
        with self.assertRaises(ValueError):
            recommend_pads(sid, mode="fix_a", pad_a_xy=[0.0, -9999.0], scenes_dir=self.scenes_dir)
        with self.assertRaises(ValueError):
            recommend_pads(sid, mode="fix_a", pad_a_xy=[float("nan"), 0.0], scenes_dir=self.scenes_dir)
        with self.assertRaises(ValueError):
            recommend_pads(sid, mode="fix_a", pad_a_xy=[1.0, 2.0, 3.0], scenes_dir=self.scenes_dir)
        with self.assertRaises(ValueError):
            recommend_pads(sid, mode="fix_a", pad_a_xy="0,0", scenes_dir=self.scenes_dir)  # type: ignore[arg-type]

        for bad_c in (
            "not-a-dict",
            [1, 2],
            {"max_slope_deg": "steep"},
            {"max_slope_deg": True},
            {"max_slope_deg": float("inf")},
            {"max_slope_deg": -5.0},
            {"max_road_dist_m": -10.0},
            {"max_road_dist_m": "near"},
            {"min_dist_m": 350.0, "max_dist_m": 150.0},
            {"payload_kg": -10.0},
            {"prefer": "fastest"},
        ):
            with self.assertRaises(ValueError):
                recommend_pads(sid, constraints=bad_c, scenes_dir=self.scenes_dir)  # type: ignore[arg-type]

        for bad_k in (0, -2, 11, True, 3.5, "5"):
            with self.assertRaises(ValueError):
                recommend_pads(sid, top_k=bad_k, scenes_dir=self.scenes_dir)  # type: ignore[arg-type]

    def test_11_synthetic_missing_chm_and_corrupt_grid(self) -> None:
        """Works on synthetic scene without CHM/road cache and manifest lookup; rejects NaN z_grid."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "SYNTH_01"
            sdir.mkdir()
            ny, nx = 61, 81
            xs = np.linspace(-100.0, 300.0, nx)
            ys = np.linspace(-150.0, 150.0, ny)
            xx, yy = np.meshgrid(xs, ys)
            z = 0.25 * (xx + 100.0) + 15.0 * np.exp(-((xx - 40.0) ** 2 + (yy - 20.0) ** 2) / 1200.0)
            np.save(sdir / "z_grid.npy", z.astype(np.float32))
            meta = {
                "site_id": "SYNTH_01",
                "x_min": -100.0,
                "x_max": 300.0,
                "y_min": -150.0,
                "y_max": 150.0,
                "dx": 5.0,
                "dy": 5.0,
                "z_origin": 600.0,
                "pad_A": [0.0, 0.0, float(z[30, 20])],
                "pad_B": [200.0, 0.0, float(z[30, 60])],
            }
            (sdir / "scene_meta.json").write_text(json.dumps(meta), encoding="utf-8")

            res = recommend_pads("SYNTH_01", mode="auto", top_k=5, scenes_dir=root, road_hist_dir=root / "no_rh")
            _validate_result_schema(self, res, "SYNTH_01", "auto", 5)
            self.assertIsNone(res["candidates"][0]["road_dist_m"])

            m_root = root / "manifest_only"
            m_root.mkdir()
            (m_root / "manifest_20sites.json").write_text(
                json.dumps({"sites": [{"site_id": "ALIAS_01", "scene_dir": str(sdir)}]}),
                encoding="utf-8",
            )
            res_alias = recommend_pads("ALIAS_01", mode="auto", top_k=3, scenes_dir=m_root, road_hist_dir=root / "no_rh")
            _validate_result_schema(self, res_alias, "ALIAS_01", "auto", 3)

            bad_dir = root / "BAD_NAN"
            bad_dir.mkdir()
            z_bad = z.astype(np.float32)
            z_bad[10, 10] = np.nan
            np.save(bad_dir / "z_grid.npy", z_bad)
            (bad_dir / "scene_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                recommend_pads("BAD_NAN", scenes_dir=root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
