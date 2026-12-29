#!/usr/bin/env python3
"""Comprehensive unit, concurrency, security, and live E2E tests for AI Pad endpoints in fpv_game_server.py.

Run inside isolated sandbox on gpu016:
  cd /data/ai_pad_sandboxes/v2_w2 && \
  ZHUSHAN_SIM_ROOT=/data/ai_pad_sandboxes/v2_w2 \
  PYTHONPATH=/data/ai_pad_sandboxes/v2_w2 \
  /data/bamboo_mujoco_sim/.venv/bin/python -B -m zhushan_env.test_ai_pad_server
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import websockets
from fastapi.testclient import TestClient

from zhushan_env import fpv_game_server as srv

TOKEN_RE = re.compile(r"^dyn_[0-9a-f]{16}$")
TEST_SITE = "A0058_S0019"
TEST_PORT = int(os.environ.get("W2_TEST_PORT", "18822"))


def _make_mock_recommend_pads(call_log: List[Dict[str, Any]]):
    def _mock_recommend_pads(
        site_id: str,
        mode: str = "auto",
        pad_a_xy=None,
        pad_b_xy=None,
        constraints=None,
        top_k: int = 5,
        scenes_dir=None,
    ) -> Dict[str, Any]:
        call_log.append({
            "site_id": site_id,
            "mode": mode,
            "pad_a_xy": pad_a_xy,
            "pad_b_xy": pad_b_xy,
            "constraints": constraints,
            "top_k": top_k,
            "scenes_dir": str(scenes_dir) if scenes_dir is not None else None,
        })
        if constraints and constraints.get("_force_value_error"):
            raise ValueError("测试触发的约束非法异常")
        meta = json.loads((Path(scenes_dir) / site_id / "scene_meta.json").read_text(encoding="utf-8"))
        pa = [float(v) for v in meta["pad_A"]]
        pb = [float(v) for v in meta["pad_B"]]
        cand_a = [round(pa[0] + 25.0, 2), round(pa[1] - 18.0, 2)]
        cand_b = [round(pb[0], 2), round(pb[1], 2)]
        return {
            "site_id": site_id,
            "mode": mode,
            "default_pad_A": pa,
            "default_pad_B": pb,
            "bounds": {
                "x_min": float(meta["x_min"]),
                "x_max": float(meta["x_max"]),
                "y_min": float(meta["y_min"]),
                "y_max": float(meta["y_max"]),
            },
            "candidates": [
                {
                    "rank": 1,
                    "pad_a_xy": cand_a,
                    "pad_a_z": pa[2],
                    "pad_b_xy": cand_b,
                    "pad_b_z": pb[2],
                    "distance_m": round(math.hypot(cand_b[0] - cand_a[0], cand_b[1] - cand_a[1]), 1),
                    "dz_m": round(pb[2] - pa[2], 1),
                    "slope_a_deg": 7.5,
                    "slope_b_deg": 11.2,
                    "flatness_a_m": 0.8,
                    "flatness_b_m": 1.3,
                    "canopy_clearance_a_m": 5.0,
                    "canopy_clearance_b_m": 2.4,
                    "score": 89.2,
                    "subscores": {
                        "slope": 91.0,
                        "flatness": 86.0,
                        "canopy": 84.0,
                        "economy": 90.0,
                        "signal": 80.0,
                    },
                    "reason_zh": "模拟测试推荐起降坪：坡度平缓且走廊开阔",
                    "warnings": [],
                    "pad_a_slope_ok": True,
                    "pad_clearance_ok": True,
                    "in_bounds": True,
                }
            ][:top_k],
            "heatmap": {
                "target": "pad_a",
                "nx": 64,
                "ny": 64,
                "x_min": float(meta["x_min"]),
                "x_max": float(meta["x_max"]),
                "y_min": float(meta["y_min"]),
                "y_max": float(meta["y_max"]),
                "values": [50.0] * (64 * 64),
            },
            "compute_ms": 12.3,
            "summary_zh": "测试桩推荐完成",
        }

    return _mock_recommend_pads


def _get_base_meta(site_id: str) -> Dict[str, Any]:
    return json.loads((srv.SCENES_DIR / site_id / "scene_meta.json").read_text(encoding="utf-8"))


def test_env_paths_and_regression(client: TestClient) -> Dict[str, Any]:
    print("[1/7] Testing SIM_ROOT derivation & baseline route regression...")
    env_sim_root = os.environ.get("ZHUSHAN_SIM_ROOT")
    if env_sim_root:
        assert srv.SIM_ROOT == Path(env_sim_root).resolve(), f"SIM_ROOT mismatch: {srv.SIM_ROOT}"
        assert srv.AI_DYNAMIC_SCENES_DIR == Path(env_sim_root).resolve() / "outputs" / "ai_dynamic_scenes"
        assert str(srv.SIM_ROOT) in sys.path

    r_root = client.get("/")
    assert r_root.status_code == 200, f"GET / failed: {r_root.status_code}"
    assert "html" in r_root.headers.get("content-type", "").lower()

    r_leg = client.get("/legacy")
    assert r_leg.status_code == 200, f"GET /legacy failed: {r_leg.status_code}"

    # /ai and /ai-pads: 200 if fpv_game_ai.html exists in sandbox, else clean 404
    has_ai_html = (srv.STATIC_DIR / "fpv_game_ai.html").is_file()
    for p in ("/ai", "/ai-pads"):
        r_ai = client.get(p)
        if has_ai_html:
            assert r_ai.status_code == 200, f"GET {p} expected 200, got {r_ai.status_code}"
        else:
            assert r_ai.status_code == 404, f"GET {p} expected 404 without HTML, got {r_ai.status_code}"

    r_sites = client.get("/api/sites")
    assert r_sites.status_code == 200
    sites = r_sites.json()["sites"]
    assert len(sites) >= 20
    assert any(s["site_id"] == TEST_SITE for s in sites)

    r_s3d = client.get(f"/api/site/{TEST_SITE}/scene3d")
    assert r_s3d.status_code == 200
    s3d = r_s3d.json()
    assert s3d["site_id"] == TEST_SITE
    assert "scene_token" not in s3d
    for extra_k in ("roads_local", "hist_yards", "hist_loading_spots"):
        assert extra_k not in s3d, f"Classic /api/site/scene3d must not include {extra_k}"
    assert len(s3d["z_grid"]) == s3d["nx"] * s3d["ny"]
    assert len(s3d["chm_grid"]) == s3d["nx"] * s3d["ny"]
    assert len(s3d["profile"]["s"]) == 80
    assert len(s3d["plants"]) > 0
    base_s3d = srv.build_scene3d(TEST_SITE)
    assert base_s3d["site_id"] == TEST_SITE
    for extra_k in ("roads_local", "hist_yards", "hist_loading_spots"):
        assert extra_k not in base_s3d, f"build_scene3d must not include {extra_k}"

    r_tex = client.get(f"/api/site/{TEST_SITE}/texture.jpg")
    assert r_tex.status_code == 200
    assert r_tex.headers.get("content-type", "").startswith("image/jpeg")
    assert len(r_tex.content) > 1000

    print(f"  OK: regression passed (has_ai_html={has_ai_html}, sites={len(sites)}, plants={len(s3d['plants'])})")
    return {"has_ai_html": has_ai_html, "n_sites": len(sites), "base_plants": len(s3d["plants"])}


def test_load_road_hist_meta() -> Dict[str, Any]:
    print("[2/7] Testing _load_road_hist_meta (real files, validation, mtime invalidation, <=64 cache cap)...")
    real_meta = srv._load_road_hist_meta(TEST_SITE)
    assert set(real_meta.keys()) == {
        "roads_local",
        "hist_yards",
        "hist_loading_spots",
        "default_padA_road_dist_m",
    }
    assert isinstance(real_meta["roads_local"], list) and len(real_meta["roads_local"]) > 0
    for rd in real_meta["roads_local"]:
        pts = rd.get("points")
        assert isinstance(pts, list) and len(pts) >= 3, f"Invalid road points: {rd}"
    assert isinstance(real_meta["hist_yards"], list)
    assert isinstance(real_meta["hist_loading_spots"], list)
    assert real_meta["default_padA_road_dist_m"] is None or (
        isinstance(real_meta["default_padA_road_dist_m"], float)
        and math.isfinite(real_meta["default_padA_road_dist_m"])
    )

    # Edge-case site with 0 historical ground takeoff points still returns valid schema
    edge_meta = srv._load_road_hist_meta("A0058_S0141")
    assert isinstance(edge_meta["roads_local"], list)
    assert isinstance(edge_meta["hist_yards"], list)
    assert isinstance(edge_meta["hist_loading_spots"], list)

    # Missing file -> clean empty default
    missing_meta = srv._load_road_hist_meta("NONEXISTENT_SITE_999")
    assert missing_meta == {
        "roads_local": [],
        "hist_yards": [],
        "hist_loading_spots": [],
        "default_padA_road_dist_m": None,
    }

    # Path traversal & unsafe characters rejected without touching filesystem
    for bad_sid in ("../etc/passwd", "A0058/S0019", "A0058\\S0019", "A0058..S0019", "", "A0058 S0019"):
        bad_res = srv._load_road_hist_meta(bad_sid)
        assert bad_res == {
            "roads_local": [],
            "hist_yards": [],
            "hist_loading_spots": [],
            "default_padA_road_dist_m": None,
        }, f"Unsafe site_id {bad_sid!r} did not return empty default"

    # Mtime invalidation, corrupt JSON resilience, and <=64 cache cap using isolated temp SIM_ROOT
    orig_sim_root = srv.SIM_ROOT
    with srv._ROAD_HIST_CACHE_LOCK:
        orig_cache = dict(srv._ROAD_HIST_CACHE)
        srv._ROAD_HIST_CACHE.clear()
    tmp_root = Path(tempfile.mkdtemp(prefix="w2_road_hist_test_"))
    try:
        rh_dir = tmp_root / "outputs" / "ai_pad_road_hist"
        rh_dir.mkdir(parents=True, exist_ok=True)
        srv.SIM_ROOT = tmp_root

        # Corrupt JSON -> empty default
        (rh_dir / "CORRUPT_01.json").write_text("{broken json", encoding="utf-8")
        assert srv._load_road_hist_meta("CORRUPT_01")["roads_local"] == []

        # Mtime update test
        p_mut = rh_dir / "MUT_01.json"
        p_mut.write_text(
            json.dumps({
                "roads_local": [{"class": 2, "class_name": "硬化路", "points": [[0, 0], [5, 0], [5, 5], [0, 0]]}],
                "hist_yards": [],
                "hist_loading_spots": [],
                "default_padA_road_dist_m": 6.5,
            }),
            encoding="utf-8",
        )
        m1 = srv._load_road_hist_meta("MUT_01")
        assert len(m1["roads_local"]) == 1 and m1["default_padA_road_dist_m"] == 6.5

        p_mut.write_text(
            json.dumps({
                "roads_local": [
                    {"class": 2, "class_name": "硬化路", "points": [[0, 0], [5, 0], [5, 5], [0, 0]]},
                    {"class": 1, "class_name": "土路/机耕道", "points": [[1, 1], [6, 1], [6, 6], [1, 1]]},
                ],
                "hist_yards": [{"x": 1.0, "y": 2.0, "n": 5}],
                "hist_loading_spots": [],
                "default_padA_road_dist_m": 4.2,
            }),
            encoding="utf-8",
        )
        st = p_mut.stat()
        os.utime(p_mut, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        m2 = srv._load_road_hist_meta("MUT_01")
        assert len(m2["roads_local"]) == 2 and len(m2["hist_yards"]) == 1
        assert m2["default_padA_road_dist_m"] == 4.2

        # Cache cap <= 64
        for idx in range(72):
            sid = f"CAP_{idx:03d}"
            (rh_dir / f"{sid}.json").write_text(
                json.dumps({"roads_local": [], "hist_yards": [], "hist_loading_spots": [], "default_padA_road_dist_m": float(idx)}),
                encoding="utf-8",
            )
            res = srv._load_road_hist_meta(sid)
            assert res["default_padA_road_dist_m"] == float(idx)
        with srv._ROAD_HIST_CACHE_LOCK:
            cache_len = len(srv._ROAD_HIST_CACHE)
        assert cache_len <= 64, f"_ROAD_HIST_CACHE exceeded cap: {cache_len}"
    finally:
        srv.SIM_ROOT = orig_sim_root
        with srv._ROAD_HIST_CACHE_LOCK:
            srv._ROAD_HIST_CACHE.clear()
            srv._ROAD_HIST_CACHE.update(orig_cache)
        shutil.rmtree(tmp_root, ignore_errors=True)

    print(
        f"  OK: _load_road_hist_meta passed (real roads={len(real_meta['roads_local'])}, "
        f"yards={len(real_meta['hist_yards'])}, default_road_dist={real_meta['default_padA_road_dist_m']})"
    )
    return {
        "real_roads_count": len(real_meta["roads_local"]),
        "real_hist_yards_count": len(real_meta["hist_yards"]),
        "real_hist_loading_count": len(real_meta["hist_loading_spots"]),
        "default_padA_road_dist_m": real_meta["default_padA_road_dist_m"],
    }


def _make_mock_v2_recommend_pads(call_log: List[Dict[str, Any]]):
    base_mock = _make_mock_recommend_pads(call_log)

    def _mock_v2(
        site_id: str,
        mode: str = "auto",
        pad_a_xy=None,
        pad_b_xy=None,
        constraints=None,
        top_k: int = 5,
        scenes_dir=None,
    ) -> Dict[str, Any]:
        res = base_mock(
            site_id=site_id,
            mode=mode,
            pad_a_xy=pad_a_xy,
            pad_b_xy=pad_b_xy,
            constraints=constraints,
            top_k=top_k,
            scenes_dir=scenes_dir,
        )
        res["candidates"][0].update({
            "road_dist_m": 8.4,
            "hard_road_dist_m": 12.1,
            "yard_dist_m": 14.5,
            "nearest_yard_sorties": 18,
            "near_road_ok": True,
            "near_yard_ok": True,
            "is_hist_yard_anchored": True,
            "road_vec_xy": [6.2, -5.7],
            "tags": ["临路可通车", "硬化路沿线", "历史堆放坪旁"],
        })
        res["candidates"][0]["subscores"].update({"road": 96.5, "history": 92.0})
        res["roads_local"] = [
            {
                "class": 2,
                "class_name": "硬化路",
                "points": [[0.0, 0.0], [18.0, 4.0], [32.0, 12.0], [0.0, 0.0]],
            }
        ]
        res["hist_yards"] = [
            {
                "x": 12.5,
                "y": -8.0,
                "z_local": 4.2,
                "n": 18,
                "slope_deg": 9.5,
                "flatness_m": 0.6,
                "d_any_road_m": 6.0,
                "d_hard_road_m": 6.0,
            }
        ]
        res["hist_loading_spots"] = [
            {
                "x": 140.0,
                "y": 15.0,
                "z_local": 32.0,
                "n": 7,
                "slope_deg": 14.0,
                "flatness_m": 1.1,
                "d_any_road_m": 85.0,
                "d_hard_road_m": 110.0,
            }
        ]
        return res

    return _mock_v2


def test_health_and_recommend_pads_api(client: TestClient) -> Dict[str, Any]:
    print("[3/7] Testing /api/health & POST /api/ai/recommend_pads (real v1 + v1 mock + v2 passthrough mock + 503)...")
    orig_get_fn = srv._get_recommend_pads_fn
    orig_cached_fn = srv._RECOMMEND_PADS_FN
    call_log: List[Dict[str, Any]] = []
    v2_call_log: List[Dict[str, Any]] = []
    mock_fn = _make_mock_recommend_pads(call_log)
    mock_v2_fn = _make_mock_v2_recommend_pads(v2_call_log)
    real_v1_checked = False

    try:
        # Case 0: Real selector installed in sandbox (v1 compatible) -> must return 200 with list defaults
        if orig_get_fn() is not None:
            r_real = client.post(
                "/api/ai/recommend_pads",
                json={
                    "site_id": TEST_SITE,
                    "mode": "auto",
                    "constraints": {"max_slope_deg": 18.0, "prefer": "balanced"},
                    "top_k": 3,
                },
            )
            assert r_real.status_code == 200, f"Real selector recommend_pads failed: {r_real.status_code} {r_real.text}"
            real_rec = r_real.json()
            assert real_rec["site_id"] == TEST_SITE
            assert len(real_rec["candidates"]) >= 1
            assert isinstance(real_rec.get("roads_local"), list)
            assert isinstance(real_rec.get("hist_yards"), list)
            assert isinstance(real_rec.get("hist_loading_spots"), list)
            real_v1_checked = True

        # Case A: v1-shape mock (no roads_local/hist_yards in selector output) -> defaults to [] cleanly
        srv._RECOMMEND_PADS_FN = mock_fn
        srv._get_recommend_pads_fn = lambda: mock_fn

        r_h = client.get("/api/health")
        assert r_h.status_code == 200
        h = r_h.json()
        assert h["ok"] is True
        assert h["version"] == "2.6"
        assert h["ai_pad_selector"] is True
        assert h["n_sites"] >= 20

        r_rec = client.post(
            "/api/ai/recommend_pads",
            json={
                "site_id": TEST_SITE,
                "mode": "auto",
                "pad_a_xy": None,
                "pad_b_xy": [120.0, 5.0],
                "constraints": {"max_slope_deg": 18.0, "min_dist_m": 80.0, "prefer": "balanced"},
                "top_k": 5,
            },
        )
        assert r_rec.status_code == 200, f"recommend_pads failed: {r_rec.status_code} {r_rec.text}"
        rec = r_rec.json()
        assert rec["site_id"] == TEST_SITE
        assert rec["mode"] == "auto"
        assert len(rec["candidates"]) >= 1
        assert len(rec["heatmap"]["values"]) == 64 * 64
        assert rec["roads_local"] == []
        assert rec["hist_yards"] == []
        assert rec["hist_loading_spots"] == []
        assert len(call_log) == 1
        assert call_log[0]["scenes_dir"] == str(srv.SCENES_DIR)

        # Case A2: v2-shape mock -> verifies passthrough of roads_local/hist_yards/hist_loading_spots,
        # prefer="road"|"history", and constraints.max_road_dist_m
        srv._RECOMMEND_PADS_FN = mock_v2_fn
        srv._get_recommend_pads_fn = lambda: mock_v2_fn

        r_v2_road = client.post(
            "/api/ai/recommend_pads",
            json={
                "site_id": TEST_SITE,
                "mode": "auto",
                "constraints": {"max_slope_deg": 18.0, "max_road_dist_m": 28.0, "prefer": "road"},
                "top_k": 5,
            },
        )
        assert r_v2_road.status_code == 200, f"v2 road recommend failed: {r_v2_road.status_code} {r_v2_road.text}"
        rec_v2 = r_v2_road.json()
        assert len(rec_v2["roads_local"]) == 1
        assert rec_v2["roads_local"][0]["class"] == 2
        assert len(rec_v2["roads_local"][0]["points"]) == 4
        assert len(rec_v2["hist_yards"]) == 1
        assert rec_v2["hist_yards"][0]["n"] == 18
        assert len(rec_v2["hist_loading_spots"]) == 1
        assert rec_v2["candidates"][0]["road_dist_m"] == 8.4
        assert rec_v2["candidates"][0]["subscores"]["road"] == 96.5
        assert v2_call_log[-1]["constraints"]["prefer"] == "road"
        assert v2_call_log[-1]["constraints"]["max_road_dist_m"] == 28.0

        r_v2_hist = client.post(
            "/api/ai/recommend_pads",
            json={
                "site_id": TEST_SITE,
                "mode": "auto",
                "constraints": {"max_road_dist_m": 40.0, "prefer": "history"},
                "top_k": 3,
            },
        )
        assert r_v2_hist.status_code == 200
        assert v2_call_log[-1]["constraints"]["prefer"] == "history"
        assert v2_call_log[-1]["constraints"]["max_road_dist_m"] == 40.0

        # Restore v1 mock for ValueError / bad payload checks
        srv._RECOMMEND_PADS_FN = mock_fn
        srv._get_recommend_pads_fn = lambda: mock_fn

        # ValueError from recommend_pads -> 400
        r_ve = client.post(
            "/api/ai/recommend_pads",
            json={"site_id": TEST_SITE, "constraints": {"_force_value_error": True}},
        )
        assert r_ve.status_code == 400
        assert "detail" in r_ve.json()

        # Validation failures -> 400
        for bad_payload in (
            {"site_id": "../../etc/passwd"},
            {"site_id": TEST_SITE, "mode": "hack"},
            {"site_id": TEST_SITE, "top_k": 0},
            {"site_id": TEST_SITE, "top_k": 11},
            {"site_id": TEST_SITE, "top_k": True},
            {"site_id": TEST_SITE, "pad_a_xy": ["nan", 0]},
            {"site_id": TEST_SITE, "pad_b_xy": ["inf", 0]},
            {"site_id": TEST_SITE, "pad_a_xy": [10.0]},
            {"site_id": TEST_SITE, "constraints": "not_a_dict"},
            {"site_id": TEST_SITE, "constraints": {"prefer": "invalid_mode"}},
            {"site_id": TEST_SITE, "constraints": {"max_road_dist_m": True}},
            {"site_id": TEST_SITE, "constraints": {"max_road_dist_m": -5.0}},
            {"site_id": TEST_SITE, "constraints": {"max_road_dist_m": "nan"}},
            {"site_id": TEST_SITE, "constraints": {"max_road_dist_m": "bad"}},
        ):
            r_bad = client.post("/api/ai/recommend_pads", json=bad_payload)
            assert r_bad.status_code == 400, f"Expected 400 for {bad_payload}, got {r_bad.status_code}"

        # Case B: selector missing -> 503 clean JSON + health reports ai_pad_selector=False
        srv._RECOMMEND_PADS_FN = None
        srv._get_recommend_pads_fn = lambda: None
        r_h2 = client.get("/api/health")
        assert r_h2.status_code == 200
        assert r_h2.json()["ai_pad_selector"] is False

        r_503 = client.post("/api/ai/recommend_pads", json={"site_id": TEST_SITE})
        assert r_503.status_code == 503
        assert "detail" in r_503.json()
    finally:
        srv._get_recommend_pads_fn = orig_get_fn
        srv._RECOMMEND_PADS_FN = orig_cached_fn

    print(
        f"  OK: /api/health & /api/ai/recommend_pads passed "
        f"(real_v1={real_v1_checked}, v1_mock={len(call_log)}, v2_mock={len(v2_call_log)})"
    )
    return {
        "real_v1_checked": real_v1_checked,
        "recommend_calls": len(call_log),
        "v2_mock_calls": len(v2_call_log),
    }


def test_prepare_scene_and_scene3d(client: TestClient) -> Dict[str, Any]:
    print("[4/7] Testing real POST /api/ai/prepare_scene & GET /api/ai/scene3d/{token} (with road/hist meta)...")
    base_meta = _get_base_meta(TEST_SITE)
    base_a = [float(v) for v in base_meta["pad_A"]]
    base_b = [float(v) for v in base_meta["pad_B"]]
    custom_a = [round(base_a[0] + 25.0, 2), round(base_a[1] - 18.0, 2)]

    # Clear cached scene3d for clean assertion later
    orig_base_s3d = srv.build_scene3d(TEST_SITE)

    t0 = time.perf_counter()
    r_prep = client.post(
        "/api/ai/prepare_scene",
        json={
            "site_id": TEST_SITE,
            "pad_a_xy": custom_a,
            "pad_b_xy": None,
            "scene_dir": "/etc/evil_ignored",  # Must be ignored!
        },
    )
    build_ms = (time.perf_counter() - t0) * 1000.0
    assert r_prep.status_code == 200, f"prepare_scene failed: {r_prep.status_code} {r_prep.text}"
    prep = r_prep.json()

    assert prep["ok"] is True
    token = prep["scene_token"]
    assert TOKEN_RE.match(token), f"Invalid token: {token}"
    assert prep["base_site_id"] == TEST_SITE
    assert prep["texture_url"] == f"/api/site/{TEST_SITE}/texture.jpg"

    scene_dir = Path(prep["scene_dir"]).resolve()
    expected_parent = srv.AI_DYNAMIC_SCENES_DIR.resolve()
    assert scene_dir.parent == expected_parent, f"scene_dir outside sandbox: {scene_dir} vs {expected_parent}"
    assert scene_dir.is_dir()
    assert (scene_dir / ".done").is_file()

    # Check scene_meta.json path fields all point inside scene_dir (no .tmp_ paths!) and exist
    dyn_meta = json.loads((scene_dir / "scene_meta.json").read_text(encoding="utf-8"))
    for k in ("z_grid_path", "hfield_png_path", "hfield_bin_path", "texture_path", "terrain_xml_path"):
        pv = Path(dyn_meta[k])
        assert ".tmp_" not in str(pv), f"{k} still references tmp dir: {pv}"
        assert pv.parent.resolve() == scene_dir, f"{k} not under scene_dir: {pv}"
        assert pv.exists(), f"{k} target missing: {pv}"

    # Verify terrain.xml contains no tmp paths
    xml_txt = (scene_dir / "terrain.xml").read_text(encoding="utf-8")
    assert ".tmp_" not in xml_txt

    # Verify all present extra symlinks were created
    base_dir = srv.SCENES_DIR / TEST_SITE
    linked_files = []
    for fname in (
        "chm_grid.npy",
        "chm_grid_1m.npy",
        "bamboo_mask_1m.npy",
        "bamboo_plants.npy",
        "bamboo_chm_plants.npy",
        "radar_offset_3m.npy",
        "radar_weight_3m.npy",
        "cop30_z_grid.npy",
    ):
        if (base_dir / fname).exists():
            assert (scene_dir / fname).exists(), f"Missing symlinked asset {fname} in {scene_dir}"
            linked_files.append(fname)

    # Check road/history metadata on prepare_scene top-level response
    assert isinstance(prep.get("roads_local"), list) and len(prep["roads_local"]) > 0
    assert all(isinstance(r.get("points"), list) and len(r["points"]) >= 3 for r in prep["roads_local"])
    assert isinstance(prep.get("hist_yards"), list)
    assert isinstance(prep.get("hist_loading_spots"), list)

    # Check scene3d payload
    s3d = prep["scene3d"]
    assert s3d["site_id"] == TEST_SITE
    assert s3d["base_site_id"] == TEST_SITE
    assert s3d["scene_token"] == token
    assert s3d["texture_url"] == f"/api/site/{TEST_SITE}/texture.jpg"
    assert abs(s3d["pad_A"][0] - custom_a[0]) < 0.05
    assert abs(s3d["pad_A"][1] - custom_a[1]) < 0.05
    assert abs(s3d["pad_B"][0] - base_b[0]) < 0.05
    assert abs(s3d["pad_B"][1] - base_b[1]) < 0.05
    assert len(s3d["plants"]) > 0
    assert max(s3d["chm_grid"]) > 0.0
    assert len(s3d["profile"]["s"]) == 80
    assert isinstance(s3d.get("roads_local"), list) and len(s3d["roads_local"]) == len(prep["roads_local"])
    assert isinstance(s3d.get("hist_yards"), list) and s3d["hist_yards"] == prep["hist_yards"]
    assert isinstance(s3d.get("hist_loading_spots"), list) and s3d["hist_loading_spots"] == prep["hist_loading_spots"]

    # Verify default scene3d cache and classic HTTP route were NOT polluted
    after_base_s3d = srv.build_scene3d(TEST_SITE)
    assert after_base_s3d["pad_A"] == orig_base_s3d["pad_A"]
    assert "scene_token" not in after_base_s3d
    for extra_k in ("roads_local", "hist_yards", "hist_loading_spots"):
        assert extra_k not in after_base_s3d, f"Default scene3d cache polluted with {extra_k}"
    r_classic = client.get(f"/api/site/{TEST_SITE}/scene3d")
    assert r_classic.status_code == 200
    classic_json = r_classic.json()
    for extra_k in ("roads_local", "hist_yards", "hist_loading_spots"):
        assert extra_k not in classic_json, f"Classic /api/site/scene3d polluted with {extra_k}"

    # GET /api/ai/scene3d/{token} hits cache on second call and includes road/hist fields
    t1 = time.perf_counter()
    r_g1 = client.get(f"/api/ai/scene3d/{token}")
    t2 = time.perf_counter()
    r_g2 = client.get(f"/api/ai/scene3d/{token}")
    t3 = time.perf_counter()
    assert r_g1.status_code == 200 and r_g2.status_code == 200
    g1_json = r_g1.json()
    g2_json = r_g2.json()
    assert g1_json["pad_A"] == s3d["pad_A"]
    assert g2_json["pad_A"] == s3d["pad_A"]
    assert len(g1_json["roads_local"]) == len(prep["roads_local"])
    assert g1_json["hist_yards"] == prep["hist_yards"]
    assert g1_json["hist_loading_spots"] == prep["hist_loading_spots"]
    assert len(g2_json["roads_local"]) == len(prep["roads_local"])
    assert g2_json["hist_yards"] == prep["hist_yards"]
    assert g2_json["hist_loading_spots"] == prep["hist_loading_spots"]
    assert f"dyn:{token}" in srv._DYN_SCENE3D_CACHE

    # Second prepare_scene should be a fast cache hit and still include road/hist fields
    t4 = time.perf_counter()
    r_prep2 = client.post("/api/ai/prepare_scene", json={"site_id": TEST_SITE, "pad_a_xy": custom_a, "pad_b_xy": None})
    hit_ms = (time.perf_counter() - t4) * 1000.0
    assert r_prep2.status_code == 200
    prep2 = r_prep2.json()
    assert prep2["scene_token"] == token
    assert len(prep2["roads_local"]) == len(prep["roads_local"])
    assert prep2["hist_yards"] == prep["hist_yards"]

    print(
        f"  OK: dynamic scene {token} built in {build_ms:.1f}ms (cache hit {hit_ms:.1f}ms), "
        f"linked={len(linked_files)}, plants={len(s3d['plants'])}, roads={len(s3d['roads_local'])}, yards={len(s3d['hist_yards'])}"
    )
    return {
        "scene_token": token,
        "custom_a": custom_a,
        "base_b": base_b[:2],
        "build_ms": round(build_ms, 1),
        "cache_hit_ms": round(hit_ms, 1),
        "get1_ms": round((t2 - t1) * 1000.0, 1),
        "get2_ms": round((t3 - t2) * 1000.0, 1),
        "linked_files": linked_files,
        "plants_count": len(s3d["plants"]),
        "roads_count": len(s3d["roads_local"]),
        "hist_yards_count": len(s3d["hist_yards"]),
    }


def test_concurrency_and_security(client: TestClient) -> Dict[str, Any]:
    print("[5/7] Testing 8-thread concurrent prepare_dynamic_scene & security rejection...")
    base_meta = _get_base_meta(TEST_SITE)
    base_a = [float(v) for v in base_meta["pad_A"]]
    base_b = [float(v) for v in base_meta["pad_B"]]
    conc_a = (round(base_a[0] + 31.5, 2), round(base_a[1] + 22.5, 2))
    conc_b = (round(base_b[0], 2), round(base_b[1], 2))

    # Remove existing dir for this exact coordinate pair so all 8 threads race on cold build
    tok_key = f"{TEST_SITE}|{conc_a[0]:.2f}|{conc_a[1]:.2f}|{conc_b[0]:.2f}|{conc_b[1]:.2f}"
    expected_tok = "dyn_" + hashlib.sha256(tok_key.encode("utf-8")).hexdigest()[:16]
    target_dir = srv.AI_DYNAMIC_SCENES_DIR / expected_tok
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)

    barrier = threading.Barrier(8)

    def _worker_call(_idx: int) -> Dict[str, Any]:
        barrier.wait(timeout=10.0)
        res = srv.prepare_dynamic_scene(TEST_SITE, conc_a, conc_b)
        # Immediately verify readable scene_meta.json and terrain.xml (no half-written files!)
        sdir = Path(res["scene_dir"])
        meta = json.loads((sdir / "scene_meta.json").read_text(encoding="utf-8"))
        assert Path(meta["terrain_xml_path"]).is_file()
        assert (sdir / ".done").is_file()
        return res

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_worker_call, i) for i in range(8)]
        results = [f.result(timeout=60.0) for f in futs]
    conc_ms = (time.perf_counter() - t0) * 1000.0

    tokens = {r["scene_token"] for r in results}
    assert tokens == {expected_tok}, f"Concurrent token mismatch: {tokens}"
    leftover_tmps = [p.name for p in srv.AI_DYNAMIC_SCENES_DIR.iterdir() if p.name.startswith(f".tmp_{expected_tok}")]
    assert not leftover_tmps, f"Leftover temp dirs found: {leftover_tmps}"

    # Security & boundary rejection checks
    x_min, x_max = float(base_meta["x_min"]), float(base_meta["x_max"])
    sec_cases_400 = [
        {"site_id": "../../etc/passwd", "pad_a_xy": [0.0, 0.0], "pad_b_xy": [50.0, 0.0]},
        {"site_id": "NONEXISTENT_SITE", "pad_a_xy": [0.0, 0.0], "pad_b_xy": [50.0, 0.0]},
        {"site_id": TEST_SITE, "pad_a_xy": ["nan", 0.0], "pad_b_xy": list(conc_b)},
        {"site_id": TEST_SITE, "pad_a_xy": ["inf", 0.0], "pad_b_xy": list(conc_b)},
        {"site_id": TEST_SITE, "pad_a_xy": [1e9, 0.0], "pad_b_xy": list(conc_b)},
        {"site_id": TEST_SITE, "pad_a_xy": [x_min + 2.0, 0.0], "pad_b_xy": list(conc_b)},  # < 12m edge margin
        {"site_id": TEST_SITE, "pad_a_xy": [x_max - 2.0, 0.0], "pad_b_xy": list(conc_b)},  # < 12m edge margin
        {"site_id": TEST_SITE, "pad_a_xy": list(conc_b), "pad_b_xy": list(conc_b)},        # dist 0 < 20m
        {"site_id": TEST_SITE, "pad_a_xy": [conc_b[0] + 5.0, conc_b[1]], "pad_b_xy": list(conc_b)},  # dist 5 < 20m
        {"site_id": TEST_SITE, "pad_a_xy": [True, 0.0], "pad_b_xy": list(conc_b)},
    ]
    for payload in sec_cases_400:
        r = client.post("/api/ai/prepare_scene", json=payload)
        assert r.status_code == 400, f"Expected 400 for {payload}, got {r.status_code}: {r.text}"

    for bad_tok in ("..%2fetc", "bad_token", "dyn_1234", "dyn_zzzzzzzzzzzzzzzz", "dyn_0000000000000000"):
        r = client.get(f"/api/ai/scene3d/{bad_tok}")
        assert r.status_code == 404, f"Expected 404 for token {bad_tok}, got {r.status_code}"

    # Verify direct function rejects path traversal token
    for bad_tok in ("../etc", "dyn_0000000000000000/../../etc", "dyn_XYZ"):
        try:
            srv._resolve_dyn_dir(bad_tok)
            raise AssertionError(f"Should have rejected {bad_tok}")
        except (ValueError, FileNotFoundError):
            pass

    print(f"  OK: 8-thread concurrent race passed in {conc_ms:.1f}ms, all {len(sec_cases_400)} bad payloads rejected")
    return {"concurrent_token": expected_tok, "concurrent_8_ms": round(conc_ms, 1), "security_cases": len(sec_cases_400)}


def _wait_server_ready(base_url: str, timeout_s: float = 25.0) -> Dict[str, Any]:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with httpx.Client(timeout=2.0) as hc:
                r = hc.get(f"{base_url}/api/health")
                if r.status_code == 200:
                    return r.json()
        except Exception as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"Uvicorn test server failed to start at {base_url}: {last_err}")


async def _ws_run_session(
    ws_url: str,
    start_msg: Dict[str, Any],
    min_frames: int,
    min_wall_s: float,
    max_wait_s: float = 45.0,
) -> Dict[str, Any]:
    statuses: List[Dict[str, Any]] = []
    session_meta: Optional[Dict[str, Any]] = None
    frames: List[Dict[str, Any]] = []

    async with websockets.connect(ws_url, open_timeout=10.0, close_timeout=5.0, max_size=4 * 1024 * 1024) as ws:
        await ws.send(json.dumps(start_msg))
        t_first_frame: Optional[float] = None
        t_start = time.monotonic()

        while time.monotonic() - t_start < max_wait_s:
            raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "status":
                statuses.append(msg)
                if msg.get("state") == "error":
                    raise RuntimeError(f"WS simulation error: {msg}")
            elif mtype == "session_meta":
                session_meta = msg
            elif mtype == "frame":
                if t_first_frame is None:
                    t_first_frame = time.monotonic()
                frames.append(msg)
                elapsed_run = time.monotonic() - t_first_frame
                if len(frames) >= min_frames and elapsed_run >= min_wall_s:
                    break

        await ws.send(json.dumps({"cmd": "stop"}))
        await asyncio.sleep(0.15)

    return {
        "session_meta": session_meta,
        "statuses": statuses,
        "n_frames": len(frames),
        "first_frame": frames[0] if frames else None,
        "last_frame": frames[-1] if frames else None,
    }


async def _ws_expect_error(ws_url: str, start_msg: Dict[str, Any]) -> Dict[str, Any]:
    async with websockets.connect(ws_url, open_timeout=10.0, close_timeout=5.0) as ws:
        await ws.send(json.dumps(start_msg))
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            raw = await asyncio.wait_for(ws.recv(), timeout=8.0)
            msg = json.loads(raw)
            if msg.get("type") == "status" and msg.get("state") == "error":
                return msg
    raise AssertionError(f"Expected WS error status for {start_msg}")


def test_live_uvicorn_e2e(prep_info: Dict[str, Any]) -> Dict[str, Any]:
    print(f"[6/7] Launching live uvicorn subprocess on 127.0.0.1:{TEST_PORT} for HTTP + WS E2E...")
    base_url = f"http://127.0.0.1:{TEST_PORT}"
    ws_url = f"ws://127.0.0.1:{TEST_PORT}/ws/sim"
    env = dict(os.environ)
    env["ZHUSHAN_SIM_ROOT"] = str(srv.SIM_ROOT)
    env["PYTHONPATH"] = str(srv.SIM_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "zhushan_env.fpv_game_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(TEST_PORT),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    summary: Dict[str, Any] = {}
    try:
        health = _wait_server_ready(base_url)
        assert health["ok"] is True
        assert "ai_pad_selector" in health
        summary["live_health"] = health

        with httpx.Client(timeout=15.0) as hc:
            assert hc.get(f"{base_url}/").status_code == 200
            if (srv.STATIC_DIR / "fpv_game_ai.html").is_file():
                assert hc.get(f"{base_url}/ai").status_code == 200
                assert hc.get(f"{base_url}/ai-pads").status_code == 200
            r_dyn = hc.get(f"{base_url}/api/ai/scene3d/{prep_info['scene_token']}")
            assert r_dyn.status_code == 200
            dyn_s3d = r_dyn.json()
            assert dyn_s3d["scene_token"] == prep_info["scene_token"]
            assert isinstance(dyn_s3d.get("roads_local"), list) and len(dyn_s3d["roads_local"]) > 0
            assert isinstance(dyn_s3d.get("hist_yards"), list)
            assert isinstance(dyn_s3d.get("hist_loading_spots"), list)
            r_cls = hc.get(f"{base_url}/api/site/{TEST_SITE}/scene3d")
            assert r_cls.status_code == 200
            assert "roads_local" not in r_cls.json()

        base_meta = _get_base_meta(TEST_SITE)
        base_a = [float(v) for v in base_meta["pad_A"]]
        base_b = [float(v) for v in base_meta["pad_B"]]
        custom_a = prep_info["custom_a"]

        # WS (a): Baseline default start (no custom coords), run ~3s
        print("  -> WS (a): Legacy baseline start (no custom coords, ~3s)...")
        res_base = asyncio.run(
            _ws_run_session(
                ws_url,
                {
                    "cmd": "start",
                    "site_id": TEST_SITE,
                    "airframe": "T100S",
                    "control_mode": "manual",
                    "wind_ms": 3.0,
                    "payload_kg": 75.0,
                    "anti_swing": True,
                },
                min_frames=20,
                min_wall_s=3.0,
            )
        )
        assert res_base["session_meta"] is not None
        assert "scene_token" not in res_base["session_meta"]
        assert abs(res_base["session_meta"]["pad_A"][0] - base_a[0]) < 0.2
        assert abs(res_base["session_meta"]["pad_A"][1] - base_a[1]) < 0.2
        assert res_base["n_frames"] >= 20
        f0_b = res_base["first_frame"]
        assert math.hypot(f0_b["uav_xyz"][0] - base_a[0], f0_b["uav_xyz"][1] - base_a[1]) < 2.5
        summary["ws_baseline"] = {
            "n_frames": res_base["n_frames"],
            "pad_A": res_base["session_meta"]["pad_A"],
            "first_uav_xyz": f0_b["uav_xyz"],
            "last_t": res_base["last_frame"]["t"],
        }

        # WS (b): Custom pad_a_xy (pad_b_xy omitted -> default B), manual mode, >= 5s & >= 35 frames
        print("  -> WS (b): Custom pad_a_xy manual flight (>=5s, >=35 frames)...")
        res_cust = asyncio.run(
            _ws_run_session(
                ws_url,
                {
                    "cmd": "start",
                    "site_id": TEST_SITE,
                    "airframe": "T100S",
                    "control_mode": "manual",
                    "wind_ms": 3.0,
                    "payload_kg": 75.0,
                    "anti_swing": True,
                    "pad_a_xy": custom_a,
                },
                min_frames=35,
                min_wall_s=5.0,
            )
        )
        sm_c = res_cust["session_meta"]
        assert sm_c is not None
        assert TOKEN_RE.match(sm_c.get("scene_token", ""))
        assert abs(sm_c["pad_A"][0] - custom_a[0]) < 0.2
        assert abs(sm_c["pad_A"][1] - custom_a[1]) < 0.2
        assert abs(sm_c["pad_B"][0] - base_b[0]) < 0.2
        assert abs(sm_c["pad_B"][1] - base_b[1]) < 0.2
        f0_c = res_cust["first_frame"]
        fl_c = res_cust["last_frame"]
        assert math.hypot(f0_c["uav_xyz"][0] - custom_a[0], f0_c["uav_xyz"][1] - custom_a[1]) < 2.5
        assert all(math.isfinite(v) for v in fl_c["uav_xyz"])
        assert res_cust["n_frames"] >= 35
        summary["ws_custom_manual"] = {
            "n_frames": res_cust["n_frames"],
            "scene_token": sm_c["scene_token"],
            "pad_A": sm_c["pad_A"],
            "pad_B": sm_c["pad_B"],
            "first_uav_xyz": f0_c["uav_xyz"],
            "last_uav_xyz": fl_c["uav_xyz"],
            "last_t": fl_c["t"],
        }

        # WS (c): Custom pad_a_xy + pad_b_xy in rl_v22 autopilot mode (>= 35 frames)
        custom_b = [round(base_b[0] - 15.0, 2), round(base_b[1] + 12.0, 2)]
        print("  -> WS (c): Custom pad_a_xy + pad_b_xy in rl_v22 autopilot (>=35 frames)...")
        res_rl = asyncio.run(
            _ws_run_session(
                ws_url,
                {
                    "cmd": "start",
                    "site_id": TEST_SITE,
                    "airframe": "T100S",
                    "control_mode": "rl_v22",
                    "wind_ms": 3.5,
                    "payload_kg": 72.0,
                    "anti_swing": True,
                    "pad_a_xy": custom_a,
                    "pad_b_xy": custom_b,
                },
                min_frames=35,
                min_wall_s=3.0,
            )
        )
        sm_r = res_rl["session_meta"]
        assert sm_r is not None
        assert TOKEN_RE.match(sm_r.get("scene_token", ""))
        assert abs(sm_r["pad_A"][0] - custom_a[0]) < 0.2
        assert abs(sm_r["pad_B"][0] - custom_b[0]) < 0.2
        f0_r = res_rl["first_frame"]
        fl_r = res_rl["last_frame"]
        assert fl_r["mode"] == "rl_v22"
        assert all(math.isfinite(v) for v in fl_r["uav_xyz"])
        assert fl_r["t"] > f0_r["t"]
        summary["ws_custom_rl_v22"] = {
            "n_frames": res_rl["n_frames"],
            "scene_token": sm_r["scene_token"],
            "pad_A": sm_r["pad_A"],
            "pad_B": sm_r["pad_B"],
            "first_phase": f0_r["phase"],
            "last_phase": fl_r["phase"],
            "first_uav_xyz": f0_r["uav_xyz"],
            "last_uav_xyz": fl_r["uav_xyz"],
            "last_t": fl_r["t"],
        }

        # WS (d): Start directly by pre-built scene_token (without pad_a_xy/pad_b_xy)
        print("  -> WS (d): Start by pre-built scene_token...")
        res_tok = asyncio.run(
            _ws_run_session(
                ws_url,
                {
                    "cmd": "start",
                    "site_id": TEST_SITE,
                    "airframe": "T100S",
                    "control_mode": "manual",
                    "scene_token": prep_info["scene_token"],
                },
                min_frames=10,
                min_wall_s=0.5,
            )
        )
        assert res_tok["session_meta"] is not None
        assert res_tok["session_meta"]["scene_token"] == prep_info["scene_token"]
        assert abs(res_tok["session_meta"]["pad_A"][0] - custom_a[0]) < 0.2
        assert abs(res_tok["session_meta"]["pad_A"][1] - custom_a[1]) < 0.2
        summary["ws_scene_token"] = {
            "n_frames": res_tok["n_frames"],
            "scene_token": res_tok["session_meta"]["scene_token"],
            "pad_A": res_tok["session_meta"]["pad_A"],
        }

        # WS (e): Invalid/malicious WS start payloads return error status cleanly
        print("  -> WS (e): Security / invalid WS start payloads...")
        for bad_ws in (
            {"cmd": "start", "site_id": "../../etc/passwd", "pad_a_xy": [0.0, 0.0]},
            {"cmd": "start", "site_id": TEST_SITE, "scene_token": "../etc"},
            {"cmd": "start", "site_id": TEST_SITE, "pad_a_xy": ["nan", 0.0]},
            {"cmd": "start", "site_id": TEST_SITE, "pad_a_xy": [99999.0, 0.0]},
        ):
            err_msg = asyncio.run(_ws_expect_error(ws_url, bad_ws))
            assert err_msg["state"] == "error" and err_msg.get("message")
        summary["ws_security_rejected"] = 4

        print(
            f"  OK: live E2E passed (baseline={res_base['n_frames']}f, "
            f"custom_manual={res_cust['n_frames']}f, custom_rl_v22={res_rl['n_frames']}f)"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    # Confirm port is released
    print(f"[7/7] Verifying port {TEST_PORT} is released...")
    time.sleep(0.2)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        assert s.connect_ex(("127.0.0.1", TEST_PORT)) != 0, f"Port {TEST_PORT} still occupied!"
    print(f"  OK: port {TEST_PORT} released cleanly.")
    return summary


def main() -> int:
    t_all = time.perf_counter()
    client = TestClient(srv.app)
    rep: Dict[str, Any] = {}
    rep["regression"] = test_env_paths_and_regression(client)
    rep["road_hist_meta"] = test_load_road_hist_meta()
    rep["recommend"] = test_health_and_recommend_pads_api(client)
    rep["prepare"] = test_prepare_scene_and_scene3d(client)
    rep["concurrency_security"] = test_concurrency_and_security(client)
    rep["live_e2e"] = test_live_uvicorn_e2e(rep["prepare"])
    rep["total_s"] = round(time.perf_counter() - t_all, 2)
    print("\nALL W2 TESTS PASSED:")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
