"""Automated test suite & latency benchmark for zhushan_env.geo_context."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from zhushan_env.geo_context import (  # noqa: E402
    query_file_context,
    query_point_context,
    save_context_bundle,
)

# Verified real points from /data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet
# 1. Pingshan bamboo sortie (site A0009_S0021): inside FABDEM_pingshan, bamboo_pingshan_10m,
#    road_dist_z17s2_x4, and pingshan_roads.geojson
PINGSHAN_PT = {
    "lat": 28.829380053685686,
    "lon": 104.00122167222116,
    "timestamp": "2026-05-23 15:00",
}

# 2. Pingshan point with vector road segments directly inside 500m radius
PINGSHAN_ROAD_PT = {
    "lat": 28.65,
    "lon": 104.12,
    "timestamp": "2026-05-10 09:00",
}

# 3. Fujian / Nanping (Wuyishan, site A0007_S0000): outside Pingshan/Chuannan rasters
NANPING_PT = {
    "lat": 27.759905356102255,
    "lon": 117.95876189117072,
    "timestamp": "2026-04-08 14:00",
}

# 4. Chuannan Cop30 fallback point (outside FABDEM_pingshan, inside Cop30_N29_E104 & bamboo_chuannan_10m)
CHUANNAN_COP30_PT = {
    "lat": 29.15,
    "lon": 104.25,
    "timestamp": "2026-06-15 10:00",
}


class TestGeoContextSDK(unittest.TestCase):
    """End-to-end verification against real Zhushan rasters, roads, and parquet sorties."""

    def test_1_pingshan_full_coverage_and_bundle(self) -> None:
        t_cold0 = time.perf_counter()
        ctx = query_point_context(
            lat=PINGSHAN_PT["lat"],
            lon=PINGSHAN_PT["lon"],
            timestamp=PINGSHAN_PT["timestamp"],
            radius_m=500.0,
            grid_step_m=10.0,
            contour_interval_m=10.0,
            include_grids=True,
            include_contours=True,
        )
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0

        # Coverage flags
        cov = ctx["coverage"]
        self.assertTrue(cov["dem_ok"], f"Expected dem_ok=True, got {cov}")
        self.assertEqual(cov["dem_source"], "FABDEM_pingshan")
        self.assertTrue(cov["bamboo_ok"], f"Expected bamboo_ok=True, got {cov}")
        self.assertTrue(cov["road_raster_ok"], f"Expected road_raster_ok=True, got {cov}")
        self.assertTrue(cov["road_vector_ok"], f"Expected road_vector_ok=True, got {cov}")
        self.assertTrue(cov["weather_ok"], f"Expected weather_ok=True, got {cov}")
        self.assertTrue(cov["history_ok"], f"Expected history_ok=True, got {cov}")

        # Query metadata
        q = ctx["query"]
        self.assertEqual(q["date"], "2026-05-23")
        self.assertEqual(q["hour"], 15)
        self.assertEqual(q["radius_m"], 500.0)

        # Point state sanity
        ps = ctx["point_state"]
        for key in (
            "elev_m",
            "slope_deg",
            "aspect_deg",
            "tpi_m",
            "road_dist_m",
            "bamboo_share_100m",
            "bamboo_share_300m",
            "bamboo_share_500m",
            "nearest_road_lon",
            "nearest_road_lat",
            "nearest_road_dist_m",
        ):
            self.assertIsNotNone(ps[key], f"point_state[{key!r}] should not be None")
        self.assertGreater(ps["elev_m"], 300.0)
        self.assertLess(ps["elev_m"], 1500.0)
        self.assertGreaterEqual(ps["slope_deg"], 0.0)
        self.assertLessEqual(ps["slope_deg"], 85.0)
        self.assertGreaterEqual(ps["aspect_deg"], 0.0)
        self.assertLess(ps["aspect_deg"], 360.0)
        self.assertGreater(ps["bamboo_share_500m"], 0.0)

        # Contours RFC 7946 validation
        cgj = ctx["contours_geojson"]
        self.assertEqual(cgj["type"], "FeatureCollection")
        feats = cgj["features"]
        self.assertGreaterEqual(len(feats), 5, f"Expected >= 5 contour lines, got {len(feats)}")
        for feat in feats:
            self.assertEqual(feat["type"], "Feature")
            self.assertEqual(feat["geometry"]["type"], "LineString")
            coords = feat["geometry"]["coordinates"]
            self.assertGreaterEqual(len(coords), 2)
            for lon_c, lat_c in coords:
                self.assertTrue(103.95 <= lon_c <= 104.05, f"Invalid WGS84 lon {lon_c}")
                self.assertTrue(28.78 <= lat_c <= 28.88, f"Invalid WGS84 lat {lat_c}")
            props = feat["properties"]
            self.assertIsInstance(props["elevation_m"], (int, float))
            self.assertIsInstance(props["is_major"], bool)
            expected_major = abs(props["elevation_m"] / 50.0 - round(props["elevation_m"] / 50.0)) < 1e-6
            self.assertEqual(props["is_major"], expected_major)

        cs = ctx["contour_summary"]
        self.assertEqual(cs["n_lines"], len(feats))
        self.assertEqual(cs["interval_m"], 10.0)
        self.assertLess(cs["elev_min_m"], cs["elev_max_m"])

        # Grids validation
        grids = ctx["grids"]
        self.assertEqual(grids["x_m"].shape, (101,))
        self.assertEqual(grids["y_m"].shape, (101,))
        for gkey in ("elev_m", "slope_deg", "aspect_deg", "bamboo_mask", "road_dist_m"):
            arr = grids[gkey]
            self.assertEqual(arr.shape, (101, 101), f"Grid {gkey} wrong shape {arr.shape}")
            self.assertEqual(arr.dtype, np.float32, f"Grid {gkey} wrong dtype {arr.dtype}")
            self.assertFalse(np.all(np.isnan(arr)), f"Grid {gkey} is all NaN")
            self.assertGreater(np.isfinite(arr).mean(), 0.99, f"Grid {gkey} has unexpected NaNs")

        # Weather validation
        wx = ctx["weather_state"]
        self.assertEqual(wx["day_diff"], 0)
        self.assertLess(wx["spatial_dist_km"], 5.0)
        self.assertIsNotNone(wx["temp_c"])
        self.assertIsNotNone(wx["rh_pct"])
        self.assertIsNotNone(wx["wind_ms"])
        self.assertIsNotNone(wx["precip_day_mm"])
        self.assertIn(wx["ground_muddy_risk"], ("low", "medium", "high"))

        # Nearby history validation
        nh = ctx["nearby_history"]
        self.assertGreater(nh["n_sorties"], 0)
        self.assertGreater(nh["n_sites"], 0)
        self.assertLess(nh["nearest_sortie_m"], 1.0)
        self.assertGreaterEqual(len(nh["top_pads"]), 1)
        self.assertLessEqual(len(nh["top_pads"]), 5)

        # Roads & candidate Pad A
        pad_a = ctx["nearest_candidate_pad_a"]
        self.assertIsNotNone(pad_a)
        self.assertIsNotNone(pad_a["elev_m"])
        self.assertEqual(ctx["roads_nearby_geojson"]["type"], "FeatureCollection")

        # Also verify clipped vector roads within 500m at PINGSHAN_ROAD_PT
        ctx_road = query_point_context(
            PINGSHAN_ROAD_PT["lat"],
            PINGSHAN_ROAD_PT["lon"],
            PINGSHAN_ROAD_PT["timestamp"],
            radius_m=500.0,
        )
        road_feats = ctx_road["roads_nearby_geojson"]["features"]
        self.assertGreaterEqual(len(road_feats), 1)
        self.assertEqual(road_feats[0]["geometry"]["type"], "LineString")
        self.assertLess(ctx_road["nearest_candidate_pad_a"]["dist_m"], 500.0)

        # Bundle export + zip export
        with tempfile.TemporaryDirectory(prefix="geo_ctx_t1_") as td:
            bdir = Path(td) / "pingshan_bundle"
            ret = save_context_bundle(ctx, bdir, make_zip=False)
            self.assertEqual(ret, bdir)
            for fname in ("context.json", "patch_grids.npz", "contours.geojson", "roads_nearby.geojson"):
                fp = bdir / fname
                self.assertTrue(fp.exists(), f"Missing bundle file {fp}")
                self.assertGreater(fp.stat().st_size, 10, f"Empty bundle file {fp}")

            meta = json.loads((bdir / "context.json").read_text(encoding="utf-8"))
            self.assertNotIn("grids", meta)
            self.assertNotIn("contours_geojson", meta)
            self.assertNotIn("roads_nearby_geojson", meta)
            self.assertEqual(meta["artifacts"]["grid_shape"], [101, 101])

            with np.load(bdir / "patch_grids.npz") as npz:
                for k in ("x_m", "y_m", "elev_m", "slope_deg", "aspect_deg", "bamboo_mask", "road_dist_m"):
                    self.assertIn(k, npz.files)
                self.assertEqual(npz["elev_m"].shape, (101, 101))

            rgj = json.loads((bdir / "roads_nearby.geojson").read_text(encoding="utf-8"))
            self.assertEqual(rgj["type"], "FeatureCollection")
            pad_feats = [
                f for f in rgj["features"]
                if (f.get("properties") or {}).get("role") == "nearest_candidate_pad_a"
            ]
            self.assertEqual(len(pad_feats), 1)
            self.assertEqual(pad_feats[0]["geometry"]["type"], "Point")

            zpath = save_context_bundle(ctx, bdir, make_zip=True)
            self.assertTrue(zpath.exists() and zpath.suffix == ".zip")
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(
                    names,
                    {"context.json", "patch_grids.npz", "contours.geojson", "roads_nearby.geojson"},
                )

        print(
            f"[TEST 1 PASS] Pingshan full coverage (cold={cold_ms:.1f} ms): "
            f"elev={ps['elev_m']}m, slope={ps['slope_deg']}deg, road={ps['road_dist_m']}m, "
            f"bamboo500={ps['bamboo_share_500m']}, contours={cs['n_lines']}, "
            f"sorties={nh['n_sorties']}, wx={wx['match_mode']}/{wx['weather_regime']}/{wx['ground_muddy_risk']}, "
            f"clipped_roads_demo={len(road_feats)}"
        )

    def test_2_fujian_nanping_graceful_fallback(self) -> None:
        ctx = query_point_context(
            lat=NANPING_PT["lat"],
            lon=NANPING_PT["lon"],
            timestamp=NANPING_PT["timestamp"],
            radius_m=500.0,
            grid_step_m=10.0,
            contour_interval_m=10.0,
            include_grids=True,
            include_contours=True,
        )
        cov = ctx["coverage"]
        self.assertFalse(cov["dem_ok"])
        self.assertEqual(cov["dem_source"], "none")
        self.assertFalse(cov["bamboo_ok"])
        self.assertFalse(cov["road_raster_ok"])
        self.assertFalse(cov["road_vector_ok"])
        self.assertTrue(cov["weather_ok"])
        self.assertTrue(cov["history_ok"])

        ps = ctx["point_state"]
        self.assertIsNotNone(ps["elev_m"])
        self.assertIsNotNone(ps["slope_deg"])
        self.assertIsNotNone(ps["road_dist_m"])
        self.assertIsNotNone(ps["bamboo_share_500m"])
        self.assertIsNone(ps["nearest_road_dist_m"])

        wx = ctx["weather_state"]
        self.assertEqual(wx["day_diff"], 0)
        self.assertLess(wx["spatial_dist_km"], 5.0)
        self.assertEqual(wx["weather_regime"], "前湿今晴")
        self.assertIn(wx["ground_muddy_risk"], ("medium", "high"))

        nh = ctx["nearby_history"]
        self.assertGreater(nh["n_sorties"], 0)

        self.assertEqual(ctx["contours_geojson"], {"type": "FeatureCollection", "features": []})
        self.assertEqual(ctx["contour_summary"]["n_lines"], 0)
        with tempfile.TemporaryDirectory(prefix="geo_ctx_t2_") as td:
            bdir = save_context_bundle(ctx, Path(td) / "nanping_bundle")
            meta = json.loads((bdir / "context.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["coverage"]["dem_ok"])
            self.assertTrue(meta["coverage"]["weather_ok"])
            self.assertTrue(meta["coverage"]["history_ok"])

        # Also check remote point completely outside all datasets + flexible timestamp types
        c_remote = query_point_context(35.0, 120.0, 1779548400)
        self.assertFalse(c_remote["coverage"]["dem_ok"])
        self.assertFalse(c_remote["coverage"]["weather_ok"])
        self.assertFalse(c_remote["coverage"]["history_ok"])

        c_small = query_point_context(
            PINGSHAN_PT["lat"],
            PINGSHAN_PT["lon"],
            datetime(2026, 5, 23, 15, 0),
            radius_m=200.0,
            include_grids=False,
            include_contours=False,
        )
        self.assertNotIn("grids", c_small)
        self.assertIsNotNone(c_small["point_state"]["bamboo_share_500m"])

        print(
            f"[TEST 2 PASS] Fujian/Nanping graceful fallback: "
            f"dem_ok={cov['dem_ok']}, wx_ok={cov['weather_ok']} ({wx['weather_regime']}, risk={wx['ground_muddy_risk']}), "
            f"hist_ok={cov['history_ok']} (n={nh['n_sorties']}), fallback elev={ps['elev_m']}m, slope={ps['slope_deg']}deg"
        )

    def test_3_batch_file_query_csv_geojson_parquet(self) -> None:
        with tempfile.TemporaryDirectory(prefix="geo_ctx_t3_") as td:
            td_path = Path(td)

            # 3A: CSV with 3 points (Pingshan + Chuannan Cop30 + Fujian/Nanping)
            csv_in = td_path / "points_3.csv"
            pd.DataFrame(
                [
                    {"id": "pingshan_01", **PINGSHAN_PT},
                    {"id": "chuannan_cop30", **CHUANNAN_COP30_PT},
                    {"id": "nanping_01", **NANPING_PT},
                ]
            ).to_csv(csv_in, index=False)

            csv_out = td_path / "out_csv"
            res_csv = query_file_context(csv_in, csv_out, radius_m=500.0, contour_interval_m=10.0, grid_step_m=10.0)
            self.assertEqual(res_csv["n_points"], 3)
            self.assertTrue((csv_out / "batch_summary.parquet").exists())
            self.assertTrue((csv_out / "batch_summary.csv").exists())
            self.assertTrue((csv_out / "manifest.json").exists())

            df_pq = pd.read_parquet(csv_out / "batch_summary.parquet")
            df_csv = pd.read_csv(csv_out / "batch_summary.csv")
            self.assertEqual(len(df_pq), 3)
            self.assertEqual(len(df_csv), 3)
            cop_row = df_pq[df_pq["id"] == "chuannan_cop30"].iloc[0]
            self.assertTrue(bool(cop_row["dem_ok"]))
            self.assertEqual(cop_row["dem_source"], "Cop30")
            self.assertTrue(bool(cop_row["bamboo_ok"]))

            for pt_info in res_csv["points"]:
                bdir = csv_out / pt_info["bundle_dir"]
                self.assertTrue((bdir / "context.json").exists())
                self.assertTrue((bdir / "contours.geojson").exists())
                self.assertTrue((bdir / "roads_nearby.geojson").exists())
                self.assertTrue((bdir / "patch_grids.npz").exists())
                gj = json.loads((bdir / "contours.geojson").read_text(encoding="utf-8"))
                self.assertEqual(gj["type"], "FeatureCollection")
                with np.load(bdir / "patch_grids.npz") as npz:
                    self.assertEqual(npz["elev_m"].shape, (101, 101))

            # 3B: GeoJSON with 2 Point features
            gj_in = td_path / "points_2.geojson"
            gj_doc = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [PINGSHAN_PT["lon"], PINGSHAN_PT["lat"]]},
                        "properties": {"id": "gj_pingshan", "timestamp": PINGSHAN_PT["timestamp"]},
                    },
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [NANPING_PT["lon"], NANPING_PT["lat"]]},
                        "properties": {"id": "gj_nanping", "date": "2026-04-08", "hour": 14},
                    },
                ],
            }
            gj_in.write_text(json.dumps(gj_doc), encoding="utf-8")

            gj_out = td_path / "out_geojson"
            res_gj = query_file_context(gj_in, gj_out, radius_m=500.0, contour_interval_m=10.0, grid_step_m=10.0)
            self.assertEqual(res_gj["n_points"], 2)
            self.assertTrue((gj_out / "batch_summary.parquet").exists())
            self.assertTrue((gj_out / "batch_summary.csv").exists())
            self.assertTrue((gj_out / "manifest.json").exists())
            df_gj = pd.read_parquet(gj_out / "batch_summary.parquet")
            self.assertEqual(len(df_gj), 2)
            for pt_info in res_gj["points"]:
                bdir = gj_out / pt_info["bundle_dir"]
                self.assertTrue((bdir / "contours.geojson").exists())
                self.assertTrue((bdir / "patch_grids.npz").exists())

            # 3C: Parquet input file
            pq_in = td_path / "points_2.parquet"
            pd.DataFrame([{"id": "pq_ps", **PINGSHAN_PT}, {"id": "pq_np", **NANPING_PT}]).to_parquet(pq_in, index=False)
            pq_out = td_path / "out_parquet"
            res_pq = query_file_context(pq_in, pq_out)
            self.assertEqual(res_pq["n_points"], 2)

        print(
            f"[TEST 3 PASS] Batch queries verified: CSV(3 pts, {res_csv['elapsed_s']*1000:.1f} ms), "
            f"GeoJSON(2 pts, {res_gj['elapsed_s']*1000:.1f} ms), Parquet(2 pts, {res_pq['elapsed_s']*1000:.1f} ms)"
        )

    def test_4_cli_single_and_batch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="geo_ctx_t4_") as td:
            td_path = Path(td)
            single_out = td_path / "cli_single"
            cmd1 = [
                sys.executable,
                "-m",
                "zhushan_env.geo_context",
                "--lat",
                str(PINGSHAN_ROAD_PT["lat"]),
                "--lon",
                str(PINGSHAN_ROAD_PT["lon"]),
                "--time",
                PINGSHAN_ROAD_PT["timestamp"],
                "--radius",
                "500",
                "--out",
                str(single_out),
            ]
            p1 = subprocess.run(cmd1, cwd=str(_REPO_ROOT), capture_output=True, text=True, check=True)
            out1 = json.loads(p1.stdout.strip().splitlines()[-1])
            self.assertEqual(out1["mode"], "point")
            self.assertTrue(out1["coverage"]["dem_ok"])
            self.assertTrue((single_out / "context.json").exists())
            self.assertTrue((single_out / "contours.geojson").exists())
            self.assertTrue((single_out / "patch_grids.npz").exists())

            csv_in = td_path / "cli_pts.csv"
            pd.DataFrame([{"id": "p1", **PINGSHAN_PT}, {"id": "p2", **NANPING_PT}]).to_csv(csv_in, index=False)
            batch_out = td_path / "cli_batch"
            cmd2 = [
                sys.executable,
                "-m",
                "zhushan_env.geo_context",
                "--input-file",
                str(csv_in),
                "--radius",
                "500",
                "--out",
                str(batch_out),
            ]
            p2 = subprocess.run(cmd2, cwd=str(_REPO_ROOT), capture_output=True, text=True, check=True)
            out2 = json.loads(p2.stdout.strip().splitlines()[-1])
            self.assertEqual(out2["mode"], "batch")
            self.assertEqual(out2["n_points"], 2)
            self.assertTrue((batch_out / "batch_summary.parquet").exists())

        print(f"[TEST 4 PASS] CLI single-point ({out1['elapsed_ms']} ms cold-proc) & batch (2 pts) verified")

    def test_5_warm_latency_benchmark(self) -> None:
        _ = query_point_context(PINGSHAN_PT["lat"], PINGSHAN_PT["lon"], PINGSHAN_PT["timestamp"])

        bench_pts = [
            (28.82938, 104.00122, "2026-05-23 15:00"),
            (28.84384, 103.78993, "2026-07-20 08:00"),
            (28.93868, 103.89843, "2026-09-02 09:00"),
            (28.85000, 104.05000, "2026-05-10 09:00"),
            (28.79500, 103.92000, "2026-04-15 11:00"),
            (28.88000, 104.02000, "2026-06-01 14:00"),
            (28.65000, 104.12000, "2026-05-10 09:00"),
            (29.15000, 104.25000, "2026-06-15 10:00"),
            (27.75991, 117.95876, "2026-04-08 14:00"),
            (28.83500, 103.98000, None),
        ]
        latencies_ms = []
        for la, lo, ts in bench_pts:
            t0 = time.perf_counter()
            res = query_point_context(la, lo, ts, radius_m=500.0, grid_step_m=10.0, contour_interval_m=10.0)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            self.assertIn("point_state", res)

        mean_ms = float(np.mean(latencies_ms))
        med_ms = float(np.median(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))
        max_ms = float(np.max(latencies_ms))
        print(
            f"[TEST 5 PASS] Warm query latency (n={len(latencies_ms)}): "
            f"mean={mean_ms:.2f} ms, median={med_ms:.2f} ms, p95={p95_ms:.2f} ms, max={max_ms:.2f} ms"
        )
        self.assertLess(mean_ms, 150.0, f"Mean warm latency {mean_ms:.2f} ms exceeds 150 ms target")
        self.assertLess(max_ms, 150.0, f"Max warm latency {max_ms:.2f} ms exceeds 150 ms target")


if __name__ == "__main__":
    unittest.main(verbosity=2)
