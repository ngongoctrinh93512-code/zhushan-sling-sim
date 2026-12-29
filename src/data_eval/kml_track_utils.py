"""KML trajectory projection to local AEQD ENU frame and CTE evaluation.

Matches src/terrain/fabdem_builder.py's exact WGS84 AEQD projection centered at
(lonA, latA) and rotated so (lonA, latA) -> (lonB, latB) aligns with +X.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyproj import CRS, Transformer


def _parse_kml_segments(kml_segments_lonlat: Any) -> List[np.ndarray]:
    """Normalize parquet/json kml_segments_lonlat into a list of (N, 2) float64 arrays."""
    if isinstance(kml_segments_lonlat, str):
        raw = json.loads(kml_segments_lonlat)
    else:
        raw = kml_segments_lonlat

    segments: List[np.ndarray] = []
    if raw is None:
        return segments

    for seg in raw:
        try:
            arr = np.asarray([list(pt)[:2] for pt in seg], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                segments.append(arr[:, :2])
        except (TypeError, ValueError):
            continue
    return segments


def _rdp_simplify(pts: np.ndarray, tol_m: float = 3.0) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification in 2D metric coordinates."""
    if len(pts) <= 2:
        return pts.copy()

    # Iteratively split to avoid recursion depth limits on dense KMLs
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: List[Tuple[int, int]] = [(0, len(pts) - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0 = pts[i0]
        p1 = pts[i1]
        vx = p1[0] - p0[0]
        vy = p1[1] - p0[1]
        seg_len = math.hypot(vx, vy)
        sub = pts[i0 + 1 : i1]
        if seg_len < 1e-9:
            dists = np.hypot(sub[:, 0] - p0[0], sub[:, 1] - p0[1])
        else:
            dists = np.abs(vx * (sub[:, 1] - p0[1]) - vy * (sub[:, 0] - p0[0])) / seg_len
        rel_idx = int(np.argmax(dists))
        if float(dists[rel_idx]) > tol_m:
            mid = i0 + 1 + rel_idx
            keep[mid] = True
            stack.append((i0, mid))
            stack.append((mid, i1))

    return pts[keep]


def _first_contiguous_min(dists: np.ndarray, start_idx: int, thr_m: float) -> int:
    """Find index of closest approach inside the first contiguous visit <= thr_m.

    Stops scanning once the trajectory exits the threshold ball, preventing
    sparse multi-lap KMLs from jumping across subsequent trips.
    """
    n = len(dists)
    if start_idx >= n:
        return n - 1
    hit = -1
    for k in range(start_idx, n):
        if dists[k] <= thr_m:
            hit = k
            break
    if hit < 0:
        return start_idx + int(np.argmin(dists[start_idx:]))

    best_i = hit
    for k in range(hit, n):
        if dists[k] > thr_m:
            break
        if dists[k] < dists[best_i]:
            best_i = k
    return best_i


def _estimate_roundtrips(pts: np.ndarray, d_m: float, thr_m: float) -> int:
    """Estimate number of A<->B round trips via hysteresis state transitions."""
    if len(pts) < 2:
        return 1
    dA = np.hypot(pts[:, 0], pts[:, 1])
    dB = np.hypot(pts[:, 0] - d_m, pts[:, 1])
    state = 0  # 0=unknown, 1=at_A, 2=at_B
    legs = 0
    for i in range(len(pts)):
        near_a = dA[i] <= thr_m
        near_b = dB[i] <= thr_m
        if near_a and not near_b:
            if state == 2:
                legs += 1
            state = 1
        elif near_b and not near_a:
            if state == 1:
                legs += 1
            state = 2
    return max(1, (legs + 1) // 2)


def _polyline_length(pts: np.ndarray) -> float:
    """Compute Euclidean 2D arc length of a polyline."""
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def project_kml_to_enu(
    kml_segments_lonlat: Any,
    lonA: float,
    latA: float,
    lonB: float,
    latB: float,
    rdp_tol_m: float = 3.0,
    range_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Project KML lon/lat segments into local AEQD ENU frame aligned to +X.

    Exact projection convention matching src/terrain/fabdem_builder.py:
      - Origin at (lonA, latA)
      - +X axis along (lonA, latA) -> (lonB, latB)
      - +Y axis 90 deg CCW from +X
    """
    crs_enu = CRS.from_proj4(
        f"+proj=aeqd +lat_0={float(latA)} +lon_0={float(lonA)} +datum=WGS84 +units=m +no_defs"
    )
    wgs84_to_enu = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)

    eB, nB = wgs84_to_enu.transform(float(lonB), float(latB))
    d_m = float(math.hypot(eB, nB))
    if d_m < 1e-6:
        raise ValueError("Endpoints A and B are coincident (<1e-6 m)")

    ux = float(eB / d_m)
    uy = float(nB / d_m)
    azimuth_deg = float((math.degrees(math.atan2(eB, nB)) + 360.0) % 360.0)

    raw_segs = _parse_kml_segments(kml_segments_lonlat)
    kml_segments_xy: List[np.ndarray] = []
    for seg in raw_segs:
        ee, nn = wgs84_to_enu.transform(seg[:, 0], seg[:, 1])
        x = ux * ee + uy * nn
        y = -uy * ee + ux * nn
        kml_segments_xy.append(np.column_stack([x, y]))

    if kml_segments_xy:
        kml_points_xy = np.vstack(kml_segments_xy)
        main_seg = max(kml_segments_xy, key=len)
    else:
        kml_points_xy = np.array([[0.0, 0.0], [d_m, 0.0]], dtype=np.float64)
        kml_segments_xy = [kml_points_xy]
        main_seg = kml_points_xy

    # Hysteresis radius matching Zhushan v2.1 (50 m capped at 25% of span)
    thr_m = min(50.0, max(15.0, 0.25 * d_m))
    dA = np.hypot(main_seg[:, 0], main_seg[:, 1])
    dB = np.hypot(main_seg[:, 0] - d_m, main_seg[:, 1])

    i_B = _first_contiguous_min(dB, 0, thr_m)
    near_A_pre = np.nonzero(dA[: i_B + 1] <= thr_m)[0]
    i_A0 = int(near_A_pre[-1]) if len(near_A_pre) else 0
    seg_to_B = main_seg[i_A0 : i_B + 1]
    if len(seg_to_B) < 2:
        seg_to_B = np.array([[0.0, 0.0], [d_m, 0.0]], dtype=np.float64)

    if i_B + 1 < len(main_seg):
        i_A1 = _first_contiguous_min(dA, i_B + 1, thr_m)
        seg_to_A = main_seg[i_B : i_A1 + 1]
        if len(seg_to_A) < 2:
            seg_to_A = seg_to_B[::-1].copy()
    else:
        seg_to_A = seg_to_B[::-1].copy()

    wp_to_B = _rdp_simplify(seg_to_B, tol_m=rdp_tol_m)
    wp_to_A = _rdp_simplify(seg_to_A, tol_m=rdp_tol_m)
    wp_to_B[0] = [0.0, 0.0]
    wp_to_B[-1] = [d_m, 0.0]
    wp_to_A[0] = [d_m, 0.0]
    wp_to_A[-1] = [0.0, 0.0]

    kml_total_len_m = float(sum(_polyline_length(s) for s in kml_segments_xy))
    n_trips_est = _estimate_roundtrips(main_seg, d_m, thr_m)
    kml_single_lap_len_m = float(kml_total_len_m / max(n_trips_est, 1))
    kml_roundtrip_len_m = float(_polyline_length(wp_to_B) + _polyline_length(wp_to_A))
    enu_range_diff_m = float(abs(d_m - float(range_m))) if range_m is not None else 0.0

    return {
        "d_m": d_m,
        "A_xy": [0.0, 0.0],
        "B_xy": [d_m, 0.0],
        "azimuth_deg": azimuth_deg,
        "enu_range_diff_m": enu_range_diff_m,
        "kml_segments_xy": kml_segments_xy,
        "kml_points_xy": kml_points_xy,
        "waypoints_to_B": wp_to_B,
        "waypoints_to_A": wp_to_A,
        "kml_total_len_m": kml_total_len_m,
        "n_trips_est": int(n_trips_est),
        "kml_single_lap_len_m": kml_single_lap_len_m,
        "kml_roundtrip_len_m": kml_roundtrip_len_m,
    }


def compute_cte_metrics(
    sim_xy: np.ndarray,
    kml_segments_xy: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Compute point-to-polyline Cross-Track Error (CTE) and simulated path length."""
    pts = np.asarray(sim_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) == 0:
        return {
            "cte_median_m": float("nan"),
            "cte_p90_m": float("nan"),
            "cte_max_m": float("nan"),
            "sim_path_len_m": 0.0,
        }
    pts = pts[:, :2]
    sim_path_len_m = _polyline_length(pts)

    seg_starts: List[np.ndarray] = []
    seg_ends: List[np.ndarray] = []
    for seg in kml_segments_xy:
        s = np.asarray(seg, dtype=np.float64)
        if s.ndim == 2 and len(s) >= 2:
            seg_starts.append(s[:-1, :2])
            seg_ends.append(s[1:, :2])

    if not seg_starts:
        return {
            "cte_median_m": float("nan"),
            "cte_p90_m": float("nan"),
            "cte_max_m": float("nan"),
            "sim_path_len_m": sim_path_len_m,
        }

    a = np.vstack(seg_starts)  # (M, 2)
    b = np.vstack(seg_ends)    # (M, 2)
    ab = b - a                 # (M, 2)
    ab_len2 = np.sum(ab * ab, axis=1)  # (M,)
    ab_len2_safe = np.where(ab_len2 > 1e-12, ab_len2, 1.0)

    # Chunk over sim points to bound peak memory even on dense trajectories
    n_pts = len(pts)
    min_dists = np.empty(n_pts, dtype=np.float64)
    chunk = 512
    for i0 in range(0, n_pts, chunk):
        p = pts[i0 : i0 + chunk]  # (C, 2)
        ap = p[:, None, :] - a[None, :, :]  # (C, M, 2)
        t = np.sum(ap * ab[None, :, :], axis=2) / ab_len2_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((p[:, None, :] - proj) ** 2, axis=2)
        min_dists[i0 : i0 + chunk] = np.sqrt(np.min(d2, axis=1))

    return {
        "cte_median_m": float(np.median(min_dists)),
        "cte_p90_m": float(np.percentile(min_dists, 90)),
        "cte_max_m": float(np.max(min_dists)),
        "sim_path_len_m": sim_path_len_m,
    }
