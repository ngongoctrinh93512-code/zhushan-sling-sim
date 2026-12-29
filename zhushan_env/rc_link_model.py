"""3D Mountain RC-to-Aircraft Radio Link & Line-of-Sight Model (zhushan_env v2.1+).

Models 2.4 / 5.8 GHz OcuSync (O3+/O4) radio propagation between the pilot's ground
RC controller (default: Pad A + 1.6 m) and the aircraft along 3D FABDEM bare-earth
terrain + Meta 1 m Global Canopy Height Model (CHM):
  - Free-Space Path Loss (FSPL)
  - Solid-Terrain Knife-Edge Diffraction Loss (ITU-R P.526)
  - Mao-Bamboo Canopy Vegetation Attenuation (ITU-R P.833-10)
  - Four field communication modes:
      * "direct_rc"  : Single pilot at Pad A (2.4 GHz O4/O3+ direct link)
      * "relay_node" : Elevated ridge relay / spotter node (max-margin relay routing)
      * "4g_dongle"  : DJI 4G Cellular Dongle hybrid (bypasses terrain NLOS with mild cellular latency)
      * "dual_rc_ab" : Dual pilots at Pad A & Pad B (handoff, takes best margin of A or B)

Note on empirical provenance:
  DJI 10 Hz .bin telemetry does NOT contain raw RC RSSI logs. This module is a
  physics-based propagation & LOS model whose ridge-blockage deterrence weight
  (shadow cost +35 to +66 RMB/h; Shapley R2 share 13.8%, #3 site-selection driver)
  is validated by revealed-preference Conditional Logit across 484 real Pingshan sites.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import numpy as np

# DJI O3+/O4 2.4 GHz link budget anchors (TX ~26 dBm + antennas 4 dBi - RX sens -98 dBm)
RC_TX_EIRP_DBM_24: float = 30.0
RC_RX_SENS_DBM_24: float = -98.0
RC_MAX_ALLOWABLE_LOSS_DB: float = 122.0   # Reliable control drop/failsafe line
RC_WARN_LOSS_DB: float = 112.0            # Video/control latency degradation line
LAMBDA_24_M: float = 0.125                # 2.4 GHz wavelength (m)


def _sample_terrain_and_canopy(
    terrain: Any, xs: np.ndarray, ys: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized or scalar terrain + Meta 1m CHM sampling."""
    if hasattr(terrain, "get_elevation"):
        try:
            zg = np.asarray(terrain.get_elevation(xs, ys), dtype=np.float64)
            if zg.shape != xs.shape:
                zg = np.array([float(terrain.get_elevation(float(x), float(y))) for x, y in zip(xs, ys)], dtype=np.float64)
        except Exception:
            zg = np.array([float(terrain.get_elevation(float(x), float(y))) for x, y in zip(xs, ys)], dtype=np.float64)
    else:
        zg = np.zeros_like(xs, dtype=np.float64)

    has_chm = bool(getattr(terrain, "has_canopy_height", False))
    if has_chm and hasattr(terrain, "get_canopy_height"):
        try:
            ch = np.asarray(terrain.get_canopy_height(xs, ys), dtype=np.float64)
            if ch.shape != xs.shape:
                ch = np.array([float(terrain.get_canopy_height(float(x), float(y))) for x, y in zip(xs, ys)], dtype=np.float64)
        except Exception:
            ch = np.array([float(terrain.get_canopy_height(float(x), float(y))) for x, y in zip(xs, ys)], dtype=np.float64)
    else:
        ch = np.zeros_like(xs, dtype=np.float64)
    return zg, np.maximum(ch, 0.0)


def compute_single_hop_link(
    terrain: Any,
    tx_pos: Sequence[float],
    rx_pos: Sequence[float],
    n_samples: int = 32,
) -> Dict[str, Any]:
    """Compute 2.4 GHz radio link budget along the 3D ray from tx_pos to rx_pos."""
    tx = np.asarray(tx_pos, dtype=np.float64).reshape(3)
    rx = np.asarray(rx_pos, dtype=np.float64).reshape(3)
    diff = rx - tx
    d3 = float(np.linalg.norm(diff))
    if d3 < 3.0:
        return {
            "d3_m": d3,
            "terr_blocked": False,
            "max_terr_blk_m": -10.0,
            "ke_loss_db": 0.0,
            "foliage_len_m": 0.0,
            "foliage_loss_db": 0.0,
            "fspl_db": 50.0,
            "total_loss_db": 50.0,
            "link_margin_db": RC_MAX_ALLOWABLE_LOSS_DB - 50.0,
            "rssi_dbm": RC_TX_EIRP_DBM_24 - 50.0,
            "nlos_type": "LOS",
        }

    fracs = np.linspace(0.04, 0.96, n_samples, dtype=np.float64)
    xs = tx[0] + fracs * diff[0]
    ys = tx[1] + fracs * diff[1]
    zs_ray = tx[2] + fracs * diff[2]

    zg, ch = _sample_terrain_and_canopy(terrain, xs, ys)
    terr_pen = zg - zs_ray  # > 0 => solid earth penetrates straight ray
    idx_m = int(np.argmax(terr_pen))
    max_blk = float(terr_pen[idx_m])
    terr_blocked = bool(max_blk > 0.5)

    # ITU-R P.526 single knife-edge diffraction loss at 2.4 GHz
    if max_blk > 0.0:
        d1 = max(1.0, float(fracs[idx_m]) * d3)
        d2 = max(1.0, (1.0 - float(fracs[idx_m])) * d3)
        v = max_blk * math.sqrt(2.0 * (d1 + d2) / (LAMBDA_24_M * d1 * d2))
        ke_loss = (
            max(0.0, 6.9 + 20.0 * math.log10(math.sqrt((v - 0.1) ** 2 + 1.0) + v - 0.1))
            if v > -0.78
            else 0.0
        )
    else:
        ke_loss = 0.0

    # ITU-R P.833-10 dense foliage attenuation at 2.4 GHz (capped ~35 dB)
    zt = zg + ch
    in_canopy = (zs_ray < zt) & (zs_ray >= zg - 0.5) & (ch > 1.5)
    ds = d3 / max(1, n_samples - 1)
    fol_len = float(np.sum(in_canopy) * ds)
    fol_loss = min(35.0, 2.06 * (fol_len ** 0.6)) if fol_len > 0.0 else 0.0

    fspl = 20.0 * math.log10(max(d3, 1.0)) + 20.0 * math.log10(2400.0) - 27.55
    tot_loss = fspl + ke_loss + fol_loss
    margin = RC_MAX_ALLOWABLE_LOSS_DB - tot_loss
    rssi = RC_TX_EIRP_DBM_24 - tot_loss

    if terr_blocked:
        nlos_type = "TERRAIN_NLOS"
    elif fol_len > 15.0:
        nlos_type = "FOLIAGE_NLOS"
    else:
        nlos_type = "LOS"

    return {
        "d3_m": float(d3),
        "terr_blocked": terr_blocked,
        "max_terr_blk_m": float(max_blk),
        "ke_loss_db": float(ke_loss),
        "foliage_len_m": float(fol_len),
        "foliage_loss_db": float(fol_loss),
        "fspl_db": float(fspl),
        "total_loss_db": float(tot_loss),
        "link_margin_db": float(margin),
        "rssi_dbm": float(rssi),
        "nlos_type": nlos_type,
    }


def compute_rc_link_budget(
    terrain: Any,
    rc_pos: Sequence[float],
    uav_pos: Sequence[float],
    comm_mode: str = "direct_rc",
    relay_pos: Optional[Sequence[float]] = None,
    pad_b_rc_pos: Optional[Sequence[float]] = None,
    n_samples: int = 32,
) -> Dict[str, Any]:
    """Compute effective RC-to-aircraft link budget under field comm_mode."""
    direct = compute_single_hop_link(terrain, rc_pos, uav_pos, n_samples=n_samples)
    eff = dict(direct)
    eff["comm_mode"] = str(comm_mode)
    eff["via_relay"] = False

    if comm_mode == "relay_node" and relay_pos is not None:
        hop1 = compute_single_hop_link(terrain, rc_pos, relay_pos, n_samples=24)
        hop2 = compute_single_hop_link(terrain, relay_pos, uav_pos, n_samples=n_samples)
        relay_margin = min(hop1["link_margin_db"], hop2["link_margin_db"])
        if relay_margin > eff["link_margin_db"]:
            eff["link_margin_db"] = float(relay_margin)
            eff["total_loss_db"] = float(RC_MAX_ALLOWABLE_LOSS_DB - relay_margin)
            eff["rssi_dbm"] = float(RC_TX_EIRP_DBM_24 - eff["total_loss_db"])
            eff["terr_blocked"] = bool(hop1["terr_blocked"] or hop2["terr_blocked"])
            eff["max_terr_blk_m"] = float(max(hop1["max_terr_blk_m"], hop2["max_terr_blk_m"]))
            eff["ke_loss_db"] = float(max(hop1["ke_loss_db"], hop2["ke_loss_db"]))
            eff["nlos_type"] = "RELAY_LOS" if not eff["terr_blocked"] else "RELAY_NLOS"
            eff["via_relay"] = True
    elif comm_mode == "dual_rc_ab" and pad_b_rc_pos is not None:
        hop_b = compute_single_hop_link(terrain, pad_b_rc_pos, uav_pos, n_samples=n_samples)
        if hop_b["link_margin_db"] > eff["link_margin_db"]:
            eff.update(hop_b)
            eff["comm_mode"] = "dual_rc_ab"
            eff["via_relay"] = True
    elif comm_mode == "4g_dongle":
        # 4G hybrid fallback maintains cellular link (~14 dB effective margin, +65 ms latency)
        # when direct O4 link drops below cellular threshold
        if eff["link_margin_db"] < 12.0:
            eff["link_margin_db"] = 12.0
            eff["total_loss_db"] = RC_MAX_ALLOWABLE_LOSS_DB - 12.0
            eff["rssi_dbm"] = RC_TX_EIRP_DBM_24 - eff["total_loss_db"]
            eff["nlos_type"] = "4G_FALLBACK"
            eff["via_relay"] = True

    margin = float(eff["link_margin_db"])
    # Link quality in [0, 1]: 0 at margin <= -5 dB, 1 at margin >= +22 dB
    quality = float(np.clip((margin + 5.0) / 27.0, 0.0, 1.0))
    # Control latency model: 30 ms nominal -> 120-380 ms on marginal link
    if comm_mode == "4g_dongle" and eff["nlos_type"] == "4G_FALLBACK":
        latency_ms = 95.0
    elif margin >= 12.0:
        latency_ms = 30.0
    elif margin >= 0.0:
        latency_ms = 30.0 + (12.0 - margin) * 14.0  # up to ~200 ms
    else:
        latency_ms = min(400.0, 200.0 + (-margin) * 10.0)

    eff["rc_link_quality"] = quality
    eff["rc_latency_ms"] = float(latency_ms)
    eff["rc_link_lost"] = bool(margin < 0.0)
    return eff


def suggest_ridge_relay_pos(terrain: Any, pad_a: Sequence[float], pad_b: Sequence[float]) -> np.ndarray:
    """Find the highest terrain ridge point along or near the A-B corridor (+4 m mast)."""
    pa = np.asarray(pad_a, dtype=np.float64)
    pb = np.asarray(pad_b, dtype=np.float64)
    fracs = np.linspace(0.15, 0.85, 25)
    xs = pa[0] + fracs * (pb[0] - pa[0])
    ys = pa[1] + fracs * (pb[1] - pa[1])
    zg, ch = _sample_terrain_and_canopy(terrain, xs, ys)
    # Place relay mast 4 m above canopy/ridge peak along corridor
    idx = int(np.argmax(zg + ch))
    return np.array([float(xs[idx]), float(ys[idx]), float(zg[idx] + ch[idx] + 4.0)], dtype=np.float64)


class RCLinkStateTracker:
    """Stateful 20 Hz RC link monitor with action-latency queue & outage duration counter."""

    def __init__(
        self,
        comm_mode: str = "direct_rc",
        control_hz: float = 20.0,
        failsafe_outage_s: float = 3.0,
        apply_action_latency: bool = True,
    ) -> None:
        self.comm_mode = str(comm_mode)
        self.control_hz = float(control_hz)
        self.failsafe_outage_s = float(failsafe_outage_s)
        self.apply_action_latency = bool(apply_action_latency)
        self._action_queue: Deque[np.ndarray] = deque(maxlen=16)
        self._outage_s: float = 0.0
        self._max_outage_s: float = 0.0
        self._lost_steps: int = 0
        self._total_steps: int = 0
        self._min_margin_db: float = float("inf")
        self._failsafe_triggered: bool = False
        self._last_info: Dict[str, Any] = {}

    def reset(self) -> None:
        self._action_queue.clear()
        self._outage_s = 0.0
        self._max_outage_s = 0.0
        self._lost_steps = 0
        self._total_steps = 0
        self._min_margin_db = float("inf")
        self._failsafe_triggered = False
        self._last_info = {}

    def step(
        self,
        terrain: Any,
        rc_pos: Sequence[float],
        uav_pos: Sequence[float],
        dt: float,
        relay_pos: Optional[Sequence[float]] = None,
        pad_b_rc_pos: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        res = compute_rc_link_budget(
            terrain,
            rc_pos,
            uav_pos,
            comm_mode=self.comm_mode,
            relay_pos=relay_pos,
            pad_b_rc_pos=pad_b_rc_pos,
        )
        self._total_steps += 1
        self._min_margin_db = min(self._min_margin_db, float(res["link_margin_db"]))
        if res["rc_link_lost"]:
            self._lost_steps += 1
            self._outage_s += float(dt)
            self._max_outage_s = max(self._max_outage_s, self._outage_s)
        else:
            self._outage_s = 0.0
        if self._outage_s >= self.failsafe_outage_s:
            self._failsafe_triggered = True
        res["rc_outage_s"] = float(self._outage_s)
        res["rc_failsafe_active"] = bool(self._outage_s >= self.failsafe_outage_s)
        self._last_info = res
        return res

    def filter_action(self, action: np.ndarray) -> np.ndarray:
        """Apply link-dependent action delay / holdout on weak or dropped RC links."""
        act = np.asarray(action, dtype=np.float32).copy()
        if not self.apply_action_latency or not self._last_info:
            return act
        self._action_queue.append(act)
        if self._last_info.get("rc_link_lost", False):
            # Dropped RC packet -> hold zero velocity residual, keep elevated damping
            return np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32) if act.size == 4 else act
        delay_steps = int(round((float(self._last_info.get("rc_latency_ms", 30.0)) - 30.0) / (1000.0 / self.control_hz)))
        delay_steps = max(0, min(delay_steps, len(self._action_queue) - 1))
        return self._action_queue[-(delay_steps + 1)].copy()

    def get_summary(self) -> Dict[str, Any]:
        return {
            "comm_mode": self.comm_mode,
            "rc_lost_frac": float(self._lost_steps / max(1, self._total_steps)),
            "rc_max_outage_s": float(self._max_outage_s),
            "rc_min_margin_db": float(self._min_margin_db) if math.isfinite(self._min_margin_db) else 30.0,
            "rc_failsafe_triggered": bool(self._failsafe_triggered),
        }
