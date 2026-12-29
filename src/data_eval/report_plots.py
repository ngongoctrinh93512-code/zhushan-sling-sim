"""Publication-ready v2.1 figures for Zhushan Dataset v2.1 acceptance audit.

Generates 4 high-DPI (200 dpi) PNG figures under /data/bamboo_mujoco_sim/outputs/figures/
using DejaVu Sans with zero missing glyphs:
  - fig1_v2_track_and_duration_validation.png
  - fig2_v2_battery_and_slope_direction.png
  - fig3_antiswing_timeseries.png
  - fig4_slope_wind_envelope_and_vstar.png
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

FIGURES_DIR = "/data/bamboo_mujoco_sim/outputs/figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
    }
)


def _to_telemetry_df(data: Union[pd.DataFrame, Sequence[Any]]) -> pd.DataFrame:
    """Convert telemetry list (dicts or TelemetryPoint dataclasses) into DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    rows = []
    for item in data:
        if is_dataclass(item):
            rows.append(asdict(item))
        elif isinstance(item, dict):
            rows.append(dict(item))
        else:
            raise TypeError(f"Unsupported telemetry element type: {type(item)}")
    return pd.DataFrame(rows)


def plot_fig1_v2_track_and_duration(
    exp1_out: Dict[str, Any],
    audit: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
) -> Path:
    """Plot Fig 1: Real KML ENU track overlay (Gate 2) & lap duration validation (Gate 3)."""
    out_path = Path(output_path or Path(FIGURES_DIR) / "fig1_v2_track_and_duration_validation.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = exp1_out["results_df"].copy()
    succ = df[df["success"].astype(bool)].copy()
    metrics = exp1_out["metrics"]
    samples = exp1_out.get("sample_trajectories", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200)

    # Panel (a): Real KML vs Simulated 2D ENU trajectory overlay (pick track with widest lateral curve)
    chosen = None
    best_span = -1.0
    for s in samples:
        pts = np.vstack(s["kml_segments_xy"]) if s.get("kml_segments_xy") else None
        if pts is not None and len(pts) >= 2:
            y_span = float(np.ptp(pts[:, 1]))
            if y_span > best_span:
                best_span = y_span
                chosen = s

    if chosen is not None:
        for k_i, kseg in enumerate(chosen["kml_segments_xy"]):
            ax1.plot(
                kseg[:, 0],
                kseg[:, 1],
                color="#64748b",
                linewidth=1.5,
                alpha=0.7,
                label="Real KML Multi-Lap Path" if k_i == 0 else None,
            )
        wp_b = chosen.get("waypoints_to_B")
        wp_a = chosen.get("waypoints_to_A")
        if wp_b is not None:
            ax1.plot(wp_b[:, 0], wp_b[:, 1], "s--", color="#f59e0b", markersize=4.5, linewidth=1.4, label="RDP Waypoints (A->B)")
        if wp_a is not None:
            ax1.plot(wp_a[:, 0], wp_a[:, 1], "^--", color="#16a34a", markersize=4.5, linewidth=1.4, label="RDP Waypoints (B->A)")
        sim_xy = chosen.get("sim_xy")
        if sim_xy is not None:
            ax1.plot(sim_xy[:, 0], sim_xy[:, 1], color="#0284c7", linewidth=2.0, label="Simulated Trajectory")
        ax1.scatter([0.0, chosen["d_m"]], [0.0, 0.0], color="#dc2626", s=55, zorder=5, label="Pad A (0,0) & Pad B (d_m,0)")
        y_lo_k, y_hi_k = ax1.get_ylim()
        yr_k = max(y_hi_k - y_lo_k, 20.0)
        ax1.set_ylim(y_lo_k - 0.12 * yr_k, max(y_hi_k, 0.0) + 0.42 * yr_k)
        ax1.set_title(f"(a) Real KML ENU Tracking ({chosen['scene_id']}, d={chosen['d_m']:.0f} m)")
    else:
        ax1.scatter(succ["obs_lap_dist_m"], succ["sim_lap_dist_m"], color="#0284c7", alpha=0.75)
        ax1.set_title("(a) Real KML vs. Simulated Lap Path Length")

    g2_txt = (
        f"Gate 2 Summary (n={metrics['n_total_routes']} real tracks):\n"
        f"Success Rate = {metrics['mission_success_rate_pct']:.1f}% (>=95%)\n"
        f"CTE Median = {metrics['cte_median_m']:.2f} m (<=5.0 m)\n"
        f"CTE P90 = {metrics['cte_p90_m']:.2f} m (<=12.0 m)\n"
        f"Lap Dist Rel Err = {metrics['lap_distance_rel_err_median_pct']:.2f}% (<=15%)"
    )
    ax1.text(
        0.03,
        0.97,
        g2_txt,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax1.set_xlabel("Local ENU X (m, A -> B)")
    ax1.set_ylabel("Local ENU Y (m)")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Lap Duration vs Range (Gate 3)
    d_vals = succ["range_m"].to_numpy(float)
    t_obs = succ["t_obs_lap_s"].to_numpy(float)
    t_sim = succ["cycle_time_s"].to_numpy(float)
    ax2.scatter(d_vals, t_obs, s=22, alpha=0.45, color="#64748b", label="Observed Lap Duration (t_obs_lap_s)")
    ax2.scatter(d_vals, t_sim, s=26, alpha=0.80, color="#0284c7", edgecolors="white", linewidths=0.4, label="Simulated Lap Duration")

    d_grid = np.linspace(max(40.0, float(np.min(d_vals)) * 0.9), float(np.max(d_vals)) * 1.05, 100)
    ax2.plot(d_grid, 74.6 + 2.0 * d_grid / 11.98, color="#111827", linestyle="--", linewidth=1.8, label="whitebox_v2 (74.6 + 2d/11.98)")

    bdist = exp1_out.get("binned_by_dist")
    if bdist is not None and len(bdist) > 0:
        bx = bdist["range_m_med"].to_numpy(float)
        ax2.plot(bx, bdist["t_obs_mean"], "s-", color="#334155", linewidth=1.7, markersize=5.5, label="Dist-Bin Mean (Obs)")
        ax2.plot(bx, bdist["t_sim_mean"], "o-", color="#0369a1", linewidth=1.9, markersize=5.5, label="Dist-Bin Mean (Sim)")

    dm = metrics["duration_sim_vs_obs"]
    g3_txt = (
        f"Gate 3 Summary:\n"
        f"MdAPE = {dm['mdape_pct']:.2f}% (<=18%)\n"
        f"Max Dist-Bin Mean Err = {metrics['dist_bin_mean_rel_err_max_pct']:.2f}% (<=15%)\n"
        f"Pearson r = {dm['pearson_r']:.3f} (>=0.70)"
    )
    ax2.text(
        0.03,
        0.97,
        g3_txt,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax2.set_xlabel("Horizontal Span range_m (m)")
    ax2.set_ylabel("Single-Lap Duration (s)")
    ax2.set_title("(b) Single-Lap Duration Validation (Zhushan v2.1)")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Zhushan Dataset v2.1: Real KML Trajectory Tracking & Lap Duration Validation", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_v2_battery_and_slope_direction(
    exp1_out: Dict[str, Any],
    full_v2_stats: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
) -> Path:
    """Plot Fig 2: Per-lap battery accuracy & range/dh-controlled upslope vs downslope energy."""
    out_path = Path(output_path or Path(FIGURES_DIR) / "fig2_v2_battery_and_slope_direction.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = exp1_out["results_df"].copy()
    succ = df[df["success"].astype(bool)].copy()
    metrics = exp1_out["metrics"]
    bm = metrics.get("battery_sim_vs_obs_pp", {})
    sim_dir = metrics.get("upslope_direction_controlled", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200)

    # Panel (a): Simulated vs Observed Battery Used per Lap (pp)
    dq_obs = succ["dq_obs_lap_pp"].to_numpy(float)
    dq_sim = succ["battery_used_pp_lap"].to_numpy(float)
    colors = np.where(succ["dh_m"] < -15.0, "#dc2626", np.where(succ["dh_m"] > 15.0, "#0284c7", "#64748b"))

    ax1.scatter(dq_obs, dq_sim, c=colors, s=30, alpha=0.78, edgecolors="white", linewidths=0.4)
    lim_lo = max(0.0, float(min(np.min(dq_obs), np.min(dq_sim))) - 2.0)
    lim_hi = float(max(np.max(dq_obs), np.max(dq_sim))) + 3.0
    grid = np.linspace(lim_lo, lim_hi, 50)
    ax1.plot(grid, grid, "k--", linewidth=1.6, label="1:1 Parity")
    ax1.fill_between(grid, grid - 3.5, grid + 3.5, color="#cbd5e1", alpha=0.35, label="+/-3.5 pp Gate Band")

    # Legend proxies for dh direction
    ax1.scatter([], [], c="#dc2626", s=35, label="Loaded Climb (dh < -15 m)")
    ax1.scatter([], [], c="#0284c7", s=35, label="Loaded Descent (dh > +15 m)")
    ax1.scatter([], [], c="#64748b", s=35, label="Flat / Mild (|dh| <= 15 m)")

    g4_txt = (
        f"Gate 4 Battery Metrics (n={bm.get('n', len(succ))}):\n"
        f"MAE = {bm.get('mae', 0.0):.2f} pp (<=3.5 pp)\n"
        f"MdAPE = {bm.get('mdape_pct', 0.0):.2f}% (<=20%)\n"
        f"Pearson r = {bm.get('pearson_r', 0.0):.3f}"
    )
    ax1.text(
        0.03,
        0.97,
        g4_txt,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax1.set_xlim(lim_lo, lim_hi)
    ax1.set_ylim(lim_lo, lim_hi)
    ax1.set_xlabel("Observed Battery Burn per Lap (pp)")
    ax1.set_ylabel("Simulated Battery Burn per Lap (pp)")
    ax1.set_title("(a) Per-Lap Battery Consumption Parity")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Range- & |dh|-Controlled Upslope vs Downslope Energy Comparison
    categories = []
    up_vals = []
    dn_vals = []
    prem_labels = []

    if full_v2_stats and np.isfinite(full_v2_stats.get("matched_upslope_med_pp", float("nan"))):
        categories.append("Full v2.1 Matched\n[200-300m, |dh| 30-80m]")
        up_vals.append(float(full_v2_stats["matched_upslope_med_pp"]))
        dn_vals.append(float(full_v2_stats["matched_downslope_med_pp"]))
        prem_labels.append(f"+{up_vals[-1] - dn_vals[-1]:.2f} pp")

    if full_v2_stats and np.isfinite(full_v2_stats.get("ols_upslope_premium_pp", float("nan"))):
        # Center around baseline matched mean for intuitive pp scale
        base_lv = float(full_v2_stats.get("matched_downslope_mean_pp", 17.15))
        if not np.isfinite(base_lv):
            base_lv = 17.0
        categories.append(f"Full v2.1 OLS Controlled\n(n={full_v2_stats['n_directional']:,})")
        dn_vals.append(base_lv)
        up_vals.append(base_lv + float(full_v2_stats["ols_upslope_premium_pp"]))
        prem_labels.append(f"+{float(full_v2_stats['ols_upslope_premium_pp']):.2f} pp")

    if sim_dir and np.isfinite(sim_dir.get("ols_upslope_premium_pp", float("nan"))):
        sim_base = float(succ["battery_used_pp_lap"].mean())
        dn_sim_adj = sim_base + float(sim_dir.get("resid_downslope_mean_pp", 0.0))
        up_sim_adj = sim_base + float(sim_dir.get("resid_upslope_mean_pp", 0.0))
        categories.append("Sim 100 Tracks\n(Controlled Residuals)")
        dn_vals.append(dn_sim_adj)
        up_vals.append(up_sim_adj)
        prem_labels.append(f"+{float(sim_dir['ols_upslope_premium_pp']):.2f} pp")

    x = np.arange(len(categories))
    w = 0.34
    b_up = ax2.bar(x - w / 2.0, up_vals, width=w, color="#dc2626", alpha=0.90, label="Loaded Climb (dh < -15 m: B->A Upslope)")
    b_dn = ax2.bar(x + w / 2.0, dn_vals, width=w, color="#0284c7", alpha=0.90, label="Loaded Descent (dh > +15 m: B->A Downslope)")

    for i, (bu, bd, pl) in enumerate(zip(b_up, b_dn, prem_labels)):
        hu = bu.get_height()
        hd = bd.get_height()
        ax2.text(bu.get_x() + bu.get_width() / 2.0, hu + 0.25, f"{hu:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.text(bd.get_x() + bd.get_width() / 2.0, hd + 0.25, f"{hd:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.text(x[i], max(hu, hd) + 1.35, f"Delta: {pl}", ha="center", va="bottom", fontsize=8.5, color="#991b1b", fontweight="bold")

    y_top = max(up_vals + dn_vals) * 1.24 if (up_vals + dn_vals) else 25.0
    ax2.set_ylim(0.0, y_top)
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=9.0)
    ax2.set_ylabel("Controlled Energy per Lap (pp)")
    ax2.set_title("(b) Controlled Directional Energy (Upslope > Downslope)")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Gate 4 Validation: Per-Lap Battery Burn & Loaded Transport Slope Direction", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_antiswing_timeseries(
    baseline_telemetry: Union[pd.DataFrame, Sequence[Any]],
    antiswing_telemetry: Union[pd.DataFrame, Sequence[Any]],
    output_path: Optional[str] = None,
    payload_mass_kg: float = 70.4,
) -> Path:
    """Plot Fig 3: Baseline vs Anti-Swing time series (swing, tension, power, clearance)."""
    out_path = Path(output_path or Path(FIGURES_DIR) / "fig3_antiswing_timeseries.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_b = _to_telemetry_df(baseline_telemetry)
    df_a = _to_telemetry_df(antiswing_telemetry)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=200, sharex=True)
    ax_sw, ax_ten, ax_pwr, ax_clr = axes.ravel()

    c_base = "#dc2626"
    c_anti = "#0284c7"

    b_peak = float(df_b["swing_deg"].max())
    a_peak = float(df_a["swing_deg"].max())
    peak_red = (b_peak - a_peak) / max(b_peak, 1e-6) * 100.0
    b_tail = float(df_b.iloc[int(0.75 * len(df_b)) :]["swing_deg"].mean())
    a_tail = float(df_a.iloc[int(0.75 * len(df_a)) :]["swing_deg"].mean())
    appr_red = (b_tail - a_tail) / max(b_tail, 1e-6) * 100.0

    ax_sw.plot(df_b["t"], df_b["swing_deg"], color=c_base, linewidth=1.6, alpha=0.9, label=f"Baseline (peak={b_peak:.1f} deg)")
    ax_sw.plot(df_a["t"], df_a["swing_deg"], color=c_anti, linewidth=1.8, label=f"Anti-Swing (peak={a_peak:.1f} deg)")
    ax_sw.axhline(15.0, color="#64748b", linestyle="--", linewidth=1.2, label="15 deg Operational Target")
    ax_sw.text(
        0.02,
        0.95,
        f"Peak Reduction: {peak_red:.1f}% (>=40%)\nApproach Reduction: {appr_red:.1f}% (>=40%)",
        transform=ax_sw.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_sw.set_ylim(0.0, max(b_peak, a_peak, 16.0) * 1.32)
    ax_sw.set_ylabel("Payload Swing Angle (deg)")
    ax_sw.set_title("(a) Payload Swing Angle")
    ax_sw.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    static_n = payload_mass_kg * 9.81
    ax_ten.plot(df_b["t"], df_b["tension_N"], color=c_base, linewidth=1.5, alpha=0.85, label="Baseline")
    ax_ten.plot(df_a["t"], df_a["tension_N"], color=c_anti, linewidth=1.7, label="Anti-Swing")
    ax_ten.axhline(static_n, color="#334155", linestyle="--", linewidth=1.2, label=f"Static Weight ({static_n:.0f} N)")
    ax_ten.set_ylim(0.0, max(float(df_b["tension_N"].max()), float(df_a["tension_N"].max()), static_n) * 1.18)
    ax_ten.set_ylabel("Sling Cable Tension (N)")
    ax_ten.set_title("(b) Sling Cable Tension")
    ax_ten.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    ax_pwr.plot(df_b["t"], df_b["power_kW"], color=c_base, linewidth=1.5, alpha=0.85, label="Baseline")
    ax_pwr.plot(df_a["t"], df_a["power_kW"], color=c_anti, linewidth=1.7, label="Anti-Swing")
    ax_pwr.axhline(11.0, color="#334155", linestyle="--", linewidth=1.2, label="Empirical Median (11.0 kW)")
    ax_pwr.set_ylim(
        bottom=min(float(df_a["power_kW"].min()), 10.0) - 0.6,
        top=max(float(df_b["power_kW"].max()), float(df_a["power_kW"].max()), 12.0) * 1.15,
    )
    ax_pwr.set_xlabel("Simulation Time t (s)")
    ax_pwr.set_ylabel("Power Draw (kW)")
    ax_pwr.set_title("(c) Rotor Power Draw")
    ax_pwr.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    ax_clr.plot(df_b["t"], df_b["min_clearance_m"], color=c_base, linewidth=1.6, alpha=0.9, label=f"Baseline (min={df_b['min_clearance_m'].min():.2f} m)")
    ax_clr.plot(df_a["t"], df_a["min_clearance_m"], color=c_anti, linewidth=1.8, label=f"Anti-Swing (min={df_a['min_clearance_m'].min():.2f} m)")
    ax_clr.axhline(0.0, color="#991b1b", linestyle="-", linewidth=1.2, label="Terrain Contact (0 m)")
    y_lo = min(-0.5, float(min(df_b["min_clearance_m"].min(), df_a["min_clearance_m"].min())) - 0.5)
    y_hi = max(float(df_b["min_clearance_m"].max()), float(df_a["min_clearance_m"].max())) * 1.28
    ax_clr.axhspan(y_lo, 0.0, color="#fee2e2", alpha=0.55)
    ax_clr.set_ylim(y_lo, y_hi)
    ax_clr.set_xlabel("Simulation Time t (s)")
    ax_clr.set_ylabel("Bundle Clearance AGL (m)")
    ax_clr.set_title("(d) Minimum Terrain Clearance")
    ax_clr.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Gate 5 Validation: Baseline vs. Anti-Swing Sling Control Time Series", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_slope_wind_envelope_and_vstar(
    exp2_df: pd.DataFrame,
    exp3_df: pd.DataFrame,
    output_path: Optional[str] = None,
) -> Path:
    """Plot Fig 4: Slope x wind envelope (Baseline vs Anti-Swing) and V* breakeven thresholds."""
    out_path = Path(output_path or Path(FIGURES_DIR) / "fig4_slope_wind_envelope_and_vstar.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    agg = (
        exp2_df.groupby(["control_mode", "target_slope_deg", "wind_speed_ms"], as_index=False)
        .agg(
            success_rate=("success_rate", "mean"),
            max_swing_deg=("max_swing_deg", "mean"),
            effective_throughput_th=("effective_throughput_th", "mean"),
        )
    )
    slopes = sorted(agg["target_slope_deg"].unique())
    winds = sorted(agg["wind_speed_ms"].unique())

    fig = plt.figure(figsize=(17.2, 5.6), dpi=200)
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1.0, 1.0, 0.06, 0.30, 1.25], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 4])

    im = None
    for idx_panel, (ax, mode, title) in enumerate(
        [
            (ax1, "baseline", "(a) Baseline: Success % & Max Swing"),
            (ax2, "anti_swing", "(b) Anti-Swing: Success % & Max Swing"),
        ]
    ):
        sub = agg[agg["control_mode"] == mode]
        piv_s = sub.pivot(index="target_slope_deg", columns="wind_speed_ms", values="success_rate").reindex(index=slopes, columns=winds)
        piv_sw = sub.pivot(index="target_slope_deg", columns="wind_speed_ms", values="max_swing_deg").reindex(index=slopes, columns=winds)

        im = ax.imshow(piv_s.values * 100.0, cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto", origin="lower")
        ax.set_xticks(np.arange(len(winds)))
        ax.set_xticklabels([f"{w:.0f} m/s" for w in winds])
        ax.set_yticks(np.arange(len(slopes)))
        if idx_panel == 0:
            ax.set_yticklabels([f"{s:.0f} deg" for s in slopes])
            ax.set_ylabel("Terrain Slope (deg)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Crosswind Speed (m/s)")
        ax.set_title(title)
        ax.grid(False)

        for i in range(len(slopes)):
            for j in range(len(winds)):
                sr = float(piv_s.values[i, j]) * 100.0
                sw = float(piv_sw.values[i, j])
                txt_col = "white" if sr < 35.0 else "#0f172a"
                sw_str = f"{sw:.1f} deg" if np.isfinite(sw) else "N/A"
                ax.text(j, i, f"{sr:.0f}%\n({sw_str})", ha="center", va="center", color=txt_col, fontsize=8.3, fontweight="bold")

        steep_idx = [k for k, s in enumerate(slopes) if s > 25.0]
        if steep_idx:
            boundary = min(steep_idx) - 0.5
            ax.axhline(boundary, color="#0f172a", linestyle="--", linewidth=2.0)
            ax.text(len(winds) - 0.52, boundary + 0.06, ">25 deg Steep Zone", ha="right", va="bottom", fontsize=8, color="#0f172a", fontweight="bold")

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Mission Success Rate (%)")

    # Panel (c): V* breakeven across verified table4 kappa scenarios (CRF+m = 0.199)
    kappas = sorted(exp3_df["kappa_yuan_km"].unique())
    fees = sorted(exp3_df["F_yuan"].unique())
    f_mid = 5000.0 if 5000.0 in fees else float(fees[len(fees) // 2])
    f_lo, f_hi = float(min(fees)), float(max(fees))

    def _pick_cond(slope_target: float, wind_target: float, mode: str) -> pd.DataFrame:
        sub_m = exp3_df[exp3_df["control_mode"] == mode]
        s_pick = float(sub_m["target_slope_deg"].unique()[np.argmin(np.abs(sub_m["target_slope_deg"].unique() - slope_target))])
        sub_s = sub_m[sub_m["target_slope_deg"] == s_pick]
        w_pick = float(sub_s["wind_speed_ms"].unique()[np.argmin(np.abs(sub_s["wind_speed_ms"].unique() - wind_target))])
        return sub_s[sub_s["wind_speed_ms"] == w_pick]

    r_mod = _pick_cond(15.0, 5.0, "anti_swing")
    r_steep = _pick_cond(25.0, 9.0, "anti_swing")

    bar_configs = [
        ("whitebox_v2 (L=1 km)", r_mod, "Vstar_whitebox_1km_t_yr", "#334155"),
        ("Anti-Swing 15 deg, 5 m/s (L=1 km)", r_mod, "Vstar_1km_t_yr", "#0284c7"),
        ("Anti-Swing 25 deg, 9 m/s (L=1 km)", r_steep, "Vstar_1km_t_yr", "#dc2626"),
        ("Anti-Swing 25 deg (Switchback L_route)", r_steep, "Vstar_route_t_yr", "#7c3aed"),
    ]

    xk = np.arange(len(kappas))
    bw = 0.19
    boff = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]

    max_top = 100.0
    min_bot = 1e9
    for idx_b, (label, df_src, col_name, color) in enumerate(bar_configs):
        mids, err_lo, err_hi = [], [], []
        for k in kappas:
            sub_k = df_src[df_src["kappa_yuan_km"] == k]
            v_m = float(sub_k.loc[sub_k["F_yuan"] == f_mid, col_name].iloc[0])
            v_l = float(sub_k.loc[sub_k["F_yuan"] == f_lo, col_name].iloc[0])
            v_h = float(sub_k.loc[sub_k["F_yuan"] == f_hi, col_name].iloc[0])
            mids.append(v_m)
            err_lo.append(max(0.0, v_m - v_l))
            err_hi.append(max(0.0, v_h - v_m))
            max_top = max(max_top, v_h)
            min_bot = min(min_bot, max(v_l, 1.0))
        bars = ax3.bar(
            xk + boff[idx_b],
            mids,
            yerr=[err_lo, err_hi],
            width=bw,
            color=color,
            alpha=0.88,
            capsize=3.0,
            error_kw={"elinewidth": 1.1, "ecolor": "#0f172a"},
            label=label,
        )
        for b, v_m in zip(bars, mids):
            ax3.text(
                b.get_x() + b.get_width() / 2.0,
                v_m * 0.72,
                f"{v_m:.0f}",
                ha="center",
                va="center",
                fontsize=7.2,
                color="white",
                fontweight="bold",
            )

    crf_val = float(exp3_df["crf_plus_m"].iloc[0]) if "crf_plus_m" in exp3_df.columns else 0.199
    ax3.set_yscale("log")
    ax3.set_ylim(bottom=max(10.0, min_bot * 0.55), top=max_top * 2.8)
    ax3.set_xticks(xk)
    ax3.set_xticklabels([f"{k/1000:.1f}k" if (k % 1000) else f"{int(k/1000)}k" for k in kappas])
    ax3.set_xlabel(f"Road Capex kappa (yuan/km; CRF+m={crf_val:.3f}, F=0..20k)")
    ax3.set_ylabel("Breakeven Volume V* (tonnes/year, log)")
    ax3.set_title("(c) Physics-Adjusted V* Economic Thresholds")
    ax3.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Operational Envelope (>25 deg Degradation) & Physics-Adjusted Economic Breakeven (Zhushan v2.1)", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    exp1_out: Dict[str, Any],
    baseline_telemetry: Union[pd.DataFrame, Sequence[Any]],
    antiswing_telemetry: Union[pd.DataFrame, Sequence[Any]],
    exp2_df: pd.DataFrame,
    exp3_df: pd.DataFrame,
    full_v2_stats: Optional[Dict[str, Any]] = None,
    audit: Optional[Dict[str, Any]] = None,
    figures_dir: str = FIGURES_DIR,
) -> Dict[str, Path]:
    """Render all 4 Zhushan v2.1 figures into figures_dir and return output paths."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return {
        "fig1": plot_fig1_v2_track_and_duration(exp1_out, audit=audit, output_path=str(fig_dir / "fig1_v2_track_and_duration_validation.png")),
        "fig2": plot_fig2_v2_battery_and_slope_direction(exp1_out, full_v2_stats=full_v2_stats, output_path=str(fig_dir / "fig2_v2_battery_and_slope_direction.png")),
        "fig3": plot_fig3_antiswing_timeseries(baseline_telemetry, antiswing_telemetry, output_path=str(fig_dir / "fig3_antiswing_timeseries.png")),
        "fig4": plot_fig4_slope_wind_envelope_and_vstar(exp2_df, exp3_df, output_path=str(fig_dir / "fig4_slope_wind_envelope_and_vstar.png")),
    }
