"""Publication-grade Matplotlib figures and standalone self-contained HTML report builder."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Clean academic/engineering color palette
NAVY = "#1E293B"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def generate_all_plots(artifacts_dir: str | Path) -> dict[str, Path]:
    """Generate all diagnostic figures from computed JSON/NPZ/CSV artifacts."""
    _setup_style()
    art = Path(artifacts_dir)
    res_dir = art / "results"
    plot_dir = art / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plots: dict[str, Path] = {}

    # 1. Workspace Mounting Geometry Study (2-panel: Heatmap + Shared Workspace Cloud)
    ws_json = res_dir / "workspace_study.json"
    if ws_json.exists():
        ws = json.loads(ws_json.read_text(encoding="utf-8"))
        spacings = ws["spacings_m"]
        tilts = ws["tilts_deg"]
        grid_vol = np.zeros((len(tilts), len(spacings)))
        grid_score = np.zeros((len(tilts), len(spacings)))
        grid_col = np.zeros((len(tilts), len(spacings)))
        for row in ws["grid_results"]:
            i = tilts.index(row["mount_tilt_deg"])
            j = spacings.index(row["shoulder_spacing_m"])
            grid_vol[i, j] = row["shared_volume_l"]
            grid_score[i, j] = row["design_score"]
            grid_col[i, j] = row["collision_rate"] * 100.0

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
        for ax, data, title, cmap, fmt in [
            (axes[0], grid_vol, "Shared Workspace Volume (L)", "Blues", "{:.1f}"),
            (axes[1], grid_col, "Inter-Arm Collision Risk (%)", "OrRd", "{:.1f}%"),
            (axes[2], grid_score, "Composite Design Score", "viridis", "{:.2f}"),
        ]:
            im = ax.imshow(data, aspect="auto", cmap=cmap, origin="lower")
            ax.set_xticks(range(len(spacings)))
            ax.set_xticklabels([f"{s:.2f}m" for s in spacings])
            ax.set_yticks(range(len(tilts)))
            ax.set_yticklabels([f"{t:.0f}°" for t in tilts])
            ax.set_xlabel("Shoulder Spacing (m)")
            ax.set_ylabel("Mount Forward Tilt")
            ax.set_title(title)
            ax.grid(False)
            vmin, vmax = float(data.min()), float(data.max())
            for r in range(len(tilts)):
                for c in range(len(spacings)):
                    val = data[r, c]
                    norm = (val - vmin) / max(vmax - vmin, 1e-8)
                    txt_color = "white" if (norm > 0.62 and cmap != "viridis") or (cmap == "viridis" and norm < 0.45) else "#0F172A"
                    ax.text(c, r, fmt.format(val), ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
            fig.colorbar(im, ax=ax, shrink=0.82)
        fig.suptitle("Bimanual Mounting Geometry & Workspace Tradeoff Sweep", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        p = plot_dir / "workspace_heatmap.png"
        fig.savefig(p, dpi=155, bbox_inches="tight")
        plt.close(fig)
        plots["workspace_heatmap"] = p

    # 2. System Identification Validation Trace & Parameter Recovery
    sysid_json = res_dir / "sysid_report.json"
    sysid_npz = res_dir / "sysid_val_traces.npz"
    if sysid_json.exists() and sysid_npz.exists():
        sr = json.loads(sysid_json.read_text(encoding="utf-8"))
        tr = np.load(sysid_npz)
        t = tr["t"]
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8), sharex=True)
        j_names = [row["joint"] for row in sr["parameter_recovery_table"]]
        show_joints = [0, 1, 2, 4]
        for ax, j in zip(axes.ravel(), show_joints):
            ax.plot(t, tr["q_meas"][:, j], color="#0F172A", lw=2.0, label="Physical Twin (noisy)")
            ax.plot(t, tr["q_nominal"][:, j], color=RED, lw=1.4, ls="--", alpha=0.85, label="Nominal Sim")
            ax.plot(t, tr["q_sysid"][:, j], color=TEAL, lw=1.7, ls="-.", label="Identified Twin (SysID)")
            ax.set_title(f"Held-out Validation: {j_names[j]}")
            ax.set_ylabel("Joint Angle (rad)")
            if j in (2, 4):
                ax.set_xlabel("Time (s)")
        axes[0, 0].legend(loc="upper right", fontsize=8.5)
        red_pct = sr["validation_metrics"]["val_rmse_reduction_pct"]
        fig.suptitle(
            f"Sim-as-Real System Identification — Held-out RMSE Reduction: {red_pct:.1f}%",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        p = plot_dir / "sysid_validation.png"
        fig.savefig(p, dpi=155, bbox_inches="tight")
        plt.close(fig)
        plots["sysid_validation"] = p

        # Parameter recovery bar chart with 95% CIs
        rows = sr["parameter_recovery_table"]
        x = np.arange(len(rows))
        w = 0.35
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))
        t_damp = [r["true_damping_scale"] for r in rows]
        e_damp = [r["est_damping_scale"] for r in rows]
        c_damp = [r["ci95_damping_scale"] for r in rows]
        axes[0].bar(x - w / 2, t_damp, w, color=NAVY, label="Hidden Twin (True)")
        axes[0].bar(x + w / 2, e_damp, w, color=TEAL, yerr=c_damp, capsize=3, label="SysID Estimate (±95% CI)")
        axes[0].axhline(1.0, color=RED, ls=":", lw=1.2, label="Nominal (1.0)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([r["joint"].replace("_", "\n") for r in rows], fontsize=8.5)
        axes[0].set_ylim(0.0, 1.98)
        axes[0].set_ylabel("Damping Scale Factor")
        axes[0].set_title("Per-Joint Viscous Damping Recovery")
        axes[0].legend(loc="upper right", fontsize=8, ncol=2)

        t_off = [r["true_zero_offset_rad"] * 1000.0 for r in rows]
        e_off = [r["est_zero_offset_rad"] * 1000.0 for r in rows]
        c_off = [r["ci95_zero_offset_rad"] * 1000.0 for r in rows]
        axes[1].bar(x - w / 2, t_off, w, color=NAVY, label="Hidden Twin (True)")
        axes[1].bar(x + w / 2, e_off, w, color=BLUE, yerr=c_off, capsize=3, label="SysID Estimate (±95% CI)")
        axes[1].axhline(0.0, color=RED, ls=":", lw=1.2, label="Nominal (0)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([r["joint"].replace("_", "\n") for r in rows], fontsize=8.5)
        axes[1].set_ylim(-28.0, 33.0)
        axes[1].set_ylabel("Zero-Offset Bias (mrad)")
        axes[1].set_title("Encoder Zero-Offset Calibration Recovery")
        axes[1].legend(loc="upper right", fontsize=8)
        fig.suptitle("SysID Parameter Recovery vs Hidden Ground Truth", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        p2 = plot_dir / "sysid_params.png"
        fig.savefig(p2, dpi=155, bbox_inches="tight")
        plt.close(fig)
        plots["sysid_params"] = p2

    # 3. Sim-to-Real Policy Benchmark Matrix + Failure Taxonomy
    bm_json = res_dir / "benchmark_summary.json"
    if bm_json.exists():
        bm = json.loads(bm_json.read_text(encoding="utf-8"))
        policies = ["pi_v0_nominal_pd", "pi_v1_grav_comp", "pi_v2_sysid_comp", "pi_v3_regressed"]
        short_p = ["v0\nNominal PD", "v1\nGrav Comp", "v2\nSysID Comp", "v3\nRegressed"]
        regimes = ["nominal_sim", "domain_randomized_sim", "physical_twin"]
        reg_labels = ["Nominal Sim", "Domain-Rand Sim", "Hidden Physical Twin"]
        reg_colors = [BLUE, AMBER, TEAL]

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
        x = np.arange(len(policies))
        width = 0.25
        for idx_r, (reg, rlab, rcol) in enumerate(zip(regimes, reg_labels, reg_colors)):
            vals, err_lo, err_hi = [], [], []
            for pol in policies:
                row = next(r for r in bm["overall_by_regime"] if r["regime"] == reg and r["policy"] == pol)
                vals.append(row["success_rate"] * 100.0)
                err_lo.append((row["success_rate"] - row["ci95_low"]) * 100.0)
                err_hi.append((row["ci95_high"] - row["success_rate"]) * 100.0)
            axes[0].bar(
                x + (idx_r - 1) * width,
                vals,
                width,
                color=rcol,
                yerr=[err_lo, err_hi],
                capsize=3,
                label=rlab,
                edgecolor="white",
            )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(short_p, fontsize=9)
        axes[0].set_ylim(0, 112)
        axes[0].set_ylabel("Task Success Rate (%) ± Wilson 95% CI")
        axes[0].set_title(f"Sim-to-Real Success Matrix (N={bm['total_episodes']} episodes)")
        axes[0].legend(loc="upper right", fontsize=8.5)

        # Stacked failure taxonomy on Physical Twin
        ft = bm["failure_taxonomy_physical_twin"]
        all_modes = sorted({m for d in ft.values() for m in d.keys()})
        mode_colors = [RED, AMBER, "#7C3AED", "#0284C7", "#EC4899", "#475569", "#16A34A"]
        bottom = np.zeros(len(policies))
        if all_modes:
            for m_i, mode in enumerate(all_modes):
                counts = np.array([ft.get(pol, {}).get(mode, 0) for pol in policies], dtype=float)
                axes[1].bar(
                    x,
                    counts,
                    width=0.55,
                    bottom=bottom,
                    color=mode_colors[m_i % len(mode_colors)],
                    label=mode.replace("_", " "),
                )
                bottom += counts
            axes[1].set_ylim(0, max(float(bottom.max()) * 1.28, 5.0))
            axes[1].legend(loc="upper left", fontsize=7.8)
        else:
            axes[1].text(0.5, 0.5, "No failures recorded", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_p, fontsize=9)
        axes[1].set_ylabel("Failed Episodes (Physical Twin)")
        axes[1].set_title("Failure Mode Taxonomy on Physical Twin")

        fig.suptitle("Closed-Loop Manipulation Policy Evaluation & Diagnostics", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        p3 = plot_dir / "benchmark_summary.png"
        fig.savefig(p3, dpi=155, bbox_inches="tight")
        plt.close(fig)
        plots["benchmark_summary"] = p3

        # Per-task heatmap on Physical Twin
        tasks = ["reach_track", "pick_place", "bimanual_lift"]
        mat = np.zeros((len(tasks), len(policies)))
        for ti, tk in enumerate(tasks):
            for pi, pol in enumerate(policies):
                row = next(r for r in bm["cell_summary"] if r["task"] == tk and r["regime"] == "physical_twin" and r["policy"] == pol)
                mat[ti, pi] = row["success_rate"] * 100.0
        fig, ax = plt.subplots(figsize=(8.6, 3.6))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels([p.replace("_", "\n") for p in policies], fontsize=9)
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels(["Reach & Track", "Pick & Place", "Bimanual Lift"], fontsize=9.5)
        # Prettier x-tick labels
        ax.set_xticklabels(["v0\nNominal PD", "v1\nGrav Comp", "v2\nSysID Comp", "v3\nRegressed"], fontsize=9.5)
        ax.grid(False)
        for ti in range(len(tasks)):
            for pi in range(len(policies)):
                v = mat[ti, pi]
                ax.text(pi, ti, f"{v:.0f}%", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=11)
        ax.set_title("Per-Task Success Rate (%) — Hidden Physical Twin Regime")
        fig.colorbar(im, ax=ax, shrink=0.85, label="Success %")
        fig.tight_layout()
        p4 = plot_dir / "task_heatmap_twin.png"
        fig.savefig(p4, dpi=155, bbox_inches="tight")
        plt.close(fig)
        plots["task_heatmap_twin"] = p4

    return plots


def _img_data_uri(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html_report(artifacts_dir: str | Path, out_html: str | Path | None = None) -> Path:
    """Build a standalone, self-contained HTML report (zero external CDN requests)."""
    art = Path(artifacts_dir)
    res_dir = art / "results"
    plot_dir = art / "plots"
    rel_gate = art / "releases" / "v1.0.0" / "snapshot_gate_report.json"

    parity = json.loads((res_dir / "parity_report.json").read_text(encoding="utf-8")) if (res_dir / "parity_report.json").exists() else {}
    ws = json.loads((res_dir / "workspace_study.json").read_text(encoding="utf-8")) if (res_dir / "workspace_study.json").exists() else {}
    sysid = json.loads((res_dir / "sysid_report.json").read_text(encoding="utf-8")) if (res_dir / "sysid_report.json").exists() else {}
    bm = json.loads((res_dir / "benchmark_summary.json").read_text(encoding="utf-8")) if (res_dir / "benchmark_summary.json").exists() else {}
    ingest = json.loads((art / "harmonized" / "ingestion_summary.json").read_text(encoding="utf-8")) if (art / "harmonized" / "ingestion_summary.json").exists() else {}
    gate = json.loads(rel_gate.read_text(encoding="utf-8")) if rel_gate.exists() else {}
    audit = json.loads((res_dir / "corruption_audit.json").read_text(encoding="utf-8")) if (res_dir / "corruption_audit.json").exists() else []

    plots_html = ""
    for fname, cap in [
        ("scene_pick_place.png", "MuJoCo EGL Render — Bimanual Tabletop Rig (Pick & Place Scene)"),
        ("scene_bimanual_lift.png", "MuJoCo EGL Render — Bimanual Coordinated Lift Scene"),
    ]:
        p = plot_dir / fname
        if p.exists():
            plots_html += f'<figure class="card"><img src="{_img_data_uri(p)}" alt="{html.escape(cap)}"/><figcaption>{html.escape(cap)}</figcaption></figure>'

    def _fig(fname: str, cap: str) -> str:
        p = plot_dir / fname
        if not p.exists():
            return ""
        return f'<figure class="wide-fig"><img src="{_img_data_uri(p)}" alt="{html.escape(cap)}"/><figcaption>{html.escape(cap)}</figcaption></figure>'

    # Key KPIs
    fk_err_mm = parity.get("max_fk_pos_error_m", 0.0) * 1000.0
    sysid_red = sysid.get("validation_metrics", {}).get("val_rmse_reduction_pct", 0.0)
    dqs = gate.get("dqs_score", 0.0)
    gate_dec = gate.get("decision", "N/A")
    rho_dr = bm.get("sim_predictivity", {}).get("domain_randomized_vs_twin", {}).get("spearman_rho", 0.0)
    rho_nom = bm.get("sim_predictivity", {}).get("nominal_sim_vs_twin", {}).get("spearman_rho", 0.0)
    n_bugs_caught = sum(1 for r in audit if r.get("rejected"))
    best_ws = ws.get("optimal_config", {})

    # Paired bootstrap comparison rows
    comp_rows = ""
    for name, c in bm.get("paired_comparisons_physical_twin", {}).items():
        sig = "Significant (p < 0.05)" if c["mcnemar_p_value"] < 0.05 else "Not sig."
        comp_rows += (
            f"<tr><td><code>{html.escape(name)}</code></td>"
            f"<td>{c['mean_diff']*100:+.1f}%</td>"
            f"<td>[{c['ci95_low']*100:+.1f}%, {c['ci95_high']*100:+.1f}%]</td>"
            f"<td>{c['a_only_wins']} / {c['b_only_wins']}</td>"
            f"<td>{c['mcnemar_p_value']:.4f} ({sig})</td></tr>"
        )

    # Corruption audit rows
    audit_rows = ""
    for r in audit:
        badge = '<span class="badge pass">REJECTED ✓</span>' if r["rejected"] else '<span class="badge fail">MISSED ✗</span>'
        audit_rows += (
            f"<tr><td><code>{html.escape(r['corruption'])}</code></td>"
            f"<td>{badge}</td>"
            f"<td>{r['dqs']:.1f}</td>"
            f"<td>{html.escape(r['first_failure'])}</td></tr>"
        )

    # SysID param recovery rows
    sysid_rows = ""
    for r in sysid.get("parameter_recovery_table", []):
        sysid_rows += (
            f"<tr><td><code>{html.escape(r['joint'])}</code></td>"
            f"<td>{r['true_damping_scale']:.2f} vs <b>{r['est_damping_scale']:.2f}</b> (±{r['ci95_damping_scale']:.2f})</td>"
            f"<td>{r['true_friction_scale']:.2f} vs <b>{r['est_friction_scale']:.2f}</b></td>"
            f"<td>{r['true_motor_gain']:.2f} vs <b>{r['est_motor_gain']:.2f}</b></td>"
            f"<td>{r['true_zero_offset_rad']*1000:+.1f} vs <b>{r['est_zero_offset_rad']*1000:+.1f}</b> mrad</td></tr>"
        )

    reg_alert_html = ""
    for al in bm.get("regression_alerts", []):
        reg_alert_html += (
            f'<div class="alert">⚠ <b>Automated Regression Gate Triggered:</b> '
            f'<code>{html.escape(al["candidate"])}</code> dropped <b>{al["delta_success_rate"]*100:+.1f}%</b> '
            f'vs <code>{html.escape(al["baseline"])}</code> (McNemar p = {al["mcnemar_p_value"]:.4f}). '
            f'Top failure modes: <code>{html.escape(json.dumps(al["top_failure_modes"]))}</code></div>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>TwinBench — Data, SysID & Sim-to-Real Evaluation Report</title>
<style>
  :root {{
    --bg: #f1f5f9; --card: #ffffff; --text: #0f172a; --muted: #475569;
    --line: #e2e8f0; --blue: #2563eb; --teal: #0d9488; --amber: #d97706; --red: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 60px; }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: white;
            padding: 28px 32px; border-radius: 14px; margin-bottom: 22px; }}
  header h1 {{ margin: 0 0 6px; font-size: 28px; letter-spacing: -0.02em; }}
  header p {{ margin: 0; opacity: 0.88; font-size: 14.5px; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
  .pill {{ background: rgba(255,255,255,0.14); padding: 4px 10px; border-radius: 999px; font-size: 12px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; }}
  .kpi .lbl {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }}
  .kpi .val {{ font-size: 25px; font-weight: 800; margin-top: 4px; color: #0f172a; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  section {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 22px 24px; margin-bottom: 20px; }}
  h2 {{ margin: 0 0 12px; font-size: 19px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .renders {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  figure.card, figure.wide-fig {{ margin: 10px 0 0; }}
  figure img {{ width: 100%; border-radius: 8px; border: 1px solid var(--line); display: block; }}
  figcaption {{ font-size: 12px; color: var(--muted); margin-top: 6px; text-align: center; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); }}
  th {{ background: #f8fafc; font-weight: 700; color: #334155; font-size: 12px; text-transform: uppercase; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .alert {{ background: #fef3c7; border-left: 4px solid var(--amber); padding: 12px 14px; border-radius: 6px; font-size: 13px; margin-bottom: 12px; }}
  .disclaimer {{ background: #eff6ff; border-left: 4px solid var(--blue); padding: 12px 16px; border-radius: 6px; font-size: 13px; margin-bottom: 20px; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  @media (max-width: 760px) {{ .renders {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>TwinBench — End-to-End Report</h1>
    <p>Closed-Loop Data Harmonization, System Identification, Cross-Platform Asset Parity &amp; Sim-to-Real Evaluation Framework for Bimanual Manipulation</p>
    <div class="pill-row">
      <span class="pill">MuJoCo {html.escape(parity.get("status", "PASS"))} Parity</span>
      <span class="pill">Target Role: Robotics System Research Scientist</span>
      <span class="pill">Sim-as-Real Digital Twin (CPU Only)</span>
      <span class="pill">Snapshot Gate: {html.escape(gate_dec)}</span>
    </div>
  </header>

  <div class="disclaimer">
    <b>Methodology Transparency:</b> All metrics in this report are computed from live headless MuJoCo physics executions (no synthetic mock tables).
    Because physical robot hardware is not attached in this CPU environment, the "physical twin" is a perturbed MuJoCo plant with hidden friction, damping, armature, motor-gain, payload-mass, zero-offset bias, encoder noise, and control latency. The architecture isolates hardware plugs cleanly so real arm logs and Isaac Sim USD imports drop in directly.
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">MJCF ↔ URDF FK Parity</div><div class="val">{fk_err_mm:.4f} mm</div><div class="sub">Max error across {parity.get("num_fk_samples", 0)} poses</div></div>
    <div class="kpi"><div class="lbl">SysID Held-Out RMSE Drop</div><div class="val">{sysid_red:.1f}%</div><div class="sub">Latency est: {sysid.get("estimated_latency_steps", 0)} / {sysid.get("true_latency_steps", 0)} steps</div></div>
    <div class="kpi"><div class="lbl">Dataset Quality Score</div><div class="val">{dqs:.1f} / 100</div><div class="sub">{ingest.get("total_episodes", 0)} eps · {ingest.get("total_frames", 0)} frames</div></div>
    <div class="kpi"><div class="lbl">Corruptions Caught</div><div class="val">{n_bugs_caught} / {len(audit)}</div><div class="sub">Snapshot release gate stress test</div></div>
    <div class="kpi"><div class="lbl">Sim-to-Real Rank ρ</div><div class="val">{rho_dr:.2f} / {rho_nom:.2f}</div><div class="sub">Domain-Rand vs Nominal Spearman ρ</div></div>
  </div>

  <section>
    <h2>1. Simulated Bimanual Scenes &amp; Cross-Platform Asset Parity</h2>
    <p>Canonical 6-DOF anthropomorphic arm with spherical wrist + parallel-jaw gripper generated parametrically from <code>configs/embodiment_registry.yaml</code> into both MuJoCo MJCF and ROS/Isaac-ready URDF. Max mass error: <code>{parity.get("max_mass_error_kg", 0):.2e} kg</code>, max Jacobian error: <code>{parity.get("max_jacobian_entry_error", 0):.2e}</code>, inertia triangle inequality: <b>{parity.get("inertia_triangle_inequality_ok", False)}</b>.</p>
    <div class="renders">{plots_html}</div>
  </section>

  <section>
    <h2>2. Bimanual Mounting Geometry &amp; Workspace Tradeoff Study</h2>
    <p>Paired Monte Carlo sweep ({ws.get("samples_per_arm", 0)} samples/arm) across shoulder spacing and forward mount tilt measuring shared tabletop volume (L), Yoshikawa manipulability, and inter-arm collision risk. Selected optimum: <b>spacing = {best_ws.get("shoulder_spacing_m", 0):.2f} m, tilt = {best_ws.get("mount_tilt_deg", 0):.0f}°</b> (shared volume = <b>{best_ws.get("shared_volume_l", 0):.1f} L</b>, collision risk = <b>{best_ws.get("collision_rate", 0)*100:.1f}%</b>, mean manipulability = <b>{best_ws.get("mean_manipulability", 0):.4f}</b>).</p>
    {_fig("workspace_heatmap.png", "Shoulder spacing vs forward mount tilt Pareto metrics across shared manipulation volume.")}
  </section>

  <section>
    <h2>3. Two-Stage System Identification (Digital Twin Recovery)</h2>
    <p>Stage 1 solves a per-joint linear-in-parameters inverse-dynamics regressor (mean column-normalized condition number κ = <b>{sysid.get("stage1_regressor", {}).get("mean_condition_number", 0):.1f}</b>) for motor gain, damping, armature, and Coulomb friction. Stage 2 polishes damping, friction, motor gain, zero-offset bias, and end-effector payload (<b>true {sysid.get("true_payload_delta_kg", 0):.2f} kg vs est {sysid.get("estimated_payload_delta_kg", 0):.3f} ± {sysid.get("ci95_payload_delta_kg", 0):.3f} kg</b>) via Trust-Region Reflective closed-loop rollout optimization.</p>
    {_fig("sysid_validation.png", "Held-out trajectory prediction: hidden physical twin vs nominal sim vs SysID-identified twin.")}
    {_fig("sysid_params.png", "Recovered viscous damping scale and encoder zero-offset bias with Jacobian-based 95% confidence intervals.")}
    <table>
      <thead><tr><th>Joint</th><th>Damping Scale (True vs Est)</th><th>Friction Scale</th><th>Motor Gain</th><th>Zero Offset (True vs Est)</th></tr></thead>
      <tbody>{sysid_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>4. Multi-Source Data Pipeline &amp; Independent Snapshot Gate</h2>
    <p>Harmonized 3 heterogeneous sources (canonical 50 Hz Parquet, legacy 100 Hz HDF5 with deg/mm/ms/SE(3) rotation/xyzw/NaN dropouts, and external 30 Hz LeRobot-style Parquet with swapped wrist ordering &amp; xyzw quats) into a unified 50 Hz Parquet release (<code>v1.0.0</code>, SHA-256 content-addressed manifest). Release gate decision: <span class="badge pass">{html.escape(gate_dec)}</span> · Train/Val leakage: <b>{gate.get("split_leakage_episodes", 0)} episodes</b> · FK max round-trip error: <b>{gate.get("validation_metrics", {}).get("fk_max_pos_err_m", 0)*1000:.3f} mm</b>.</p>
    <table>
      <thead><tr><th>Injected Corruption</th><th>Gate Result</th><th>DQS</th><th>First Detected Failure</th></tr></thead>
      <tbody>{audit_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>5. Standardised Evaluation, Statistical Rigor &amp; Regression Diagnostics</h2>
    {reg_alert_html}
    {_fig("benchmark_summary.png", "Success rate across Nominal Sim, Domain-Randomized Sim, and Hidden Physical Twin with Wilson 95% CIs and failure mode breakdown.")}
    {_fig("task_heatmap_twin.png", "Per-task manipulation success matrix on the Hidden Physical Twin regime.")}
    <h3>Paired Bootstrap &amp; McNemar Significance Tests (Physical Twin)</h3>
    <table>
      <thead><tr><th>Comparison</th><th>Δ Success</th><th>95% Bootstrap CI</th><th>Wins (A / B)</th><th>McNemar p-value</th></tr></thead>
      <tbody>{comp_rows}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    target = Path(out_html) if out_html is not None else art / "report.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(doc, encoding="utf-8")
    return target
