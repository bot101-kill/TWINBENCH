"""Seeded multi-regime benchmark runner, regression diff, and diagnostic analyzer."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from twinbench.eval.policies import build_policy_registry
from twinbench.eval.stats import paired_bootstrap_diff, sim_predictivity_metrics, wilson_ci
from twinbench.eval.tasks import run_task_episode
from twinbench.sim.embodiment import ArmModelSpec, EmbodimentSpec, default_repo_root
from twinbench.sim.mjcf_builder import PhysicsOverrides
from twinbench.sysid.plant import SysIDConfig


def load_eval_protocol(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else default_repo_root() / "configs" / "eval_protocol.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _sample_regime_physics(
    regime: str,
    arm: ArmModelSpec,
    sysid_cfg: SysIDConfig,
    protocol: dict[str, Any],
    seed: int,
) -> tuple[PhysicsOverrides | None, np.ndarray, int, float]:
    """Return (PhysicsOverrides, zero_offset_rad, latency_steps, encoder_noise_std)."""
    if regime == "nominal_sim":
        return None, np.zeros(arm.dof, dtype=np.float64), 0, 0.0
    if regime == "physical_twin":
        return (
            sysid_cfg.true_overrides,
            sysid_cfg.true_zero_offset_rad.copy(),
            sysid_cfg.control_latency_steps,
            sysid_cfg.encoder_noise_std_rad,
        )
    if regime == "domain_randomized_sim":
        dr = protocol["domain_randomization"]
        rng = np.random.default_rng(seed + 777)
        ov = PhysicsOverrides(
            damping_scale=rng.uniform(*dr["damping_scale_range"], size=arm.dof),
            armature_scale=rng.uniform(*dr["armature_scale_range"], size=arm.dof),
            frictionloss_scale=rng.uniform(*dr["frictionloss_scale_range"], size=arm.dof),
            motor_gain_scale=rng.uniform(*dr["motor_gain_range"], size=arm.dof),
            payload_mass_delta_kg=float(rng.uniform(0.0, 0.35)),
            obj_mass_scale=float(rng.uniform(*dr["obj_mass_scale_range"])),
            obj_friction_scale=float(rng.uniform(*dr["obj_friction_scale_range"])),
        )
        zero_off = rng.uniform(-0.028, 0.028, size=arm.dof)
        lat = int(rng.choice(dr["latency_steps_choices"]))
        return ov, zero_off, lat, 0.0012
    raise ValueError(f"Unknown physics regime: {regime}")


def run_benchmark_suite(
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    sysid_cfg: SysIDConfig,
    sysid_params: dict[str, Any] | None = None,
    protocol_path: str | Path | None = None,
    episodes_per_cell: int | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full (task x regime x policy x paired-seed) evaluation matrix with diagnostics."""
    protocol = load_eval_protocol(protocol_path)
    policies = build_policy_registry()
    n_eps = int(episodes_per_cell if episodes_per_cell is not None else protocol["episodes_per_cell"])
    base_seed = int(protocol["seed"])
    tasks = [t["name"] for t in protocol["tasks"]]
    regimes = list(protocol["regimes"])
    policy_names = list(protocol["policies"])

    records: list[dict[str, Any]] = []
    for task in tasks:
        for regime in regimes:
            for pname in policy_names:
                pspec = policies[pname]
                for ep_i in range(n_eps):
                    ep_seed = base_seed + ep_i * 17
                    ov, z_off, lat, noise = _sample_regime_physics(regime, arm, sysid_cfg, protocol, ep_seed)
                    outcome = run_task_episode(
                        task=task,
                        embodiment=embodiment,
                        arm=arm,
                        policy_spec=pspec,
                        regime=regime,
                        overrides=ov,
                        zero_offset_rad=z_off,
                        latency_steps=lat,
                        encoder_noise_std=noise,
                        sysid_params=sysid_params,
                        seed=ep_seed,
                        sim_dt_s=float(protocol["sim_dt_s"]),
                        control_rate_hz=float(protocol["control_rate_hz"]),
                    )
                    records.append(asdict(outcome))

    df = pd.DataFrame(records)

    # Aggregate table with Wilson 95% CIs
    cell_summary: list[dict[str, Any]] = []
    for (task, regime, policy), g in df.groupby(["task", "regime", "policy"], sort=False):
        s_cnt = int(g["success"].sum())
        tot = int(len(g))
        p, lo, hi = wilson_ci(s_cnt, tot)
        cell_summary.append(
            {
                "task": task,
                "regime": regime,
                "policy": policy,
                "successes": s_cnt,
                "trials": tot,
                "success_rate": round(p, 4),
                "ci95_low": round(lo, 4),
                "ci95_high": round(hi, 4),
                "tracking_rmse_m": round(float(g["tracking_rmse_m"].mean()), 5),
                "final_error_m": round(float(g["final_error_m"].mean()), 5),
                "smoothness_jerk": round(float(g["smoothness_jerk"].mean()), 2),
                "saturation_ratio": round(float(g["saturation_ratio"].mean()), 4),
            }
        )
    cell_df = pd.DataFrame(cell_summary)

    # Overall policy performance per regime
    overall_by_regime: list[dict[str, Any]] = []
    for regime in regimes:
        for policy in policy_names:
            sub = df[(df["regime"] == regime) & (df["policy"] == policy)]
            p, lo, hi = wilson_ci(int(sub["success"].sum()), int(len(sub)))
            overall_by_regime.append(
                {
                    "regime": regime,
                    "policy": policy,
                    "success_rate": round(p, 4),
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                    "tracking_rmse_m": round(float(sub["tracking_rmse_m"].mean()), 5),
                }
            )
    overall_df = pd.DataFrame(overall_by_regime)

    # Sim-to-real predictivity (nominal vs DR vs real proxy)
    real_vec = np.array(
        [float(overall_df[(overall_df["regime"] == "physical_twin") & (overall_df["policy"] == p)]["success_rate"].iloc[0]) for p in policy_names]
    )
    nom_vec = np.array(
        [float(overall_df[(overall_df["regime"] == "nominal_sim") & (overall_df["policy"] == p)]["success_rate"].iloc[0]) for p in policy_names]
    )
    dr_vec = np.array(
        [float(overall_df[(overall_df["regime"] == "domain_randomized_sim") & (overall_df["policy"] == p)]["success_rate"].iloc[0]) for p in policy_names]
    )
    predictivity = {
        "nominal_sim_vs_twin": sim_predictivity_metrics(nom_vec, real_vec),
        "domain_randomized_vs_twin": sim_predictivity_metrics(dr_vec, real_vec),
    }

    # Paired bootstrap & McNemar checkpoint comparisons on the physical twin
    comparisons: dict[str, Any] = {}
    twin_df = df[df["regime"] == "physical_twin"].sort_values(["task", "seed"])
    for cand, ref in [
        ("pi_v2_sysid_comp", "pi_v0_nominal_pd"),
        ("pi_v2_sysid_comp", "pi_v1_grav_comp"),
        ("pi_v3_regressed", "pi_v2_sysid_comp"),
    ]:
        a = twin_df[twin_df["policy"] == cand]["success"].to_numpy(dtype=int)
        b = twin_df[twin_df["policy"] == ref]["success"].to_numpy(dtype=int)
        comparisons[f"{cand}_vs_{ref}_on_twin"] = paired_bootstrap_diff(a, b, seed=42)

    # Failure mode taxonomy across policies in physical_twin
    fail_tax: dict[str, dict[str, int]] = {}
    for policy in policy_names:
        sub = df[(df["regime"] == "physical_twin") & (df["policy"] == policy) & (~df["success"])]
        counts = sub["failure_mode"].value_counts().to_dict()
        fail_tax[policy] = {str(k): int(v) for k, v in counts.items()}

    # Automated regression alert
    reg_diff = comparisons["pi_v3_regressed_vs_pi_v2_sysid_comp_on_twin"]
    regression_alerts = []
    if reg_diff["mean_diff"] < -0.10:
        regression_alerts.append(
            {
                "candidate": "pi_v3_regressed",
                "baseline": "pi_v2_sysid_comp",
                "delta_success_rate": reg_diff["mean_diff"],
                "mcnemar_p_value": reg_diff["mcnemar_p_value"],
                "top_failure_modes": fail_tax.get("pi_v3_regressed", {}),
                "status": "REGRESSION_FLAGGED",
            }
        )

    summary = {
        "episodes_per_cell": n_eps,
        "total_episodes": int(len(df)),
        "overall_by_regime": overall_by_regime,
        "cell_summary": cell_summary,
        "sim_predictivity": predictivity,
        "paired_comparisons_physical_twin": comparisons,
        "failure_taxonomy_physical_twin": fail_tax,
        "regression_alerts": regression_alerts,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "episodes.csv", index=False)
        cell_df.to_csv(out / "benchmark_cells.csv", index=False)
        (out / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
