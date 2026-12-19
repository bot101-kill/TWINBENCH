"""Command-line entry point for TwinBench end-to-end robotics workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twinbench.data.ingest import ingest_all_sources
from twinbench.data.snapshot import create_snapshot_release, run_corruption_audit
from twinbench.data.synthetic_sources import generate_raw_sources
from twinbench.data.validate import validate_dataset
from twinbench.eval.benchmark import run_benchmark_suite
from twinbench.eval.report import build_html_report, generate_all_plots
from twinbench.sim.embodiment import default_repo_root, load_registry
from twinbench.sim.mjcf_builder import export_mjcf_file
from twinbench.sim.renderer import render_scene_snapshot
from twinbench.sim.urdf_parity import export_urdf, save_parity_report, verify_asset_parity
from twinbench.sim.workspace_study import run_workspace_study
from twinbench.sysid.identify import run_sysid_pipeline
from twinbench.sysid.plant import load_sysid_config


def _art(root: Path) -> Path:
    d = root / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_check_parity(root: Path) -> dict:
    reg = load_registry(root / "configs" / "embodiment_registry.yaml")
    canon = reg.get("twin_arm_v1")
    art = _art(root)
    export_mjcf_file(art / "mjcf" / "twin_arm_v1_pick_place.xml", canon, reg.arm_model, task="pick_place")
    export_mjcf_file(art / "mjcf" / "twin_arm_v1_bimanual_lift.xml", canon, reg.arm_model, task="bimanual_lift")
    urdf_path = export_urdf(art / "urdf" / "twin_arm_v1.urdf", canon, reg.arm_model)
    rep = verify_asset_parity(canon, reg.arm_model, urdf_path, num_samples=128)
    save_parity_report(rep, art / "results" / "parity_report.json")
    print(f"[parity] {rep['status']} | max FK pos err = {rep['max_fk_pos_error_m']*1000:.5f} mm | max Jac err = {rep['max_jacobian_entry_error']:.2e}")
    return rep


def cmd_render(root: Path) -> None:
    reg = load_registry(root / "configs" / "embodiment_registry.yaml")
    canon = reg.get("twin_arm_v1")
    plot_dir = _art(root) / "plots"
    render_scene_snapshot(
        canon,
        reg.arm_model,
        task="pick_place",
        out_path=plot_dir / "scene_pick_place.png",
        q_left=np.array([-0.15, 0.65, 0.90, 0.0, 1.55, 0.0]),
        q_right=np.array([0.25, 0.55, 0.95, 0.0, 1.60, 0.0]),
    )
    render_scene_snapshot(
        canon,
        reg.arm_model,
        task="bimanual_lift",
        out_path=plot_dir / "scene_bimanual_lift.png",
        q_left=np.array([-0.08, 0.62, 0.95, 0.0, 1.55, 1.57]),
        q_right=np.array([0.08, 0.62, 0.95, 0.0, 1.55, 1.57]),
        azimuth=145.0,
        elevation=-21.0,
    )
    print("[render] Saved MuJoCo EGL snapshots to artifacts/plots/")


def cmd_workspace(root: Path, samples: int = 3500) -> dict:
    reg = load_registry(root / "configs" / "embodiment_registry.yaml")
    rep = run_workspace_study(reg.arm_model, samples_per_arm=samples, output_dir=_art(root) / "results")
    opt = rep["optimal_config"]
    print(f"[workspace] optimal spacing={opt['shoulder_spacing_m']}m tilt={opt['mount_tilt_deg']}deg vol={opt['shared_volume_l']}L col={opt['collision_rate']*100:.1f}%")
    return rep


def cmd_data_pipeline(root: Path, episodes_per_source: int = 4) -> dict:
    reg_cfg = root / "configs" / "embodiment_registry.yaml"
    sch_cfg = root / "configs" / "dataset_schema.json"
    reg = load_registry(reg_cfg)
    art = _art(root)
    generate_raw_sources(reg, art / "raw_sources", episodes_per_source=episodes_per_source)
    ing = ingest_all_sources(reg, art / "raw_sources", art / "harmonized")
    df_all = pd.read_parquet(art / "harmonized" / "harmonized_all.parquet")
    val_rep = validate_dataset(df_all, reg, schema_path=sch_cfg)
    (art / "results" / "validation_report.json").write_text(json.dumps(val_rep, indent=2), encoding="utf-8")
    gate = create_snapshot_release(
        version="v1.0.0",
        harmonized_dir=art / "harmonized",
        releases_root=art / "releases",
        registry=reg,
        registry_config_path=reg_cfg,
        schema_config_path=sch_cfg,
    )
    audit = run_corruption_audit(df_all, reg, art / "results" / "corruption_audit.json")
    n_rej = sum(1 for r in audit if r["rejected"])
    print(f"[data] {ing['total_episodes']} eps ({ing['total_frames']} frames) | DQS={val_rep['dqs_score']} | gate={gate['decision']} | corruptions caught={n_rej}/{len(audit)}")
    return {"ingest": ing, "validation": val_rep, "gate": gate, "audit": audit}


def cmd_sysid(root: Path) -> dict:
    reg = load_registry(root / "configs" / "embodiment_registry.yaml")
    scfg = load_sysid_config(root / "configs" / "sysid_config.yaml")
    rep = run_sysid_pipeline(reg.get("twin_arm_v1"), reg.arm_model, scfg, output_dir=_art(root) / "results")
    vm = rep["validation_metrics"]
    print(
        f"[sysid] val RMSE: nominal={vm['nominal_sim']['rmse_rad']:.4f} -> "
        f"sysid={vm['stage2_full_sysid']['rmse_rad']:.4f} rad ({vm['val_rmse_reduction_pct']:.1f}% reduction) | "
        f"latency est={rep['estimated_latency_steps']}/{rep['true_latency_steps']}"
    )
    return rep


def cmd_benchmark(root: Path, episodes_per_cell: int | None = None) -> dict:
    reg = load_registry(root / "configs" / "embodiment_registry.yaml")
    scfg = load_sysid_config(root / "configs" / "sysid_config.yaml")
    art = _art(root)
    sysid_json = art / "results" / "sysid_report.json"
    sysid_params = json.loads(sysid_json.read_text(encoding="utf-8"))["identified_params"] if sysid_json.exists() else None
    rep = run_benchmark_suite(
        embodiment=reg.get("twin_arm_v1"),
        arm=reg.arm_model,
        sysid_cfg=scfg,
        sysid_params=sysid_params,
        protocol_path=root / "configs" / "eval_protocol.yaml",
        episodes_per_cell=episodes_per_cell,
        output_dir=art / "results",
    )
    print(f"[benchmark] {rep['total_episodes']} episodes completed | regression alerts={len(rep['regression_alerts'])}")
    return rep


def cmd_report(root: Path) -> Path:
    art = _art(root)
    generate_all_plots(art)
    html_path = build_html_report(art)
    print(f"[report] Wrote standalone report to {html_path}")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(prog="twinbench", description="TwinBench Robotics Data, SysID & Eval CLI")
    parser.add_argument("--root", type=str, default=str(default_repo_root()), help="Repository root path")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-parity")
    sub.add_parser("render")
    ws_p = sub.add_parser("workspace-study")
    ws_p.add_argument("--samples", type=int, default=3500)
    dp_p = sub.add_parser("data-pipeline")
    dp_p.add_argument("--episodes-per-source", type=int, default=4)
    sub.add_parser("sysid")
    bm_p = sub.add_parser("benchmark")
    bm_p.add_argument("--episodes-per-cell", type=int, default=None)
    sub.add_parser("report")
    ra_p = sub.add_parser("run-all")
    ra_p.add_argument("--samples", type=int, default=3000)
    ra_p.add_argument("--episodes-per-cell", type=int, default=12)

    args = parser.parse_args()
    root = Path(args.root).resolve()

    if args.cmd == "check-parity":
        cmd_check_parity(root)
    elif args.cmd == "render":
        cmd_render(root)
    elif args.cmd == "workspace-study":
        cmd_workspace(root, samples=args.samples)
    elif args.cmd == "data-pipeline":
        cmd_data_pipeline(root, episodes_per_source=args.episodes_per_source)
    elif args.cmd == "sysid":
        cmd_sysid(root)
    elif args.cmd == "benchmark":
        cmd_benchmark(root, episodes_per_cell=args.episodes_per_cell)
    elif args.cmd == "report":
        cmd_report(root)
    elif args.cmd == "run-all":
        cmd_check_parity(root)
        cmd_render(root)
        cmd_workspace(root, samples=args.samples)
        cmd_data_pipeline(root)
        cmd_sysid(root)
        cmd_benchmark(root, episodes_per_cell=args.episodes_per_cell)
        cmd_report(root)


if __name__ == "__main__":
    main()
