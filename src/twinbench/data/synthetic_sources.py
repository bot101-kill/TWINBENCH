"""Generate realistic multi-source raw episodes (HDF5 + Parquet) with heterogeneous conventions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from twinbench.data.transforms import (
    quat_wxyz_to_xyzw,
    se3_inverse,
    transform_points,
    transform_quats_wxyz,
)
from twinbench.sim.embodiment import ArmModelSpec, EmbodimentRegistry
from twinbench.sim.urdf_parity import analytical_fk_arm


def _rollout_smooth_episode(
    arm: ArmModelSpec,
    emb_registry: EmbodimentRegistry,
    duration_s: float,
    sample_rate_hz: float,
    seed: int,
    task: str,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate_hz)) + 1
    t = np.linspace(0.0, duration_s, n, dtype=np.float64)
    canon = emb_registry.get("twin_arm_v1")

    q_base_l = np.array([-0.25, 0.50, 0.72, 0.0, 0.90, 0.0], dtype=np.float64)
    q_base_r = np.array([0.25, 0.50, 0.72, 0.0, 0.90, 0.0], dtype=np.float64)
    freqs = rng.uniform(0.25, 0.55, size=arm.dof)
    amps = np.array([0.32, 0.25, 0.30, 0.35, 0.28, 0.40], dtype=np.float64)
    phase_l = rng.uniform(0, 2 * np.pi, size=arm.dof)
    phase_r = phase_l if task == "bimanual_lift" else rng.uniform(0, 2 * np.pi, size=arm.dof)

    ql = q_base_l[None, :] + amps[None, :] * np.sin(2 * np.pi * freqs[None, :] * t[:, None] + phase_l[None, :])
    qr = q_base_r[None, :] + (amps * np.array([-1, 1, 1, -1, 1, -1]))[None, :] * np.sin(
        2 * np.pi * freqs[None, :] * t[:, None] + phase_r[None, :]
    )
    ql = np.clip(ql, arm.lower_limits * 0.8, arm.upper_limits * 0.8)
    qr = np.clip(qr, arm.lower_limits * 0.8, arm.upper_limits * 0.8)

    # Next-step joint target actions (realistic 1-step command lead)
    act_l = np.vstack([ql[1:], ql[-1:]])
    act_r = np.vstack([qr[1:], qr[-1:]])

    gl = np.where((t > 0.8) & (t < duration_s - 0.6), 0.015, 0.038)
    gr = np.where((t > 0.8) & (t < duration_s - 0.6), 0.015, 0.038)

    eef_pos_l = np.zeros((n, 3), dtype=np.float64)
    eef_quat_l = np.zeros((n, 4), dtype=np.float64)
    eef_pos_r = np.zeros((n, 3), dtype=np.float64)
    eef_quat_r = np.zeros((n, 4), dtype=np.float64)

    for k in range(n):
        pl, _, qwl, _ = analytical_fk_arm(ql[k], arm, canon.arms["left"])
        pr, _, qwr, _ = analytical_fk_arm(qr[k], arm, canon.arms["right"])
        eef_pos_l[k] = pl
        eef_quat_l[k] = qwl
        eef_pos_r[k] = pr
        eef_quat_r[k] = qwr

    reward = np.linspace(0.0, 1.0, n, dtype=np.float64)
    done = np.zeros(n, dtype=bool)
    done[-1] = True
    success = np.full(n, bool(rng.random() > 0.15), dtype=bool)
    return {
        "t": t,
        "ql": ql,
        "qr": qr,
        "gl": gl,
        "gr": gr,
        "act_l": act_l,
        "act_r": act_r,
        "eef_pos_l": eef_pos_l,
        "eef_quat_l": eef_quat_l,
        "eef_pos_r": eef_pos_r,
        "eef_quat_r": eef_quat_r,
        "reward": reward,
        "done": done,
        "success": success,
    }


def generate_raw_sources(
    registry: EmbodimentRegistry,
    output_dir: str | Path,
    episodes_per_source: int = 4,
    seed: int = 123,
) -> dict[str, Any]:
    """Create raw heterogeneous HDF5 and Parquet datasets matching the embodiment registry."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    arm = registry.arm_model
    tasks = ["reach_track", "pick_place", "bimanual_lift"]
    created: list[dict[str, Any]] = []

    # 1. Canonical Parquet source (twin_arm_v1 @ 50 Hz)
    rows_canon = []
    for i in range(episodes_per_source):
        task = tasks[i % len(tasks)]
        ep_id = f"canon_ep_{i:03d}"
        ep = _rollout_smooth_episode(arm, registry, duration_s=2.4, sample_rate_hz=50.0, seed=seed + i, task=task)
        for k in range(len(ep["t"])):
            row: dict[str, Any] = {
                "episode_id": ep_id,
                "frame_idx": int(k),
                "timestamp_s": float(ep["t"][k]),
                "task": task,
                "source_embodiment": "twin_arm_v1",
                "left_gripper_pos": float(ep["gl"][k]),
                "right_gripper_pos": float(ep["gr"][k]),
                "left_eef_x": float(ep["eef_pos_l"][k, 0]),
                "left_eef_y": float(ep["eef_pos_l"][k, 1]),
                "left_eef_z": float(ep["eef_pos_l"][k, 2]),
                "left_eef_qw": float(ep["eef_quat_l"][k, 0]),
                "left_eef_qx": float(ep["eef_quat_l"][k, 1]),
                "left_eef_qy": float(ep["eef_quat_l"][k, 2]),
                "left_eef_qz": float(ep["eef_quat_l"][k, 3]),
                "right_eef_x": float(ep["eef_pos_r"][k, 0]),
                "right_eef_y": float(ep["eef_pos_r"][k, 1]),
                "right_eef_z": float(ep["eef_pos_r"][k, 2]),
                "right_eef_qw": float(ep["eef_quat_r"][k, 0]),
                "right_eef_qx": float(ep["eef_quat_r"][k, 1]),
                "right_eef_qy": float(ep["eef_quat_r"][k, 2]),
                "right_eef_qz": float(ep["eef_quat_r"][k, 3]),
                "reward": float(ep["reward"][k]),
                "done": bool(ep["done"][k]),
                "success": bool(ep["success"][k]),
            }
            for j in range(arm.dof):
                row[f"left_qpos_{j}"] = float(ep["ql"][k, j])
                row[f"right_qpos_{j}"] = float(ep["qr"][k, j])
                row[f"left_action_{j}"] = float(ep["act_l"][k, j])
                row[f"right_action_{j}"] = float(ep["act_r"][k, j])
            rows_canon.append(row)
    p_canon = out / "twin_arm_v1_raw.parquet"
    pd.DataFrame(rows_canon).to_parquet(p_canon, index=False)
    created.append({"embodiment": "twin_arm_v1", "path": str(p_canon), "format": "parquet", "episodes": episodes_per_source})

    # 2. Legacy HDF5 source (degrees, mm, ms, rotated frame, xyzw, renamed joints, 100 Hz, minor jitter + 2 NaNs)
    legacy = registry.get("legacy_deg_100hz")
    T_src_world = se3_inverse(legacy.T_world_source)
    p_legacy = out / "legacy_deg_100hz_raw.h5"
    with h5py.File(p_legacy, "w") as hf:
        hf.attrs["source_embodiment"] = "legacy_deg_100hz"
        hf.attrs["units"] = json.dumps(legacy.units)
        hf.attrs["quaternion_order"] = legacy.quaternion_order
        hf.attrs["sample_rate_hz"] = legacy.sample_rate_hz
        rng_j = np.random.default_rng(seed + 500)
        for i in range(episodes_per_source):
            task = tasks[(i + 1) % len(tasks)]
            ep_id = f"legacy_ep_{i:03d}"
            ep = _rollout_smooth_episode(arm, registry, duration_s=2.4, sample_rate_hz=100.0, seed=seed + 100 + i, task=task)
            g = hf.create_group(ep_id)
            g.attrs["task"] = task
            # Convert world -> legacy source frame, meters -> mm, rad -> deg, s -> ms, wxyz -> xyzw
            ts_ms = ep["t"] * 1000.0
            jitter = rng_j.normal(0.0, 0.35, size=len(ts_ms))
            ts_ms = np.maximum.accumulate(np.maximum(0.0, ts_ms + jitter))
            ts_ms[0] = 0.0

            ql_deg = np.rad2deg(ep["ql"]).copy()
            qr_deg = np.rad2deg(ep["qr"]).copy()
            # Inject 2 isolated NaN dropouts in ep 0 so ingestion repair is exercised transparently
            if i == 0:
                ql_deg[40, 1] = np.nan
                qr_deg[85, 2] = np.nan

            eef_pl_mm = transform_points(T_src_world, ep["eef_pos_l"]) * 1000.0
            eef_pr_mm = transform_points(T_src_world, ep["eef_pos_r"]) * 1000.0
            eef_ql_xyzw = quat_wxyz_to_xyzw(transform_quats_wxyz(T_src_world[:3, :3], ep["eef_quat_l"]))
            eef_qr_xyzw = quat_wxyz_to_xyzw(transform_quats_wxyz(T_src_world[:3, :3], ep["eef_quat_r"]))

            g.create_dataset("timestamps_ms", data=ts_ms)
            lg = g.create_group("left_joints_deg")
            rg = g.create_group("right_joints_deg")
            lag = g.create_group("left_actions_deg")
            rag = g.create_group("right_actions_deg")
            assert legacy.joint_map is not None
            for j, jname in enumerate(legacy.joint_map):
                lg.create_dataset(jname, data=ql_deg[:, j])
                rg.create_dataset(jname, data=qr_deg[:, j])
                lag.create_dataset(jname, data=np.rad2deg(ep["act_l"][:, j]))
                rag.create_dataset(jname, data=np.rad2deg(ep["act_r"][:, j]))
            g.create_dataset("left_gripper_mm", data=ep["gl"] * 1000.0)
            g.create_dataset("right_gripper_mm", data=ep["gr"] * 1000.0)
            g.create_dataset("left_eef_pos_mm", data=eef_pl_mm)
            g.create_dataset("right_eef_pos_mm", data=eef_pr_mm)
            g.create_dataset("left_eef_quat_xyzw", data=eef_ql_xyzw)
            g.create_dataset("right_eef_quat_xyzw", data=eef_qr_xyzw)
            g.create_dataset("reward", data=ep["reward"])
            g.create_dataset("done", data=ep["done"])
            g.create_dataset("success", data=ep["success"])
    created.append({"embodiment": "legacy_deg_100hz", "path": str(p_legacy), "format": "hdf5", "episodes": episodes_per_source})

    # 3. External LeRobot-style Parquet (SI, xyzw, swapped wrist joints forearm_roll <-> wrist_pitch, 30 Hz)
    ext = registry.get("external_lerobot_30hz")
    assert ext.joint_map is not None
    canon_names = list(arm.joint_names)
    perm = [canon_names.index(n) for n in ext.joint_map]
    rows_ext = []
    for i in range(episodes_per_source):
        task = tasks[(i + 2) % len(tasks)]
        ep_id = f"lerobot_ep_{i:03d}"
        ep = _rollout_smooth_episode(arm, registry, duration_s=2.4, sample_rate_hz=30.0, seed=seed + 200 + i, task=task)
        ql_sw = ep["ql"][:, perm]
        qr_sw = ep["qr"][:, perm]
        al_sw = ep["act_l"][:, perm]
        ar_sw = ep["act_r"][:, perm]
        eql_xyzw = quat_wxyz_to_xyzw(ep["eef_quat_l"])
        eqr_xyzw = quat_wxyz_to_xyzw(ep["eef_quat_r"])
        for k in range(len(ep["t"])):
            row = {
                "episode_id": ep_id,
                "frame_idx": int(k),
                "timestamp": float(ep["t"][k]),
                "task": task,
                "source_embodiment": "external_lerobot_30hz",
                "left_gripper": float(ep["gl"][k]),
                "right_gripper": float(ep["gr"][k]),
                "left_eef_pos": ep["eef_pos_l"][k].tolist(),
                "left_eef_quat_xyzw": eql_xyzw[k].tolist(),
                "right_eef_pos": ep["eef_pos_r"][k].tolist(),
                "right_eef_quat_xyzw": eqr_xyzw[k].tolist(),
                "reward": float(ep["reward"][k]),
                "done": bool(ep["done"][k]),
                "success": bool(ep["success"][k]),
            }
            for j, ext_name in enumerate(ext.joint_map):
                row[f"left_{ext_name}"] = float(ql_sw[k, j])
                row[f"right_{ext_name}"] = float(qr_sw[k, j])
                row[f"left_act_{ext_name}"] = float(al_sw[k, j])
                row[f"right_act_{ext_name}"] = float(ar_sw[k, j])
            rows_ext.append(row)
    p_ext = out / "external_lerobot_30hz_raw.parquet"
    pd.DataFrame(rows_ext).to_parquet(p_ext, index=False)
    created.append(
        {"embodiment": "external_lerobot_30hz", "path": str(p_ext), "format": "parquet", "episodes": episodes_per_source}
    )

    manifest = {"sources": created, "total_episodes": episodes_per_source * 3}
    (out / "raw_sources_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
