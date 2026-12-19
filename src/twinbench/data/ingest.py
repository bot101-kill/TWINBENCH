"""Multi-source robotics data ingestion and harmonization pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from twinbench.data.transforms import (
    convert_angle_to_rad,
    convert_length_to_m,
    convert_time_to_s,
    ensure_quat_continuity,
    quat_xyzw_to_wxyz,
    resample_array,
    resample_quats_wxyz,
    transform_points,
    transform_quats_wxyz,
)
from twinbench.sim.embodiment import EmbodimentRegistry


def _repair_isolated_nans(arr: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, int]:
    """Linearly interpolate isolated NaNs per column and report count repaired."""
    out = np.asarray(arr, dtype=np.float64).copy()
    squeeze = out.ndim == 1
    if squeeze:
        out = out[:, None]
    repaired = 0
    for c in range(out.shape[1]):
        mask = np.isfinite(out[:, c])
        n_bad = int(np.sum(~mask))
        if 0 < n_bad < len(t) - 1:
            out[~mask, c] = np.interp(t[~mask], t[mask], out[mask, c])
            repaired += n_bad
    return (out[:, 0] if squeeze else out), repaired


def _harmonize_episode_arrays(
    ep_id: str,
    task: str,
    source_name: str,
    t_s: np.ndarray,
    ql: np.ndarray,
    qr: np.ndarray,
    gl: np.ndarray,
    gr: np.ndarray,
    act_l: np.ndarray,
    act_r: np.ndarray,
    eef_pos_l: np.ndarray,
    eef_quat_l_wxyz: np.ndarray,
    eef_pos_r: np.ndarray,
    eef_quat_r_wxyz: np.ndarray,
    reward: np.ndarray,
    done: np.ndarray,
    success: np.ndarray,
    target_hz: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    # Deduplicate / enforce strict monotonicity on timestamps
    order = np.argsort(t_s, kind="mergesort")
    t_s = t_s[order]
    keep = np.concatenate([[True], np.diff(t_s) > 1e-6])
    n_dedup = int(np.sum(~keep))
    idx = order[keep]
    t_s = t_s - t_s[0]

    ql, n1 = _repair_isolated_nans(ql[idx], t_s)
    qr, n2 = _repair_isolated_nans(qr[idx], t_s)
    gl, n3 = _repair_isolated_nans(gl[idx], t_s)
    gr, n4 = _repair_isolated_nans(gr[idx], t_s)
    act_l, n5 = _repair_isolated_nans(act_l[idx], t_s)
    act_r, n6 = _repair_isolated_nans(act_r[idx], t_s)
    n_nan_repaired = n1 + n2 + n3 + n4 + n5 + n6

    eef_pos_l = eef_pos_l[idx]
    eef_pos_r = eef_pos_r[idx]
    eef_quat_l_wxyz = ensure_quat_continuity(eef_quat_l_wxyz[idx])
    eef_quat_r_wxyz = ensure_quat_continuity(eef_quat_r_wxyz[idx])
    reward = reward[idx]
    done = done[idx]
    success = success[idx]

    # Canonical uniform resampling grid
    dt_dst = 1.0 / target_hz
    t_end = float(t_s[-1])
    n_dst = int(round(t_end * target_hz)) + 1
    t_dst = np.linspace(0.0, (n_dst - 1) * dt_dst, n_dst, dtype=np.float64)

    ql_r = resample_array(t_s, ql, t_dst, "linear")
    qr_r = resample_array(t_s, qr, t_dst, "linear")
    gl_r = resample_array(t_s, gl, t_dst, "zoh")
    gr_r = resample_array(t_s, gr, t_dst, "zoh")
    act_l_r = resample_array(t_s, act_l, t_dst, "linear")
    act_r_r = resample_array(t_s, act_r, t_dst, "linear")
    pl_r = resample_array(t_s, eef_pos_l, t_dst, "linear")
    pr_r = resample_array(t_s, eef_pos_r, t_dst, "linear")
    qwl_r = resample_quats_wxyz(t_s, eef_quat_l_wxyz, t_dst)
    qwr_r = resample_quats_wxyz(t_s, eef_quat_r_wxyz, t_dst)
    rew_r = resample_array(t_s, reward, t_dst, "linear")
    done_r = np.zeros(n_dst, dtype=bool)
    done_r[-1] = bool(done[-1])
    succ_r = np.full(n_dst, bool(np.any(success)), dtype=bool)

    data: dict[str, Any] = {
        "episode_id": [ep_id] * n_dst,
        "frame_idx": np.arange(n_dst, dtype=np.int64),
        "timestamp_s": t_dst,
        "task": [task] * n_dst,
        "source_embodiment": [source_name] * n_dst,
        "left_gripper_pos": gl_r,
        "right_gripper_pos": gr_r,
        "left_eef_x": pl_r[:, 0],
        "left_eef_y": pl_r[:, 1],
        "left_eef_z": pl_r[:, 2],
        "left_eef_qw": qwl_r[:, 0],
        "left_eef_qx": qwl_r[:, 1],
        "left_eef_qy": qwl_r[:, 2],
        "left_eef_qz": qwl_r[:, 3],
        "right_eef_x": pr_r[:, 0],
        "right_eef_y": pr_r[:, 1],
        "right_eef_z": pr_r[:, 2],
        "right_eef_qw": qwr_r[:, 0],
        "right_eef_qx": qwr_r[:, 1],
        "right_eef_qy": qwr_r[:, 2],
        "right_eef_qz": qwr_r[:, 3],
        "reward": rew_r,
        "done": done_r,
        "success": succ_r,
    }
    for j in range(ql_r.shape[1]):
        data[f"left_qpos_{j}"] = ql_r[:, j]
        data[f"right_qpos_{j}"] = qr_r[:, j]
        data[f"left_action_{j}"] = act_l_r[:, j]
        data[f"right_action_{j}"] = act_r_r[:, j]

    return pd.DataFrame(data), {"nan_repaired": n_nan_repaired, "timestamps_deduped": n_dedup}


def ingest_all_sources(
    registry: EmbodimentRegistry,
    raw_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Ingest, harmonize, align, and resample heterogeneous HDF5/Parquet sources into canonical Parquet."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    arm = registry.arm_model
    target_hz = registry.canonical_sample_rate_hz
    canon_names = list(arm.joint_names)

    dfs: list[pd.DataFrame] = []
    source_stats: dict[str, Any] = {}

    # 1. Canonical Parquet
    p_canon = raw_path / "twin_arm_v1_raw.parquet"
    if p_canon.exists():
        df_c = pd.read_parquet(p_canon)
        n_nan, n_dedup, n_ep = 0, 0, 0
        for ep_id, g in df_c.groupby("episode_id", sort=True):
            n_ep += 1
            ql = np.column_stack([g[f"left_qpos_{j}"].to_numpy() for j in range(arm.dof)])
            qr = np.column_stack([g[f"right_qpos_{j}"].to_numpy() for j in range(arm.dof)])
            al = np.column_stack([g[f"left_action_{j}"].to_numpy() for j in range(arm.dof)])
            ar = np.column_stack([g[f"right_action_{j}"].to_numpy() for j in range(arm.dof)])
            pl = g[["left_eef_x", "left_eef_y", "left_eef_z"]].to_numpy()
            pr = g[["right_eef_x", "right_eef_y", "right_eef_z"]].to_numpy()
            qwl = g[["left_eef_qw", "left_eef_qx", "left_eef_qy", "left_eef_qz"]].to_numpy()
            qwr = g[["right_eef_qw", "right_eef_qx", "right_eef_qy", "right_eef_qz"]].to_numpy()
            ep_df, st = _harmonize_episode_arrays(
                str(ep_id),
                str(g["task"].iloc[0]),
                "twin_arm_v1",
                g["timestamp_s"].to_numpy(),
                ql,
                qr,
                g["left_gripper_pos"].to_numpy(),
                g["right_gripper_pos"].to_numpy(),
                al,
                ar,
                pl,
                qwl,
                pr,
                qwr,
                g["reward"].to_numpy(),
                g["done"].to_numpy(),
                g["success"].to_numpy(),
                target_hz=target_hz,
            )
            dfs.append(ep_df)
            n_nan += st["nan_repaired"]
            n_dedup += st["timestamps_deduped"]
        source_stats["twin_arm_v1"] = {
            "episodes": n_ep,
            "raw_rate_hz": 50.0,
            "target_rate_hz": target_hz,
            "nan_repaired": n_nan,
            "timestamps_deduped": n_dedup,
            "transforms_applied": ["quat_continuity_norm"],
        }

    # 2. Legacy HDF5 (deg->rad, mm->m, ms->s, SE(3) frame transform, xyzw->wxyz, joint rename, 100->50 Hz)
    p_leg = raw_path / "legacy_deg_100hz_raw.h5"
    if p_leg.exists():
        spec = registry.get("legacy_deg_100hz")
        T_ws = spec.T_world_source
        assert spec.joint_map is not None
        n_nan, n_dedup, n_ep = 0, 0, 0
        with h5py.File(p_leg, "r") as hf:
            for ep_id in sorted(hf.keys()):
                n_ep += 1
                g = hf[ep_id]
                t_s = convert_time_to_s(g["timestamps_ms"][:], spec.units["time"])
                ql = np.column_stack([convert_angle_to_rad(g["left_joints_deg"][jn][:], spec.units["angle"]) for jn in spec.joint_map])
                qr = np.column_stack([convert_angle_to_rad(g["right_joints_deg"][jn][:], spec.units["angle"]) for jn in spec.joint_map])
                al = np.column_stack([convert_angle_to_rad(g["left_actions_deg"][jn][:], spec.units["angle"]) for jn in spec.joint_map])
                ar = np.column_stack([convert_angle_to_rad(g["right_actions_deg"][jn][:], spec.units["angle"]) for jn in spec.joint_map])
                gl = convert_length_to_m(g["left_gripper_mm"][:], spec.units["length"])
                gr = convert_length_to_m(g["right_gripper_mm"][:], spec.units["length"])
                pl_src = convert_length_to_m(g["left_eef_pos_mm"][:], spec.units["length"])
                pr_src = convert_length_to_m(g["right_eef_pos_mm"][:], spec.units["length"])
                pl = transform_points(T_ws, pl_src)
                pr = transform_points(T_ws, pr_src)
                qwl = transform_quats_wxyz(T_ws[:3, :3], quat_xyzw_to_wxyz(g["left_eef_quat_xyzw"][:]))
                qwr = transform_quats_wxyz(T_ws[:3, :3], quat_xyzw_to_wxyz(g["right_eef_quat_xyzw"][:]))
                ep_df, st = _harmonize_episode_arrays(
                    ep_id,
                    str(g.attrs["task"]),
                    "legacy_deg_100hz",
                    t_s,
                    ql,
                    qr,
                    gl,
                    gr,
                    al,
                    ar,
                    pl,
                    qwl,
                    pr,
                    qwr,
                    g["reward"][:],
                    g["done"][:],
                    g["success"][:],
                    target_hz=target_hz,
                )
                dfs.append(ep_df)
                n_nan += st["nan_repaired"]
                n_dedup += st["timestamps_deduped"]
        source_stats["legacy_deg_100hz"] = {
            "episodes": n_ep,
            "raw_rate_hz": spec.sample_rate_hz,
            "target_rate_hz": target_hz,
            "nan_repaired": n_nan,
            "timestamps_deduped": n_dedup,
            "transforms_applied": [
                "deg_to_rad",
                "mm_to_m",
                "ms_to_s",
                "se3_frame_to_world",
                "xyzw_to_wxyz",
                "joint_name_remap",
                "nan_interp",
                "resample_100_to_50hz_slerp",
            ],
        }

    # 3. External LeRobot-style Parquet (swapped wrist joints, xyzw->wxyz, 30->50 Hz)
    p_ext = raw_path / "external_lerobot_30hz_raw.parquet"
    if p_ext.exists():
        spec = registry.get("external_lerobot_30hz")
        assert spec.joint_map is not None
        df_e = pd.read_parquet(p_ext)
        n_nan, n_dedup, n_ep = 0, 0, 0
        for ep_id, g in df_e.groupby("episode_id", sort=True):
            n_ep += 1
            # Reorder from external joint_map back to canonical joint order
            ql = np.column_stack([g[f"left_{cn}"].to_numpy() for cn in canon_names])
            qr = np.column_stack([g[f"right_{cn}"].to_numpy() for cn in canon_names])
            al = np.column_stack([g[f"left_act_{cn}"].to_numpy() for cn in canon_names])
            ar = np.column_stack([g[f"right_act_{cn}"].to_numpy() for cn in canon_names])
            pl = np.vstack(g["left_eef_pos"].to_list()).astype(np.float64)
            pr = np.vstack(g["right_eef_pos"].to_list()).astype(np.float64)
            qwl = quat_xyzw_to_wxyz(np.vstack(g["left_eef_quat_xyzw"].to_list()).astype(np.float64))
            qwr = quat_xyzw_to_wxyz(np.vstack(g["right_eef_quat_xyzw"].to_list()).astype(np.float64))
            ep_df, st = _harmonize_episode_arrays(
                str(ep_id),
                str(g["task"].iloc[0]),
                "external_lerobot_30hz",
                g["timestamp"].to_numpy(),
                ql,
                qr,
                g["left_gripper"].to_numpy(),
                g["right_gripper"].to_numpy(),
                al,
                ar,
                pl,
                qwl,
                pr,
                qwr,
                g["reward"].to_numpy(),
                g["done"].to_numpy(),
                g["success"].to_numpy(),
                target_hz=target_hz,
            )
            dfs.append(ep_df)
            n_nan += st["nan_repaired"]
            n_dedup += st["timestamps_deduped"]
        source_stats["external_lerobot_30hz"] = {
            "episodes": n_ep,
            "raw_rate_hz": spec.sample_rate_hz,
            "target_rate_hz": target_hz,
            "nan_repaired": n_nan,
            "timestamps_deduped": n_dedup,
            "transforms_applied": ["joint_order_canonicalize", "xyzw_to_wxyz", "resample_30_to_50hz_slerp"],
        }

    if not dfs:
        raise FileNotFoundError(f"No raw source files found in {raw_path}")

    full_df = pd.concat(dfs, ignore_index=True)
    # Deterministic episode-level split assignment (80/20 stratified by source)
    ep_meta = full_df[["episode_id", "source_embodiment", "task"]].drop_duplicates().sort_values("episode_id")
    val_eps: set[str] = set()
    for _, grp in ep_meta.groupby("source_embodiment"):
        val_eps.add(str(grp["episode_id"].iloc[-1]))
    full_df["split"] = np.where(full_df["episode_id"].isin(val_eps), "val", "train")

    train_path = out_path / "train.parquet"
    val_path = out_path / "val.parquet"
    full_path = out_path / "harmonized_all.parquet"
    full_df[full_df["split"] == "train"].to_parquet(train_path, index=False)
    full_df[full_df["split"] == "val"].to_parquet(val_path, index=False)
    full_df.to_parquet(full_path, index=False)

    summary = {
        "canonical_rate_hz": target_hz,
        "registry_version": registry.registry_version,
        "total_episodes": int(full_df["episode_id"].nunique()),
        "total_frames": int(len(full_df)),
        "train_episodes": int(full_df[full_df["split"] == "train"]["episode_id"].nunique()),
        "val_episodes": int(full_df[full_df["split"] == "val"]["episode_id"].nunique()),
        "source_breakdown": source_stats,
        "outputs": {
            "train": str(train_path),
            "val": str(val_path),
            "all": str(full_path),
        },
    }
    (out_path / "ingestion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
