"""Automated dataset validation, physics/FK consistency checks, and Dataset Quality Score (DQS)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pandas as pd

from twinbench.data.transforms import orientation_error_vec, quat_wxyz_to_rotmat
from twinbench.sim.embodiment import EmbodimentRegistry, default_repo_root
from twinbench.sim.urdf_parity import analytical_fk_arm


def validate_dataset(
    df: pd.DataFrame,
    registry: EmbodimentRegistry,
    schema_path: str | Path | None = None,
    fk_pos_tol_m: float = 0.008,
    fk_rot_tol_rad: float = 0.04,
) -> dict[str, Any]:
    """Validate schema, numerical hygiene, timestamps, physics limits, and FK round-trip parity."""
    sch_path = Path(schema_path) if schema_path is not None else default_repo_root() / "configs" / "dataset_schema.json"
    schema = json.loads(sch_path.read_text(encoding="utf-8"))
    arm = registry.arm_model
    canon = registry.get("twin_arm_v1")
    target_dt = 1.0 / registry.canonical_sample_rate_hz

    failures: list[str] = []

    # 1. Required columns & sample JSON-Schema validation
    missing_cols = [c for c in schema["required"] if c not in df.columns]
    if missing_cols:
        return {
            "passed": False,
            "dqs_score": 0.0,
            "failures": [f"Missing required schema columns: {missing_cols}"],
            "metrics": {},
        }

    sample_rows = df.head(min(10, len(df))).to_dict(orient="records")
    schema_errs = 0
    for row in sample_rows:
        try:
            jsonschema.validate(row, schema)
        except jsonschema.ValidationError:
            schema_errs += 1
    if schema_errs > 0:
        failures.append(f"JSON-Schema violations in sample rows: {schema_errs}")

    # 2. NaN / Inf check across numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    nan_count = int(df[num_cols].isna().sum().sum())
    inf_count = int(np.isinf(df[num_cols].to_numpy(dtype=np.float64)).sum())
    if nan_count > 0 or inf_count > 0:
        failures.append(f"Non-finite values detected: NaN={nan_count}, Inf={inf_count}")

    # 3. Quaternion unit-norm check
    ql_q = df[["left_eef_qw", "left_eef_qx", "left_eef_qy", "left_eef_qz"]].to_numpy(dtype=np.float64)
    qr_q = df[["right_eef_qw", "right_eef_qx", "right_eef_qy", "right_eef_qz"]].to_numpy(dtype=np.float64)
    quat_norm_err = float(
        max(
            np.nanmax(np.abs(np.linalg.norm(ql_q, axis=1) - 1.0)),
            np.nanmax(np.abs(np.linalg.norm(qr_q, axis=1) - 1.0)),
        )
    )
    if quat_norm_err > 1e-3:
        failures.append(f"Quaternion unit-norm error too high: {quat_norm_err:.5f}")

    # 4. Joint limit, velocity, acceleration, static-episode, duplicate-frame, timestamp monotonicity
    limit_violations = 0
    vel_violations = 0
    acc_violations = 0
    ts_violations = 0
    dt_jitters: list[float] = []
    static_eps = 0
    dup_frames = 0
    max_fk_pos_err = 0.0
    max_fk_rot_err = 0.0
    fk_checked = 0
    action_corrs: list[float] = []

    for ep_id, g in df.groupby("episode_id", sort=True):
        g = g.sort_values("frame_idx")
        ts = g["timestamp_s"].to_numpy(dtype=np.float64)
        dts = np.diff(ts)
        if np.any(dts <= 0.0):
            ts_violations += int(np.sum(dts <= 0.0))
        if len(dts) > 0:
            dt_jitters.extend(np.abs(dts - target_dt).tolist())

        for side in ("left", "right"):
            q = np.column_stack([g[f"{side}_qpos_{j}"].to_numpy(dtype=np.float64) for j in range(arm.dof)])
            act = np.column_stack([g[f"{side}_action_{j}"].to_numpy(dtype=np.float64) for j in range(arm.dof)])
            if np.any(q < arm.lower_limits - 1e-3) or np.any(q > arm.upper_limits + 1e-3):
                limit_violations += int(np.sum((q < arm.lower_limits - 1e-3) | (q > arm.upper_limits + 1e-3)))

            if len(q) >= 3:
                dt_safe = np.maximum(dts[:, None], 1e-6)
                vel = np.diff(q, axis=0) / dt_safe
                if np.any(np.abs(vel) > arm.vel_limits * 1.25):
                    vel_violations += int(np.sum(np.abs(vel) > arm.vel_limits * 1.25))
                acc = np.diff(vel, axis=0) / np.maximum(dt_safe[1:], 1e-6)
                if np.any(np.abs(acc) > arm.acc_limits * 1.8):
                    acc_violations += int(np.sum(np.abs(acc) > arm.acc_limits * 1.8))

                # Action-next-state lag correlation check (should be ~1.0 when synchronized!)
                a_t = act[:-1, 0]
                q_next = q[1:, 0]
                if np.std(a_t) > 1e-4 and np.std(q_next) > 1e-4:
                    action_corrs.append(float(np.corrcoef(a_t, q_next)[0, 1]))

            if np.max(np.ptp(q, axis=0)) < 1e-3:
                static_eps += 1
            if len(q) >= 2:
                dup_frames += int(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1) < 1e-7))

            # FK round-trip consistency check on evenly spaced frames (fast & catches frame/unit/swap bugs!)
            pos_stored = g[[f"{side}_eef_x", f"{side}_eef_y", f"{side}_eef_z"]].to_numpy(dtype=np.float64)
            quat_stored = g[[f"{side}_eef_qw", f"{side}_eef_qx", f"{side}_eef_qy", f"{side}_eef_qz"]].to_numpy(dtype=np.float64)
            stride = max(1, len(q) // 8)
            for k in range(0, len(q), stride):
                if not np.all(np.isfinite(q[k])) or not np.all(np.isfinite(pos_stored[k])):
                    continue
                fk_pos, fk_rot, _, _ = analytical_fk_arm(q[k], arm, canon.arms[side])
                p_err = float(np.linalg.norm(fk_pos - pos_stored[k]))
                st_rot = quat_wxyz_to_rotmat(quat_stored[k])
                r_err = float(np.linalg.norm(orientation_error_vec(st_rot, fk_rot)))
                max_fk_pos_err = max(max_fk_pos_err, p_err)
                max_fk_rot_err = max(max_fk_rot_err, r_err)
                fk_checked += 1

    max_dt_jitter = float(max(dt_jitters)) if dt_jitters else 0.0
    dup_ratio = dup_frames / max(2 * len(df), 1)
    mean_action_corr = float(np.mean(action_corrs)) if action_corrs else 0.0

    if ts_violations > 0:
        failures.append(f"Non-monotonic timestamps: {ts_violations} step violations")
    if max_dt_jitter > 0.004:
        failures.append(f"Excessive timestamp jitter after resampling: {max_dt_jitter:.5f} s")
    if limit_violations > 0:
        failures.append(f"Joint limit violations: {limit_violations}")
    if vel_violations > 0:
        failures.append(f"Joint velocity violations: {vel_violations}")
    if static_eps > 0:
        failures.append(f"Dead/static arm episodes detected: {static_eps}")
    if max_fk_pos_err > fk_pos_tol_m:
        failures.append(f"FK round-trip position mismatch: {max_fk_pos_err:.5f} m > {fk_pos_tol_m} m")
    if max_fk_rot_err > fk_rot_tol_rad:
        failures.append(f"FK round-trip orientation mismatch: {max_fk_rot_err:.5f} rad > {fk_rot_tol_rad} rad")

    # Compute transparent Dataset Quality Score (0..100)
    score = 100.0
    score -= min(30.0, (nan_count + inf_count) * 5.0)
    score -= min(20.0, schema_errs * 5.0)
    score -= min(20.0, ts_violations * 4.0)
    score -= min(15.0, limit_violations * 2.0)
    score -= min(10.0, vel_violations * 1.0)
    score -= min(10.0, acc_violations * 0.25)
    score -= min(25.0, max(0.0, (max_fk_pos_err - 0.002) * 500.0))
    score -= min(20.0, max(0.0, (max_fk_rot_err - 0.01) * 80.0))
    score -= min(15.0, max(0.0, quat_norm_err - 1e-4) * 500.0)
    score -= min(10.0, static_eps * 5.0)
    score = round(float(max(0.0, score)), 2)

    return {
        "passed": len(failures) == 0 and score >= 90.0,
        "dqs_score": score,
        "failures": failures,
        "metrics": {
            "episodes": int(df["episode_id"].nunique()),
            "frames": int(len(df)),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "schema_errors": schema_errs,
            "quat_norm_max_err": round(quat_norm_err, 6),
            "ts_non_monotonic_count": ts_violations,
            "max_dt_jitter_s": round(max_dt_jitter, 6),
            "joint_limit_violations": limit_violations,
            "velocity_violations": vel_violations,
            "acceleration_violations": acc_violations,
            "static_arm_episodes": static_eps,
            "near_duplicate_frame_ratio": round(dup_ratio, 5),
            "fk_frames_checked": fk_checked,
            "fk_max_pos_err_m": round(max_fk_pos_err, 6),
            "fk_max_rot_err_rad": round(max_fk_rot_err, 6),
            "action_state_lag1_corr": round(mean_action_corr, 4),
        },
    }
