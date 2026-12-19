"""Immutable SHA-256 dataset snapshot release manager and independent release gate."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from twinbench.data.validate import validate_dataset
from twinbench.sim.embodiment import EmbodimentRegistry


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_snapshot_release(
    version: str,
    harmonized_dir: str | Path,
    releases_root: str | Path,
    registry: EmbodimentRegistry,
    registry_config_path: str | Path,
    schema_config_path: str | Path,
) -> dict[str, Any]:
    """Copy canonical shards into an immutable snapshot folder and record SHA-256 manifest."""
    h_dir = Path(harmonized_dir)
    r_dir = Path(releases_root) / version
    r_dir.mkdir(parents=True, exist_ok=True)

    files_to_copy = {
        "train": h_dir / "train.parquet",
        "val": h_dir / "val.parquet",
        "embodiment_registry": Path(registry_config_path),
        "dataset_schema": Path(schema_config_path),
    }
    checksums: dict[str, dict[str, Any]] = {}
    for key, src in files_to_copy.items():
        dst = r_dir / src.name
        shutil.copy2(src, dst)
        checksums[key] = {
            "filename": dst.name,
            "sha256": _sha256_file(dst),
            "bytes": int(dst.stat().st_size),
        }

    train_df = pd.read_parquet(r_dir / "train.parquet")
    val_df = pd.read_parquet(r_dir / "val.parquet")
    full_df = pd.concat([train_df, val_df], ignore_index=True)

    manifest = {
        "release_version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "registry_version": registry.registry_version,
        "canonical_rate_hz": registry.canonical_sample_rate_hz,
        "episodes_total": int(full_df["episode_id"].nunique()),
        "frames_total": int(len(full_df)),
        "task_distribution": {str(k): int(v) for k, v in full_df.groupby("task")["episode_id"].nunique().items()},
        "source_distribution": {
            str(k): int(v) for k, v in full_df.groupby("source_embodiment")["episode_id"].nunique().items()
        },
        "checksums": checksums,
    }
    (r_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return validate_snapshot_release(r_dir, registry)


def validate_snapshot_release(
    release_dir: str | Path,
    registry: EmbodimentRegistry,
    min_dqs: float = 90.0,
) -> dict[str, Any]:
    """Independent snapshot gate: recomputes SHA-256 hashes, split leakage, schema, and FK invariants."""
    r_dir = Path(release_dir)
    manifest = json.loads((r_dir / "manifest.json").read_text(encoding="utf-8"))
    failures: list[str] = []

    # 1. Verify SHA-256 integrity of every artifact
    for key, info in manifest["checksums"].items():
        fpath = r_dir / info["filename"]
        if not fpath.exists():
            failures.append(f"Missing artifact in release: {info['filename']}")
            continue
        actual_hash = _sha256_file(fpath)
        if actual_hash != info["sha256"]:
            failures.append(f"Checksum mismatch for {key} ({info['filename']})")

    train_df = pd.read_parquet(r_dir / "train.parquet")
    val_df = pd.read_parquet(r_dir / "val.parquet")

    # 2. Split disjointness (zero episode leakage between train and val)
    overlap = set(train_df["episode_id"].unique()) & set(val_df["episode_id"].unique())
    if overlap:
        failures.append(f"Train/val episode leakage detected: {sorted(overlap)}")

    # 3. Minimum task coverage check
    full_df = pd.concat([train_df, val_df], ignore_index=True)
    expected_tasks = {"reach_track", "pick_place", "bimanual_lift"}
    present_tasks = set(full_df["task"].unique())
    if not expected_tasks.issubset(present_tasks):
        failures.append(f"Missing task coverage: {sorted(expected_tasks - present_tasks)}")

    # 4. Full schema + physics + FK round-trip validation
    val_report = validate_dataset(full_df, registry, schema_path=r_dir / "dataset_schema.json")
    if not val_report["passed"] or val_report["dqs_score"] < min_dqs:
        failures.extend(val_report["failures"])

    decision = "RELEASE_APPROVED" if len(failures) == 0 else "RELEASE_REJECTED"
    gate_report = {
        "release_version": manifest["release_version"],
        "decision": decision,
        "dqs_score": val_report["dqs_score"],
        "checksum_verified": not any("Checksum" in f or "Missing artifact" in f for f in failures),
        "split_leakage_episodes": len(overlap),
        "task_coverage_ok": expected_tasks.issubset(present_tasks),
        "failures": failures,
        "validation_metrics": val_report["metrics"],
    }
    (r_dir / "snapshot_gate_report.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    return gate_report


def run_corruption_audit(harmonized_df: pd.DataFrame, registry: EmbodimentRegistry, out_path: str | Path) -> list[dict[str, Any]]:
    """Inject 5 realistic robotics data bugs and confirm the validator rejects every single one."""
    results: list[dict[str, Any]] = []

    # Bug 1: Degree-vs-radian unit error (joint values multiplied by 180/pi)
    b1 = harmonized_df.copy()
    b1["left_qpos_1"] = np.rad2deg(b1["left_qpos_1"])
    r1 = validate_dataset(b1, registry)
    results.append({"corruption": "unit_mismatch_deg_in_rad_col", "rejected": not r1["passed"], "dqs": r1["dqs_score"], "first_failure": r1["failures"][0] if r1["failures"] else ""})

    # Bug 2: Quaternion ordering swap (xyzw stored into wxyz columns)
    b2 = harmonized_df.copy()
    w = b2["left_eef_qw"].copy()
    b2["left_eef_qw"] = b2["left_eef_qx"]
    b2["left_eef_qx"] = b2["left_eef_qy"]
    b2["left_eef_qy"] = b2["left_eef_qz"]
    b2["left_eef_qz"] = w
    r2 = validate_dataset(b2, registry)
    results.append({"corruption": "quat_xyzw_swap", "rejected": not r2["passed"], "dqs": r2["dqs_score"], "first_failure": r2["failures"][0] if r2["failures"] else ""})

    # Bug 3: Non-monotonic timestamp jump (dropped/reordered packets)
    b3 = harmonized_df.copy()
    first_ep = b3[b3["episode_id"] == b3["episode_id"].iloc[0]].index
    b3.loc[first_ep[10], "timestamp_s"] = b3.loc[first_ep[5], "timestamp_s"]
    r3 = validate_dataset(b3, registry)
    results.append({"corruption": "non_monotonic_timestamps", "rejected": not r3["passed"], "dqs": r3["dqs_score"], "first_failure": r3["failures"][0] if r3["failures"] else ""})

    # Bug 4: Uncalibrated FK frame drift (+4 cm X offset)
    b4 = harmonized_df.copy()
    b4["right_eef_x"] = b4["right_eef_x"] + 0.04
    r4 = validate_dataset(b4, registry)
    results.append({"corruption": "fk_frame_drift_4cm", "rejected": not r4["passed"], "dqs": r4["dqs_score"], "first_failure": r4["failures"][0] if r4["failures"] else ""})

    # Bug 5: Sensor NaN dropout
    b5 = harmonized_df.copy()
    b5.loc[b5.index[25], "left_qpos_2"] = np.nan
    r5 = validate_dataset(b5, registry)
    results.append({"corruption": "sensor_nan_dropout", "rejected": not r5["passed"], "dqs": r5["dqs_score"], "first_failure": r5["failures"][0] if r5["failures"] else ""})

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
