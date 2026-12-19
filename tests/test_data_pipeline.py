from pathlib import Path

import pandas as pd

from twinbench.data.ingest import ingest_all_sources
from twinbench.data.snapshot import create_snapshot_release, run_corruption_audit, validate_snapshot_release
from twinbench.data.synthetic_sources import generate_raw_sources
from twinbench.data.validate import validate_dataset
from twinbench.sim.embodiment import default_repo_root, load_registry


def test_full_data_pipeline_and_corruption_rejection(tmp_path: Path):
    root = default_repo_root()
    reg_cfg = root / "configs" / "embodiment_registry.yaml"
    sch_cfg = root / "configs" / "dataset_schema.json"
    reg = load_registry(reg_cfg)

    raw_dir = tmp_path / "raw"
    harm_dir = tmp_path / "harm"
    rel_dir = tmp_path / "releases"
    generate_raw_sources(reg, raw_dir, episodes_per_source=2, seed=9)
    summary = ingest_all_sources(reg, raw_dir, harm_dir)
    assert summary["total_episodes"] == 6

    df = pd.read_parquet(harm_dir / "harmonized_all.parquet")
    vrep = validate_dataset(df, reg, schema_path=sch_cfg)
    assert vrep["passed"] is True, vrep["failures"]
    assert vrep["dqs_score"] >= 95.0
    assert vrep["metrics"]["fk_max_pos_err_m"] < 0.005

    gate = create_snapshot_release("v0.1.0-test", harm_dir, rel_dir, reg, reg_cfg, sch_cfg)
    assert gate["decision"] == "RELEASE_APPROVED"
    assert gate["split_leakage_episodes"] == 0

    # Tamper with train shard and confirm SHA-256 gate rejects it!
    shard = rel_dir / "v0.1.0-test" / "train.parquet"
    tdf = pd.read_parquet(shard)
    tdf.loc[tdf.index[0], "left_qpos_0"] += 0.1
    tdf.to_parquet(shard, index=False)
    tampered = validate_snapshot_release(rel_dir / "v0.1.0-test", reg)
    assert tampered["decision"] == "RELEASE_REJECTED"
    assert tampered["checksum_verified"] is False

    audit = run_corruption_audit(df, reg, tmp_path / "audit.json")
    assert all(r["rejected"] for r in audit), audit
