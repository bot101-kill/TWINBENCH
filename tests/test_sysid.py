from pathlib import Path

import numpy as np
import pandas as pd

from twinbench.sim.embodiment import default_repo_root, load_registry
from twinbench.sysid.hardware_adapter import load_hardware_csv_log
from twinbench.sysid.plant import load_sysid_config, simulate_excitation_episode


def test_sysid_excitation_plant_determinism():
    root = default_repo_root()
    reg = load_registry(root / "configs" / "embodiment_registry.yaml")
    scfg = load_sysid_config(root / "configs" / "sysid_config.yaml")
    ep1 = simulate_excitation_episode(
        reg.get("twin_arm_v1"), reg.arm_model, scfg, overrides=scfg.true_overrides,
        duration_s=1.0, seed=12, noisy=False, zero_offset_rad=scfg.true_zero_offset_rad, latency_steps=2,
    )
    ep2 = simulate_excitation_episode(
        reg.get("twin_arm_v1"), reg.arm_model, scfg, overrides=scfg.true_overrides,
        duration_s=1.0, seed=12, noisy=False, zero_offset_rad=scfg.true_zero_offset_rad, latency_steps=2,
    )
    assert (ep1["q"] == ep2["q"]).all()
    assert ep1["q"].shape[1] == reg.arm_model.dof


def test_hardware_csv_adapter_cleans_real_log(tmp_path: Path):
    # Mimics real MCU/ROS CSV log in ms & deg with 1 duplicate timestamp, 1 packet gap, and 1 NaN dropout
    t_ms = np.array([0.0, 20.0, 20.0, 40.0, 60.0, 120.0, 140.0, 160.0])
    data = {"timestamp": t_ms}
    for j in range(6):
        q_deg = np.linspace(0.0, 15.0 + j, len(t_ms))
        if j == 1:
            q_deg[4] = np.nan
        data[f"q_{j}"] = q_deg
        data[f"tau_{j}"] = np.sin(t_ms * 0.01) * (j + 1)
    csv_path = tmp_path / "hw_log.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    log = load_hardware_csv_log(csv_path, dof=6, time_unit="ms", angle_unit="deg", target_rate_hz=50.0)
    assert np.all(np.isfinite(log["q"]))
    assert log["q"].shape[1] == 6
    assert log["diagnostics"]["deduped_timestamps"] == 1
    assert log["diagnostics"]["detected_packet_gaps"] == 1
    assert np.isclose(log["q"][-1, 0], np.deg2rad(15.0), atol=1e-4)
