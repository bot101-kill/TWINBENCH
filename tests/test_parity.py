from pathlib import Path

from twinbench.sim.embodiment import default_repo_root, load_registry
from twinbench.sim.urdf_parity import export_urdf, verify_asset_parity


def test_mjcf_urdf_analytical_parity(tmp_path: Path):
    reg = load_registry(default_repo_root() / "configs" / "embodiment_registry.yaml")
    canon = reg.get("twin_arm_v1")
    urdf_path = export_urdf(tmp_path / "twin.urdf", canon, reg.arm_model)
    rep = verify_asset_parity(canon, reg.arm_model, urdf_path, num_samples=40, seed=11)
    assert rep["status"] == "PASS"
    assert rep["max_fk_pos_error_m"] < 1e-5
    assert rep["max_fk_rot_error_rad"] < 1e-5
    assert rep["max_jacobian_entry_error"] < 1e-4
    assert rep["inertia_triangle_inequality_ok"] is True
