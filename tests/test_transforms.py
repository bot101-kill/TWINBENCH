import numpy as np

from twinbench.data.transforms import (
    ensure_quat_continuity,
    orientation_error_vec,
    quat_wxyz_to_rotmat,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    resample_quats_wxyz,
    rotmat_to_quat_wxyz,
    rpy_to_rotmat,
    se3_from_pos_rpy,
    se3_inverse,
    slerp_wxyz,
    transform_points,
)


def test_quat_rotation_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        rpy = rng.uniform([-np.pi, -1.2, -np.pi], [np.pi, 1.2, np.pi])
        R = rpy_to_rotmat(rpy)
        q = rotmat_to_quat_wxyz(R)
        assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-9)
        R2 = quat_wxyz_to_rotmat(q)
        assert np.linalg.norm(orientation_error_vec(R, R2)) < 1e-6


def test_xyzw_wxyz_conversion():
    q_wxyz = np.array([0.8, 0.2, -0.4, 0.3])
    assert np.allclose(quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(q_wxyz)), q_wxyz)


def test_se3_inverse_and_points():
    T = se3_from_pos_rpy([0.12, -0.34, 0.56], [0.2, -0.3, 1.1])
    T_inv = se3_inverse(T)
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-9)
    pts = np.array([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.1]])
    assert np.allclose(transform_points(T_inv, transform_points(T, pts)), pts, atol=1e-9)


def test_slerp_and_antipodal_continuity():
    q0 = rotmat_to_quat_wxyz(rpy_to_rotmat([0.0, 0.0, 0.0]))
    q1 = rotmat_to_quat_wxyz(rpy_to_rotmat([0.0, 0.0, 1.2]))
    qs = np.vstack([q0, -q1])  # injected antipodal sign flip
    fixed = ensure_quat_continuity(qs)
    assert np.dot(fixed[0], fixed[1]) > 0.0
    mid = slerp_wxyz(q0, q1, 0.5)
    assert np.isclose(np.linalg.norm(mid), 1.0, atol=1e-9)
    out = resample_quats_wxyz(np.array([0.0, 1.0]), qs, np.array([0.0, 0.5, 1.0]))
    assert np.allclose(out[1], mid, atol=1e-6)
