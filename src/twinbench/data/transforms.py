"""SE(3) transforms, quaternion utilities, unit conversions, and resampling."""

from __future__ import annotations

import numpy as np


LENGTH_TO_METERS = {"m": 1.0, "cm": 0.01, "mm": 0.001}
ANGLE_TO_RAD = {"rad": 1.0, "deg": np.pi / 180.0}
TIME_TO_SECONDS = {"s": 1.0, "ms": 0.001, "us": 1e-6}


def convert_length_to_m(values: np.ndarray, unit: str) -> np.ndarray:
    if unit not in LENGTH_TO_METERS:
        raise ValueError(f"Unsupported length unit: {unit}")
    return np.asarray(values, dtype=np.float64) * LENGTH_TO_METERS[unit]


def convert_angle_to_rad(values: np.ndarray, unit: str) -> np.ndarray:
    if unit not in ANGLE_TO_RAD:
        raise ValueError(f"Unsupported angle unit: {unit}")
    return np.asarray(values, dtype=np.float64) * ANGLE_TO_RAD[unit]


def convert_time_to_s(values: np.ndarray, unit: str) -> np.ndarray:
    if unit not in TIME_TO_SECONDS:
        raise ValueError(f"Unsupported time unit: {unit}")
    return np.asarray(values, dtype=np.float64) * TIME_TO_SECONDS[unit]


def rpy_to_rotmat(rpy: np.ndarray | list[float] | tuple[float, float, float]) -> np.ndarray:
    """Extrinsic XYZ (roll-pitch-yaw) Euler angles in radians to 3x3 rotation matrix."""
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def axis_angle_to_rotmat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula for unit axis and angle in radians."""
    a = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(a)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = a / norm
    kx, ky, kz = k
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return q


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError("Cannot convert zero-norm quaternion to rotation matrix")
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 in [w, x, y, z] convention."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_normalize_wxyz(quats: np.ndarray) -> np.ndarray:
    arr = np.asarray(quats, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return arr / norms


def quat_xyzw_to_wxyz(quats: np.ndarray) -> np.ndarray:
    arr = np.asarray(quats, dtype=np.float64)
    if arr.ndim == 1:
        return np.array([arr[3], arr[0], arr[1], arr[2]], dtype=np.float64)
    return arr[..., [3, 0, 1, 2]]


def quat_wxyz_to_xyzw(quats: np.ndarray) -> np.ndarray:
    arr = np.asarray(quats, dtype=np.float64)
    if arr.ndim == 1:
        return np.array([arr[1], arr[2], arr[3], arr[0]], dtype=np.float64)
    return arr[..., [1, 2, 3, 0]]


def ensure_quat_continuity(quats: np.ndarray) -> np.ndarray:
    """Resolve antipodal double-cover flips so adjacent dot products are non-negative."""
    out = quat_normalize_wxyz(quats).copy()
    if out.ndim == 1:
        return -out if out[0] < 0.0 else out
    if out.shape[0] > 0 and out[0, 0] < 0.0:
        out[0] = -out[0]
    for i in range(1, out.shape[0]):
        if np.dot(out[i - 1], out[i]) < 0.0:
            out[i] = -out[i]
    return out


def slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two unit quaternions [w, x, y, z]."""
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)
    if dot > 0.9995:
        q = (1.0 - alpha) * q0 + alpha * q1
        return q / max(np.linalg.norm(q), 1e-12)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * alpha
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    q = s0 * q0 + s1 * q1
    return q / max(np.linalg.norm(q), 1e-12)


def se3_from_pos_rpy(pos: np.ndarray | list[float], rpy: np.ndarray | list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_rotmat(rpy)
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def se3_inverse(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p
    return T_inv


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply 4x4 SE(3) matrix T to shape (N, 3) or (3,) points."""
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    out = (T[:3, :3] @ pts.T).T + T[:3, 3][None, :]
    return out[0] if single else out


def transform_quats_wxyz(R: np.ndarray, quats_wxyz: np.ndarray) -> np.ndarray:
    """Left-multiply quaternions [w, x, y, z] by rotation matrix R."""
    qR = rotmat_to_quat_wxyz(R)
    qs = quat_normalize_wxyz(quats_wxyz)
    single = qs.ndim == 1
    if single:
        qs = qs[None, :]
    out = np.array([quat_mul_wxyz(qR, q) for q in qs], dtype=np.float64)
    out = ensure_quat_continuity(out)
    return out[0] if single else out


def orientation_error_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """World-frame rotation vector error log(R_des R_cur^T) via skew symmetric extraction."""
    R_err = R_des @ R_cur.T
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    angle = np.arccos(tr)
    if angle < 1e-6:
        return 0.5 * np.array(
            [
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ],
            dtype=np.float64,
        )
    denom = 2.0 * np.sin(angle)
    if abs(denom) < 1e-6:
        # Near pi: pick largest diagonal component
        diag = np.maximum(0.0, np.diag(R_err) + 1.0)
        axis = np.sqrt(0.5 * diag)
        return axis * angle
    axis = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    ) / denom
    return axis * angle


def resample_array(t_src: np.ndarray, values: np.ndarray, t_dst: np.ndarray, method: str = "linear") -> np.ndarray:
    """Resample 1D/2D arrays onto t_dst with linear interpolation or zero-order hold."""
    arr = np.asarray(values, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[:, None]
    if method == "zoh":
        idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 1)
        out = arr[idx]
    elif method == "linear":
        out = np.column_stack([np.interp(t_dst, t_src, arr[:, c]) for c in range(arr.shape[1])])
    else:
        raise ValueError(f"Unknown resampling method: {method}")
    return out[:, 0] if squeeze else out


def resample_quats_wxyz(t_src: np.ndarray, quats_wxyz: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Resample unit quaternion time series onto t_dst using SLERP."""
    qs = ensure_quat_continuity(quats_wxyz)
    out = np.zeros((len(t_dst), 4), dtype=np.float64)
    for k, t in enumerate(t_dst):
        if t <= t_src[0]:
            out[k] = qs[0]
        elif t >= t_src[-1]:
            out[k] = qs[-1]
        else:
            hi = int(np.searchsorted(t_src, t, side="right"))
            lo = hi - 1
            denom = max(t_src[hi] - t_src[lo], 1e-12)
            alpha = float((t - t_src[lo]) / denom)
            out[k] = slerp_wxyz(qs[lo], qs[hi], alpha)
    return ensure_quat_continuity(out)
