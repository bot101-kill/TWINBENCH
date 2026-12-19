"""Inverse kinematics, gravity/feedforward torque controllers, and latency buffer."""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from twinbench.data.transforms import orientation_error_vec
from twinbench.sim.embodiment import ArmModelSpec


def solve_dls_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_init: np.ndarray,
    qpos_adr: np.ndarray,
    dof_adr: np.ndarray,
    tcp_site: int,
    arm: ArmModelSpec,
    target_pos: np.ndarray,
    target_rot: np.ndarray | None = None,
    max_iters: int = 35,
    damping: float = 0.06,
    pos_tol: float = 1e-3,
    rot_tol: float = 1.5e-2,
    q_rest: np.ndarray | None = None,
    nullspace_gain: float = 0.04,
) -> tuple[np.ndarray, bool, float]:
    """Damped Least-Squares (Levenberg-Marquardt) Jacobian IK with nullspace posture term."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos[:]
    q = np.clip(q_init.copy(), arm.lower_limits, arm.upper_limits)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    if q_rest is None:
        q_rest = np.array([0.0, 0.55, 0.75, 0.0, 1.55, 0.0], dtype=np.float64)

    err_pos = 1e9
    for _ in range(max_iters):
        scratch.qpos[qpos_adr] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        cur_pos = scratch.site_xpos[tcp_site]
        cur_rot = scratch.site_xmat[tcp_site].reshape(3, 3)

        dp = target_pos - cur_pos
        err_pos = float(np.linalg.norm(dp))
        if target_rot is not None:
            dr = orientation_error_vec(cur_rot, target_rot)
            err_rot = float(np.linalg.norm(dr))
            if err_pos < pos_tol and err_rot < rot_tol:
                return q, True, err_pos
            e = np.concatenate([dp, 0.55 * dr])
        else:
            if err_pos < pos_tol:
                return q, True, err_pos
            e = dp

        mujoco.mj_jacSite(model, scratch, jacp, jacr, tcp_site)
        if target_rot is not None:
            J = np.vstack([jacp[:, dof_adr], 0.55 * jacr[:, dof_adr]])
            JJt = J @ J.T + (damping * damping) * np.eye(6)
        else:
            J = jacp[:, dof_adr]
            JJt = J @ J.T + (damping * damping) * np.eye(3)

        J_pinv = J.T @ np.linalg.inv(JJt)
        dq = J_pinv @ e
        # Secondary posture nullspace projection
        N = np.eye(arm.dof) - J_pinv @ J
        dq += nullspace_gain * (N @ (q_rest - q))

        step_norm = np.linalg.norm(dq)
        if step_norm > 0.35:
            dq *= 0.35 / step_norm
        q = np.clip(q + dq, arm.lower_limits, arm.upper_limits)

    return q, err_pos < 0.015, err_pos


class LatencyBuffer:
    """Fixed-step discrete ring buffer modeling actuator/communication delay."""

    def __init__(self, delay_steps: int, action_dim: int) -> None:
        self.delay_steps = max(0, int(delay_steps))
        self.buf: deque[np.ndarray] = deque(maxlen=self.delay_steps + 1)
        for _ in range(self.delay_steps + 1):
            self.buf.append(np.zeros(action_dim, dtype=np.float64))

    def reset(self) -> None:
        dim = self.buf[0].shape[0]
        self.buf.clear()
        for _ in range(self.delay_steps + 1):
            self.buf.append(np.zeros(dim, dtype=np.float64))

    def push_and_pop(self, cmd: np.ndarray) -> np.ndarray:
        self.buf.append(np.asarray(cmd, dtype=np.float64).copy())
        return self.buf.popleft() if len(self.buf) > self.delay_steps else self.buf[0]
