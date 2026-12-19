"""Policy checkpoint implementations spanning nominal PD to SysID-compensated and regressed models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from twinbench.sim.embodiment import ArmModelSpec


@dataclass(frozen=True)
class PolicySpec:
    name: str
    description: str
    kp_scale: float
    kd_scale: float
    use_gravity_comp: bool
    use_sysid_comp: bool
    wrist_bias_rad: float = 0.0
    grip_close_override: float | None = None
    extra_delay_steps: int = 0


def build_policy_registry() -> dict[str, PolicySpec]:
    return {
        "pi_v0_nominal_pd": PolicySpec(
            name="pi_v0_nominal_pd",
            description="Naive PD baseline (0.65x gains, no gravity/friction compensation)",
            kp_scale=0.65,
            kd_scale=0.75,
            use_gravity_comp=False,
            use_sysid_comp=False,
        ),
        "pi_v1_grav_comp": PolicySpec(
            name="pi_v1_grav_comp",
            description="Tuned PD + nominal rigid-body gravity compensation (uncalibrated)",
            kp_scale=1.00,
            kd_scale=1.00,
            use_gravity_comp=True,
            use_sysid_comp=False,
        ),
        "pi_v2_sysid_comp": PolicySpec(
            name="pi_v2_sysid_comp",
            description="Passivity-safe PD + SysID-calibrated gravity/payload, friction FF & zero-offset compensation",
            kp_scale=1.00,
            kd_scale=1.10,
            use_gravity_comp=True,
            use_sysid_comp=True,
        ),
        "pi_v3_regressed": PolicySpec(
            name="pi_v3_regressed",
            description="Regressed checkpoint (under-damped gain, wrist bias, loose grip, 1-step phase lag)",
            kp_scale=1.42,
            kd_scale=0.45,
            use_gravity_comp=True,
            use_sysid_comp=False,
            wrist_bias_rad=0.11,
            grip_close_override=0.024,
            extra_delay_steps=1,
        ),
    }


class TorquePolicyController:
    """Computes joint torque commands for one arm given target q_des, qd_des and SysID estimate."""

    def __init__(
        self,
        spec: PolicySpec,
        arm: ArmModelSpec,
        nom_model: mujoco.MjModel,
        idx: dict[str, np.ndarray | int],
        sysid_params: dict[str, Any] | None = None,
    ) -> None:
        self.spec = spec
        self.arm = arm
        self.nom_model = nom_model
        self.nom_data = mujoco.MjData(nom_model)
        self.idx = idx
        self.kp = np.array([j.kp for j in arm.joints], dtype=np.float64) * spec.kp_scale
        self.kd = np.array([j.kd for j in arm.joints], dtype=np.float64) * spec.kd_scale
        self.nom_damp = np.array([j.damping for j in arm.joints], dtype=np.float64)
        self.nom_fric = np.array([j.frictionloss for j in arm.joints], dtype=np.float64)

        if spec.use_sysid_comp and sysid_params is not None:
            self.damp_scale = np.array(sysid_params["damping_scale"], dtype=np.float64)
            self.fric_scale = np.array(sysid_params["frictionloss_scale"], dtype=np.float64)
            self.gain_scale = np.array(sysid_params["motor_gain_scale"], dtype=np.float64)
            self.zero_offset = np.array(sysid_params["zero_offset_rad"], dtype=np.float64)
            self.payload_delta = float(sysid_params["payload_mass_delta_kg"])
        else:
            self.damp_scale = np.ones(arm.dof, dtype=np.float64)
            self.fric_scale = np.ones(arm.dof, dtype=np.float64)
            self.gain_scale = np.ones(arm.dof, dtype=np.float64)
            self.zero_offset = np.zeros(arm.dof, dtype=np.float64)
            self.payload_delta = 0.0

    def compute_torque(
        self,
        q_obs: np.ndarray,
        qd_obs: np.ndarray,
        q_des: np.ndarray,
        qd_des: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Return (torque_cmd, saturated_flag)."""
        q_corr = q_obs - self.zero_offset if self.spec.use_sysid_comp else q_obs
        q_tgt = q_des.copy()
        if abs(self.spec.wrist_bias_rad) > 0.0:
            q_tgt[4] = np.clip(q_tgt[4] + self.spec.wrist_bias_rad, self.arm.lower_limits[4], self.arm.upper_limits[4])

        tau_fb = self.kp * (q_tgt - q_corr) + self.kd * (qd_des - qd_obs)
        tau_ff = np.zeros(self.arm.dof, dtype=np.float64)

        if self.spec.use_gravity_comp:
            self.nom_data.qpos[self.idx["qpos_adr"]] = q_corr
            self.nom_data.qvel[self.idx["dof_adr"]] = 0.0
            mujoco.mj_forward(self.nom_model, self.nom_data)
            tau_ff += self.nom_data.qfrc_bias[self.idx["dof_adr"]]

        if self.spec.use_sysid_comp:
            # Feedforward viscous + smoothed Coulomb friction compensation (passivity-safe: do NOT inflate feedback Kp/Kd!)
            tau_fric = self.nom_damp * self.damp_scale * qd_des + self.nom_fric * self.fric_scale * np.tanh(qd_des / 0.08)
            tau_ff += 0.55 * tau_fric
            # Scale ONLY gravity/friction feedforward by conservative identified motor gain
            tau_ff = tau_ff / np.clip(self.gain_scale, 0.85, 1.15)

        tau = tau_fb + tau_ff
        raw = tau.copy()
        tau_clipped = np.clip(tau, -self.arm.torque_limits, self.arm.torque_limits)
        sat = bool(np.any(np.abs(raw) > self.arm.torque_limits + 1e-6))
        return tau_clipped, sat
