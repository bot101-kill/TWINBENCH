"""Perturbed physical-twin plant and persistent-excitation multisine generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from twinbench.sim.controllers import LatencyBuffer
from twinbench.sim.embodiment import ArmModelSpec, ArmMountSpec, EmbodimentSpec, default_repo_root
from twinbench.sim.mjcf_builder import PhysicsOverrides, compile_scene, get_arm_indices


@dataclass(frozen=True)
class SysIDConfig:
    seed: int
    sim_dt_s: float
    log_rate_hz: float
    train_duration_s: float
    val_duration_s: float
    num_harmonics: int
    base_freq_hz: float
    max_freq_hz: float
    joint_amplitudes_rad: np.ndarray
    true_damping_scale: np.ndarray
    true_armature_scale: np.ndarray
    true_frictionloss_scale: np.ndarray
    true_motor_gain_scale: np.ndarray
    true_zero_offset_rad: np.ndarray
    encoder_noise_std_rad: float
    torque_noise_std_nm: float
    control_latency_steps: int
    true_payload_mass_delta_kg: float
    timestamp_jitter_s: float

    @property
    def true_overrides(self) -> PhysicsOverrides:
        return PhysicsOverrides(
            damping_scale=self.true_damping_scale.copy(),
            armature_scale=self.true_armature_scale.copy(),
            frictionloss_scale=self.true_frictionloss_scale.copy(),
            motor_gain_scale=self.true_motor_gain_scale.copy(),
            payload_mass_delta_kg=self.true_payload_mass_delta_kg,
        )


def load_sysid_config(path: str | Path | None = None) -> SysIDConfig:
    cfg_path = Path(path) if path is not None else default_repo_root() / "configs" / "sysid_config.yaml"
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ex = raw["excitation"]
    pt = raw["hidden_physical_twin"]
    return SysIDConfig(
        seed=int(raw["seed"]),
        sim_dt_s=float(raw["sim_dt_s"]),
        log_rate_hz=float(raw["log_rate_hz"]),
        train_duration_s=float(ex["train_duration_s"]),
        val_duration_s=float(ex["val_duration_s"]),
        num_harmonics=int(ex["num_harmonics"]),
        base_freq_hz=float(ex["base_freq_hz"]),
        max_freq_hz=float(ex["max_freq_hz"]),
        joint_amplitudes_rad=np.array(ex["joint_amplitudes_rad"], dtype=np.float64),
        true_damping_scale=np.array(pt["damping_scale"], dtype=np.float64),
        true_armature_scale=np.array(pt["armature_scale"], dtype=np.float64),
        true_frictionloss_scale=np.array(pt["frictionloss_scale"], dtype=np.float64),
        true_motor_gain_scale=np.array(pt["motor_gain_scale"], dtype=np.float64),
        true_zero_offset_rad=np.array(pt["joint_zero_offset_rad"], dtype=np.float64),
        encoder_noise_std_rad=float(pt["encoder_noise_std_rad"]),
        torque_noise_std_nm=float(pt["torque_noise_std_nm"]),
        control_latency_steps=int(pt["control_latency_steps"]),
        true_payload_mass_delta_kg=float(pt["payload_mass_delta_kg"]),
        timestamp_jitter_s=float(pt["timestamp_jitter_s"]),
    )


def make_single_arm_embodiment(source: EmbodimentSpec) -> EmbodimentSpec:
    """Create a lightweight single-left-arm embodiment view for fast SysID rollouts."""
    return EmbodimentSpec(
        name=f"{source.name}_sysid_arm",
        description="Single left arm view for system identification",
        arms={"left": ArmMountSpec("left", source.arms["left"].base_pos, source.arms["left"].base_rpy)},
        source_format=source.source_format,
        sample_rate_hz=source.sample_rate_hz,
        units=source.units,
        quaternion_order=source.quaternion_order,
        frame_to_world_rpy=source.frame_to_world_rpy,
        frame_to_world_pos=source.frame_to_world_pos,
        joint_map=None,
    )


def generate_multisine_trajectory(
    t: np.ndarray,
    arm: ArmModelSpec,
    cfg: SysIDConfig,
    seed: int,
    q_center: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Schroeder-phased multisine joint position & velocity targets for persistent excitation."""
    rng = np.random.default_rng(seed)
    if q_center is None:
        q_center = np.array([0.0, 0.35, 0.65, 0.0, 0.70, 0.0], dtype=np.float64)
    freqs = np.linspace(cfg.base_freq_hz, cfg.max_freq_hz, cfg.num_harmonics)
    q_des = np.tile(q_center, (len(t), 1))
    qd_des = np.zeros_like(q_des)
    # Soft ramp envelope to avoid step impulse at t=0
    ramp = np.minimum(1.0, t / 0.4)
    ramp_d = np.where(t < 0.4, 1.0 / 0.4, 0.0)
    for j in range(arm.dof):
        amp = cfg.joint_amplitudes_rad[j] / np.sqrt(cfg.num_harmonics)
        phases = np.array(
            [np.pi * (h * (h + 1)) / cfg.num_harmonics for h in range(cfg.num_harmonics)]
        ) + rng.uniform(0.0, 2.0 * np.pi)
        wave = np.zeros_like(t)
        wave_d = np.zeros_like(t)
        for h, f in enumerate(freqs):
            w = 2.0 * np.pi * f
            wave += amp * np.sin(w * t + phases[h])
            wave_d += amp * w * np.cos(w * t + phases[h])
        q_des[:, j] += ramp * wave
        qd_des[:, j] += ramp * wave_d + ramp_d * wave
    q_des = np.clip(q_des, arm.lower_limits * 0.85, arm.upper_limits * 0.85)
    return q_des, qd_des


def simulate_excitation_episode(
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    cfg: SysIDConfig,
    overrides: PhysicsOverrides | None,
    duration_s: float,
    seed: int,
    noisy: bool = False,
    zero_offset_rad: np.ndarray | None = None,
    latency_steps: int = 0,
    q_des_override: np.ndarray | None = None,
    qd_des_override: np.ndarray | None = None,
    model_cache: tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjModel, mujoco.MjData, dict[str, np.ndarray | int]] | None = None,
) -> dict[str, np.ndarray]:
    """Run closed-loop PD + nominal gravity-comp excitation rollout and log at log_rate_hz."""
    if model_cache is not None:
        model, data, nom_model, nom_data, idx = model_cache
        mujoco.mj_resetData(model, data)
        if overrides is not None:
            dof_adr = idx["dof_adr"]
            act_id = idx["act_id"]
            if overrides.damping_scale is not None:
                model.dof_damping[dof_adr] = np.array([j.damping for j in arm.joints]) * overrides.damping_scale
            if overrides.armature_scale is not None:
                model.dof_armature[dof_adr] = np.array([j.armature for j in arm.joints]) * overrides.armature_scale
            if overrides.frictionloss_scale is not None:
                model.dof_frictionloss[dof_adr] = np.array([j.frictionloss for j in arm.joints]) * overrides.frictionloss_scale
            if overrides.motor_gain_scale is not None:
                model.actuator_gear[act_id, 0] = overrides.motor_gain_scale
            b6 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_link_6")
            model.body_mass[b6] = arm.joints[5].link_mass + overrides.payload_mass_delta_kg
            mujoco.mj_setConst(model, data)
    else:
        single_emb = make_single_arm_embodiment(embodiment)
        model, data, _ = compile_scene(single_emb, arm, task="empty", overrides=overrides, timestep=cfg.sim_dt_s)
        idx = get_arm_indices(model, arm, "left")
        nom_model, nom_data, _ = compile_scene(single_emb, arm, task="empty", overrides=None, timestep=cfg.sim_dt_s)

    q_init = np.array([0.0, 0.35, 0.65, 0.0, 0.70, 0.0], dtype=np.float64)
    data.qpos[idx["qpos_adr"]] = q_init
    mujoco.mj_forward(model, data)

    n_sim = int(round(duration_s / cfg.sim_dt_s))
    log_stride = max(1, int(round(1.0 / (cfg.log_rate_hz * cfg.sim_dt_s))))
    t_sim = np.arange(n_sim, dtype=np.float64) * cfg.sim_dt_s
    if q_des_override is not None and qd_des_override is not None:
        q_des, qd_des = q_des_override, qd_des_override
    else:
        q_des, qd_des = generate_multisine_trajectory(t_sim, arm, cfg, seed=seed, q_center=q_init)

    # Soft SysID excitation gains (lower feedback stiffness lets dynamics, friction & gain mismatch dominate!)
    kp = np.array([j.kp for j in arm.joints], dtype=np.float64) * 0.45
    kd = np.array([j.kd for j in arm.joints], dtype=np.float64) * 0.55
    rng = np.random.default_rng(seed + 1001)
    lat = LatencyBuffer(latency_steps, arm.dof)

    ts_log, q_log, qd_log, tau_log, qdes_log, qddes_log, eef_log = [], [], [], [], [], [], []
    offset = zero_offset_rad if zero_offset_rad is not None else np.zeros(arm.dof, dtype=np.float64)

    for k in range(n_sim):
        q_true = data.qpos[idx["qpos_adr"]].copy()
        qd_true = data.qvel[idx["dof_adr"]].copy()
        if noisy:
            q_obs = q_true + offset + rng.normal(0.0, cfg.encoder_noise_std_rad, size=arm.dof)
            qd_obs = qd_true + rng.normal(0.0, 0.012, size=arm.dof)
        else:
            q_obs = q_true + offset
            qd_obs = qd_true

        # Nominal inverse-dynamics gravity compensation using observed joint angles
        nom_data.qpos[idx["qpos_adr"]] = q_obs
        nom_data.qvel[idx["dof_adr"]] = 0.0
        mujoco.mj_forward(nom_model, nom_data)
        g_nom = nom_data.qfrc_bias[idx["dof_adr"]].copy()

        tau_raw = kp * (q_des[k] - q_obs) + kd * (qd_des[k] - qd_obs) + g_nom
        tau_raw = np.clip(tau_raw, -arm.torque_limits, arm.torque_limits)
        tau_cmd = lat.push_and_pop(tau_raw) if latency_steps > 0 else tau_raw
        if noisy:
            tau_logged = tau_cmd + rng.normal(0.0, cfg.torque_noise_std_nm, size=arm.dof)
        else:
            tau_logged = tau_cmd

        data.ctrl[idx["act_id"]] = tau_cmd
        data.ctrl[idx["jaw_act"]] = 0.025
        mujoco.mj_step(model, data)

        if k % log_stride == 0:
            jitter = rng.normal(0.0, cfg.timestamp_jitter_s) if noisy and k > 0 else 0.0
            ts_log.append(max(0.0, t_sim[k] + jitter))
            q_log.append(q_obs)
            qd_log.append(qd_obs)
            tau_log.append(tau_logged)
            qdes_log.append(q_des[k])
            qddes_log.append(qd_des[k])
            eef_true = data.site_xpos[idx["tcp_site"]].copy()
            eef_obs = eef_true + (rng.normal(0.0, 0.0015, size=3) if noisy else 0.0)
            eef_log.append(eef_obs)

    return {
        "t": np.asarray(ts_log, dtype=np.float64),
        "q": np.asarray(q_log, dtype=np.float64),
        "qd": np.asarray(qd_log, dtype=np.float64),
        "tau": np.asarray(tau_log, dtype=np.float64),
        "eef_pos": np.asarray(eef_log, dtype=np.float64),
        "q_des": np.asarray(qdes_log, dtype=np.float64),
        "qd_des": np.asarray(qddes_log, dtype=np.float64),
        "q_des_sim": q_des,
        "qd_des_sim": qd_des,
    }
