"""Deterministic manipulation tasks with physics-grounded failure taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from twinbench.eval.policies import PolicySpec, TorquePolicyController
from twinbench.sim.controllers import LatencyBuffer, solve_dls_ik
from twinbench.sim.embodiment import ArmModelSpec, EmbodimentSpec
from twinbench.sim.mjcf_builder import PhysicsOverrides, compile_scene, get_arm_indices


R_DOWN_CUBE = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
R_DOWN_BAR = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


@dataclass
class EpisodeOutcome:
    task: str
    regime: str
    policy: str
    seed: int
    success: bool
    failure_mode: str
    tracking_rmse_m: float
    final_error_m: float
    cycle_time_s: float
    smoothness_jerk: float
    saturation_ratio: float
    max_tilt_rad: float
    max_obj_height_m: float
    final_obj_height_m: float


def _smooth_step(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * (3.0 - 2.0 * s)


def _dimensionless_jerk(q_hist: np.ndarray, dt: float) -> float:
    if len(q_hist) < 5:
        return 0.0
    vel = np.diff(q_hist, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    rms_jerk = float(np.sqrt(np.mean(jerk**2)))
    rms_vel = float(np.sqrt(np.mean(vel**2)))
    dur = len(q_hist) * dt
    return float(rms_jerk * (dur**2) / max(rms_vel, 1e-3))


def run_task_episode(
    task: str,
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    policy_spec: PolicySpec,
    regime: str,
    overrides: PhysicsOverrides | None,
    zero_offset_rad: np.ndarray,
    latency_steps: int,
    encoder_noise_std: float,
    sysid_params: dict[str, Any] | None,
    seed: int,
    sim_dt_s: float = 0.004,
    control_rate_hz: float = 50.0,
) -> EpisodeOutcome:
    """Execute one seeded task episode in MuJoCo and return metrics + failure diagnosis."""
    rng = np.random.default_rng(seed)
    model, data, _ = compile_scene(embodiment, arm, task=task, overrides=overrides, timestep=sim_dt_s)  # type: ignore[arg-type]

    # Nominal inverse-dynamics model used by controller (adds identified payload ONLY if use_sysid_comp)
    ctrl_ov = None
    if policy_spec.use_sysid_comp and sysid_params is not None:
        ctrl_ov = PhysicsOverrides(payload_mass_delta_kg=float(sysid_params.get("payload_mass_delta_kg", 0.0)))
    nom_model, _, _ = compile_scene(embodiment, arm, task="empty", overrides=ctrl_ov, timestep=sim_dt_s)

    idx_l = get_arm_indices(model, arm, "left")
    idx_r = get_arm_indices(model, arm, "right")
    nom_idx_l = get_arm_indices(nom_model, arm, "left")
    nom_idx_r = get_arm_indices(nom_model, arm, "right")

    ctrl_l = TorquePolicyController(policy_spec, arm, nom_model, nom_idx_l, sysid_params=sysid_params)
    ctrl_r = TorquePolicyController(policy_spec, arm, nom_model, nom_idx_r, sysid_params=sysid_params)

    total_lat = latency_steps + policy_spec.extra_delay_steps
    lat_l = LatencyBuffer(total_lat, arm.dof)
    lat_r = LatencyBuffer(total_lat, arm.dof)

    # Neutral ready posture pointing over the table
    q_home_l = np.array([-0.15, 0.55, 0.90, 0.0, 1.65, 0.0], dtype=np.float64)
    q_home_r = np.array([0.15, 0.55, 0.90, 0.0, 1.65, 0.0], dtype=np.float64)
    data.qpos[idx_l["qpos_adr"]] = q_home_l
    data.qpos[idx_r["qpos_adr"]] = q_home_r
    for side in ("left", "right"):
        for jside in ("l", "r"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_jaw_{jside}")
            data.qpos[model.jnt_qposadr[jid]] = arm.gripper.jaw_max_open

    # Task-specific object jitter
    cube_xy = np.array([0.06 + rng.uniform(-0.025, 0.025), 0.18 + rng.uniform(-0.025, 0.025)])
    place_xy = np.array([0.07 + rng.uniform(-0.015, 0.015), 0.00 + rng.uniform(-0.015, 0.015)])
    bar_x = 0.06 + rng.uniform(-0.020, 0.020)

    if task == "pick_place":
        cj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        cadr = model.jnt_qposadr[cj]
        data.qpos[cadr : cadr + 3] = [cube_xy[0], cube_xy[1], 0.025]
        data.qpos[cadr + 3 : cadr + 7] = [1.0, 0.0, 0.0, 0.0]
        ps = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "place_target")
        model.site_pos[ps] = [place_xy[0], place_xy[1], 0.004]
    elif task == "bimanual_lift":
        bj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bar_free")
        badr = model.jnt_qposadr[bj]
        data.qpos[badr : badr + 3] = [bar_x, 0.0, 0.030]
        data.qpos[badr + 3 : badr + 7] = [1.0, 0.0, 0.0, 0.0]

    mujoco.mj_forward(model, data)

    horizon_map = {"reach_track": 3.6, "pick_place": 5.0, "bimanual_lift": 4.8}
    horizon_s = horizon_map[task]
    n_sim = int(round(horizon_s / sim_dt_s))
    ctrl_stride = max(1, int(round(1.0 / (control_rate_hz * sim_dt_s))))
    ctrl_dt = ctrl_stride * sim_dt_s

    # Pre-solve IK waypoints cleanly for pick_place / bimanual_lift so execution is deterministic & fast
    ik_ok = True
    wp_l: dict[str, np.ndarray] = {}
    wp_r: dict[str, np.ndarray] = {}

    # Settle scratch data for IK (matches nom_model dimension, independent of freejoint objects!)
    ik_data = mujoco.MjData(nom_model)
    ik_data.qpos[nom_idx_l["qpos_adr"]] = q_home_l
    ik_data.qpos[nom_idx_r["qpos_adr"]] = q_home_r

    if task == "pick_place":
        for key, pos in [
            ("above_pick", np.array([cube_xy[0], cube_xy[1], 0.16])),
            ("pick", np.array([cube_xy[0], cube_xy[1], 0.033])),
            ("lift", np.array([cube_xy[0], cube_xy[1], 0.17])),
            ("above_place", np.array([place_xy[0], place_xy[1], 0.16])),
            ("place", np.array([place_xy[0], place_xy[1], 0.052])),
        ]:
            seed_q = q_home_l if not wp_l else list(wp_l.values())[-1]
            q_sol, ok, _ = solve_dls_ik(
                nom_model, ik_data, seed_q, nom_idx_l["qpos_adr"], nom_idx_l["dof_adr"], nom_idx_l["tcp_site"],
                arm, pos, R_DOWN_CUBE, max_iters=50, pos_tol=2e-3, rot_tol=2.5e-2,
            )
            wp_l[key] = q_sol
            ik_ok = ik_ok and ok
    elif task == "bimanual_lift":
        for key, z in [("above", 0.15), ("grab", 0.036), ("lift", 0.22)]:
            sl_q = q_home_l if not wp_l else list(wp_l.values())[-1]
            sr_q = q_home_r if not wp_r else list(wp_r.values())[-1]
            ql_sol, okl, _ = solve_dls_ik(
                nom_model, ik_data, sl_q, nom_idx_l["qpos_adr"], nom_idx_l["dof_adr"], nom_idx_l["tcp_site"],
                arm, np.array([bar_x, 0.175, z]), R_DOWN_BAR, max_iters=50, pos_tol=2e-3, rot_tol=2.5e-2,
            )
            qr_sol, okr, _ = solve_dls_ik(
                nom_model, ik_data, sr_q, nom_idx_r["qpos_adr"], nom_idx_r["dof_adr"], nom_idx_r["tcp_site"],
                arm, np.array([bar_x, -0.175, z]), R_DOWN_BAR, max_iters=50, pos_tol=2e-3, rot_tol=2.5e-2,
            )
            wp_l[key] = ql_sol
            wp_r[key] = qr_sol
            ik_ok = ik_ok and okl and okr

    # Target trajectory closure
    phase_rand = rng.uniform(0.0, 0.6)
    center_l = np.array([0.04 + rng.uniform(-0.02, 0.02), 0.18 + rng.uniform(-0.02, 0.02), 0.23])
    center_r = np.array([0.04 + rng.uniform(-0.02, 0.02), -0.18 + rng.uniform(-0.02, 0.02), 0.23])

    q_des_l = q_home_l.copy()
    q_des_r = q_home_r.copy()
    qd_des_l = np.zeros(arm.dof)
    qd_des_r = np.zeros(arm.dof)
    jaw_cmd_l = arm.gripper.jaw_max_open
    jaw_cmd_r = arm.gripper.jaw_max_open
    grip_closed_cube = policy_spec.grip_close_override if policy_spec.grip_close_override is not None else 0.004
    grip_closed_bar = policy_spec.grip_close_override if policy_spec.grip_close_override is not None else 0.004

    track_errs: list[float] = []
    q_hist: list[np.ndarray] = []
    sat_steps = 0
    total_steps = 0
    max_obj_z = 0.0
    max_tilt = 0.0
    cycle_time_s = horizon_s
    task_done_time: float | None = None
    prev_q_des_l = q_home_l.copy()
    prev_q_des_r = q_home_r.copy()
    ref_pos_l = center_l.copy()
    ref_pos_r = center_r.copy()

    # For IK tracking in reach_track
    last_ik_l = q_home_l.copy()
    last_ik_r = q_home_r.copy()

    for k in range(n_sim):
        t = k * sim_dt_s
        if k % ctrl_stride == 0:
            if task == "reach_track":
                ref_pos_l = center_l + np.array([0.07 * np.sin(1.4 * t + phase_rand), 0.06 * np.cos(1.4 * t), 0.05 * np.sin(2.1 * t)])
                ref_pos_r = center_r + np.array([0.07 * np.sin(1.4 * t + phase_rand), -0.06 * np.cos(1.4 * t), 0.05 * np.cos(2.1 * t)])
                q_des_l, _, _ = solve_dls_ik(
                    nom_model, ik_data, last_ik_l, nom_idx_l["qpos_adr"], nom_idx_l["dof_adr"], nom_idx_l["tcp_site"],
                    arm, ref_pos_l, R_DOWN_CUBE, max_iters=14, pos_tol=3e-3,
                )
                q_des_r, _, _ = solve_dls_ik(
                    nom_model, ik_data, last_ik_r, nom_idx_r["qpos_adr"], nom_idx_r["dof_adr"], nom_idx_r["tcp_site"],
                    arm, ref_pos_r, R_DOWN_CUBE, max_iters=14, pos_tol=3e-3,
                )
                last_ik_l, last_ik_r = q_des_l.copy(), q_des_r.copy()
                jaw_cmd_l = 0.025
                jaw_cmd_r = 0.025
            elif task == "pick_place":
                q_des_r = q_home_r
                jaw_cmd_r = arm.gripper.jaw_max_open
                if t < 1.0:
                    s = _smooth_step(t / 1.0)
                    q_des_l = (1 - s) * q_home_l + s * wp_l["above_pick"]
                    jaw_cmd_l = arm.gripper.jaw_max_open
                elif t < 1.8:
                    s = _smooth_step((t - 1.0) / 0.8)
                    q_des_l = (1 - s) * wp_l["above_pick"] + s * wp_l["pick"]
                    jaw_cmd_l = arm.gripper.jaw_max_open
                elif t < 2.3:
                    q_des_l = wp_l["pick"]
                    jaw_cmd_l = grip_closed_cube
                elif t < 3.2:
                    s = _smooth_step((t - 2.3) / 0.9)
                    q_des_l = (1 - s) * wp_l["pick"] + s * wp_l["lift"]
                    jaw_cmd_l = grip_closed_cube
                elif t < 4.1:
                    s = _smooth_step((t - 3.2) / 0.9)
                    q_des_l = (1 - s) * wp_l["lift"] + s * wp_l["above_place"]
                    jaw_cmd_l = grip_closed_cube
                elif t < 4.6:
                    s = _smooth_step((t - 4.1) / 0.5)
                    q_des_l = (1 - s) * wp_l["above_place"] + s * wp_l["place"]
                    jaw_cmd_l = grip_closed_cube
                else:
                    q_des_l = wp_l["place"]
                    jaw_cmd_l = arm.gripper.jaw_max_open
            elif task == "bimanual_lift":
                if t < 1.0:
                    s = _smooth_step(t / 1.0)
                    q_des_l = (1 - s) * q_home_l + s * wp_l["above"]
                    q_des_r = (1 - s) * q_home_r + s * wp_r["above"]
                    jaw_cmd_l = jaw_cmd_r = arm.gripper.jaw_max_open
                elif t < 1.9:
                    s = _smooth_step((t - 1.0) / 0.9)
                    q_des_l = (1 - s) * wp_l["above"] + s * wp_l["grab"]
                    q_des_r = (1 - s) * wp_r["above"] + s * wp_r["grab"]
                    jaw_cmd_l = jaw_cmd_r = arm.gripper.jaw_max_open
                elif t < 2.4:
                    q_des_l, q_des_r = wp_l["grab"], wp_r["grab"]
                    jaw_cmd_l = jaw_cmd_r = grip_closed_bar
                elif t < 3.6:
                    s = _smooth_step((t - 2.4) / 1.2)
                    q_des_l = (1 - s) * wp_l["grab"] + s * wp_l["lift"]
                    q_des_r = (1 - s) * wp_r["grab"] + s * wp_r["lift"]
                    jaw_cmd_l = jaw_cmd_r = grip_closed_bar
                else:
                    q_des_l, q_des_r = wp_l["lift"], wp_r["lift"]
                    jaw_cmd_l = jaw_cmd_r = grip_closed_bar

            qd_des_l = np.clip((q_des_l - prev_q_des_l) / ctrl_dt, -arm.vel_limits, arm.vel_limits)
            qd_des_r = np.clip((q_des_r - prev_q_des_r) / ctrl_dt, -arm.vel_limits, arm.vel_limits)
            prev_q_des_l, prev_q_des_r = q_des_l.copy(), q_des_r.copy()

            # Track metrics
            if task == "reach_track":
                el = float(np.linalg.norm(data.site_xpos[idx_l["tcp_site"]] - ref_pos_l))
                er = float(np.linalg.norm(data.site_xpos[idx_r["tcp_site"]] - ref_pos_r))
                track_errs.append(0.5 * (el + er))
            else:
                track_errs.append(float(np.linalg.norm(q_des_l - data.qpos[idx_l["qpos_adr"]])))
            q_hist.append(data.qpos[idx_l["qpos_adr"]].copy())

            if task == "pick_place":
                cbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube_obj")
                cz = float(data.xpos[cbid, 2])
                max_obj_z = max(max_obj_z, cz)
            elif task == "bimanual_lift":
                bbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bar_obj")
                bz = float(data.xpos[bbid, 2])
                max_obj_z = max(max_obj_z, bz)
                # Bar local Y-axis in world frame; tilt = angle from horizontal plane
                bmat = data.xmat[bbid].reshape(3, 3)
                y_axis = bmat[:, 1]
                tilt = float(abs(np.arcsin(np.clip(y_axis[2], -1.0, 1.0))))
                if bz > 0.08:
                    max_tilt = max(max_tilt, tilt)
                if task_done_time is None and t > 2.6 and bz > 0.165 and tilt < 0.14:
                    task_done_time = t

        # Low-level torque control with sensor noise + zero offset + latency
        ql_obs = data.qpos[idx_l["qpos_adr"]] + zero_offset_rad + rng.normal(0.0, encoder_noise_std, size=arm.dof)
        qdl_obs = data.qvel[idx_l["dof_adr"]] + rng.normal(0.0, encoder_noise_std * 4.0, size=arm.dof)
        qr_obs = data.qpos[idx_r["qpos_adr"]] + zero_offset_rad + rng.normal(0.0, encoder_noise_std, size=arm.dof)
        qdr_obs = data.qvel[idx_r["dof_adr"]] + rng.normal(0.0, encoder_noise_std * 4.0, size=arm.dof)

        tau_l_raw, sat_l = ctrl_l.compute_torque(ql_obs, qdl_obs, q_des_l, qd_des_l)
        tau_r_raw, sat_r = ctrl_r.compute_torque(qr_obs, qdr_obs, q_des_r, qd_des_r)
        tau_l = lat_l.push_and_pop(tau_l_raw) if total_lat > 0 else tau_l_raw
        tau_r = lat_r.push_and_pop(tau_r_raw) if total_lat > 0 else tau_r_raw

        sat_steps += int(sat_l or sat_r)
        total_steps += 1

        data.ctrl[idx_l["act_id"]] = tau_l
        data.ctrl[idx_r["act_id"]] = tau_r
        data.ctrl[idx_l["jaw_act"]] = jaw_cmd_l
        data.ctrl[idx_r["jaw_act"]] = jaw_cmd_r
        mujoco.mj_step(model, data)

    # Evaluate final task outcome & failure mode taxonomy
    tracking_rmse = float(np.sqrt(np.mean(np.square(track_errs)))) if track_errs else 0.0
    final_err = float(track_errs[-1]) if track_errs else 0.0
    sat_ratio = sat_steps / max(total_steps, 1)
    jerk = _dimensionless_jerk(np.asarray(q_hist, dtype=np.float64), ctrl_dt)
    final_obj_z = 0.0
    success = False
    failure_mode = "none"

    if not ik_ok:
        failure_mode = "ik_unreachable"
    elif task == "reach_track":
        # Precision assembly tolerance: RMS tracking <= 0.021 m AND final <= 0.016 m
        if tracking_rmse <= 0.021 and final_err <= 0.016:
            success = True
            cycle_time_s = horizon_s
        elif sat_ratio > 0.12:
            failure_mode = "joint_saturation"
        else:
            failure_mode = "tracking_error"
    elif task == "pick_place":
        cbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube_obj")
        cpos = data.xpos[cbid].copy()
        final_obj_z = float(cpos[2])
        dist_xy = float(np.linalg.norm(cpos[:2] - place_xy))
        final_err = dist_xy
        if max_obj_z < 0.075:
            failure_mode = "grasp_missed"
        elif final_obj_z < 0.015 or (max_obj_z >= 0.095 and dist_xy > 0.12):
            failure_mode = "grasp_slip_drop"
        elif dist_xy > 0.075:
            failure_mode = "placement_error"
        else:
            success = True
            cycle_time_s = horizon_s
    elif task == "bimanual_lift":
        bbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bar_obj")
        bpos = data.xpos[bbid].copy()
        final_obj_z = float(bpos[2])
        bmat = data.xmat[bbid].reshape(3, 3)
        final_tilt = float(abs(np.arcsin(np.clip(bmat[2, 1], -1.0, 1.0))))
        max_tilt = max(max_tilt, final_tilt)
        final_err = float(abs(0.22 - final_obj_z))
        if max_obj_z < 0.065:
            failure_mode = "grasp_missed"
        elif final_obj_z < 0.08 and max_obj_z >= 0.09:
            failure_mode = "bar_drop"
        elif final_tilt > 0.14 or max_tilt > 0.22:
            failure_mode = "bimanual_tilt_desync"
        elif final_obj_z < 0.165:
            failure_mode = "insufficient_lift_height"
        else:
            success = True
            cycle_time_s = task_done_time if task_done_time is not None else horizon_s

    return EpisodeOutcome(
        task=task,
        regime=regime,
        policy=policy_spec.name,
        seed=seed,
        success=success,
        failure_mode=failure_mode,
        tracking_rmse_m=round(tracking_rmse, 5),
        final_error_m=round(final_err, 5),
        cycle_time_s=round(cycle_time_s, 3),
        smoothness_jerk=round(jerk, 2),
        saturation_ratio=round(sat_ratio, 4),
        max_tilt_rad=round(max_tilt, 4),
        max_obj_height_m=round(max_obj_z, 4),
        final_obj_height_m=round(final_obj_z, 4),
    )
