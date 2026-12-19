"""Parametric MJCF builder generating bimanual scenes from the canonical EmbodimentRegistry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from twinbench.data.transforms import rotmat_to_quat_wxyz, rpy_to_rotmat
from twinbench.sim.embodiment import ArmModelSpec, ArmMountSpec, EmbodimentSpec


SceneTask = Literal["reach_track", "pick_place", "bimanual_lift", "empty"]


@dataclass
class PhysicsOverrides:
    """Optional multiplicative/additive parameter overrides for SysID & Domain Randomization."""

    damping_scale: np.ndarray | None = None
    armature_scale: np.ndarray | None = None
    frictionloss_scale: np.ndarray | None = None
    motor_gain_scale: np.ndarray | None = None
    payload_mass_delta_kg: float = 0.0
    obj_mass_scale: float = 1.0
    obj_friction_scale: float = 1.0


def _fmt(vals: tuple[float, ...] | list[float] | np.ndarray) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def _cylinder_inertia(mass: float, radius: float, length: float) -> tuple[float, float, float]:
    """Principal moments (Ixx, Iyy, Izz) of a solid cylinder aligned with Z."""
    ixx = mass * (3.0 * radius * radius + length * length) / 12.0
    iyy = ixx
    izz = 0.5 * mass * radius * radius
    return (max(ixx, 1e-5), max(iyy, 1e-5), max(izz, 1e-5))


def _box_inertia(mass: float, sx: float, sy: float, sz: float) -> tuple[float, float, float]:
    """Principal moments of a solid box with full dimensions (sx, sy, sz)."""
    return (
        max(mass * (sy * sy + sz * sz) / 12.0, 1e-5),
        max(mass * (sx * sx + sz * sz) / 12.0, 1e-5),
        max(mass * (sx * sx + sy * sy) / 12.0, 1e-5),
    )


def _build_arm_body_xml(
    side: str,
    mount: ArmMountSpec,
    arm: ArmModelSpec,
    overrides: PhysicsOverrides | None = None,
    single_arm_color: bool = False,
) -> tuple[str, str]:
    """Return (worldbody_xml, actuator_xml) for one 6-DOF arm + parallel-jaw gripper."""
    prefix = f"{side}_"
    quat_wxyz = rotmat_to_quat_wxyz(rpy_to_rotmat(mount.base_rpy))
    body_rgba = "0.20 0.45 0.72 1" if side == "left" else "0.78 0.36 0.22 1"
    if single_arm_color:
        body_rgba = "0.20 0.45 0.72 1"
    accent_rgba = "0.18 0.21 0.26 1"

    lines: list[str] = []
    actuators: list[str] = []
    indent = "    "
    lines.append(
        f'{indent}<body name="{prefix}base" pos="{_fmt(mount.base_pos)}" quat="{_fmt(quat_wxyz)}">'
    )
    ped_h = arm.base_pedestal_height
    ped_ixx, ped_iyy, ped_izz = _cylinder_inertia(2.5, 0.068, ped_h)
    lines.append(
        f'{indent}  <inertial pos="0 0 {ped_h * 0.5:.6f}" mass="2.500000" '
        f'diaginertia="{ped_ixx:.6f} {ped_iyy:.6f} {ped_izz:.6f}"/>'
    )
    lines.append(
        f'{indent}  <geom name="{prefix}pedestal" type="cylinder" pos="0 0 {ped_h * 0.5:.6f}" '
        f'size="0.068 {ped_h * 0.5:.6f}" rgba="{accent_rgba}" contype="1" conaffinity="1"/>'
    )

    depth = 1
    for i, j in enumerate(arm.joints):
        ind = indent + "  " * depth
        damp_s = float(overrides.damping_scale[i]) if overrides and overrides.damping_scale is not None else 1.0
        arm_s = float(overrides.armature_scale[i]) if overrides and overrides.armature_scale is not None else 1.0
        fric_s = (
            float(overrides.frictionloss_scale[i]) if overrides and overrides.frictionloss_scale is not None else 1.0
        )
        gain_s = float(overrides.motor_gain_scale[i]) if overrides and overrides.motor_gain_scale is not None else 1.0

        damping = j.damping * damp_s
        armature = j.armature * arm_s
        frictionloss = j.frictionloss * fric_s
        mass = j.link_mass + (overrides.payload_mass_delta_kg if (overrides and i == 5) else 0.0)
        ixx, iyy, izz = _cylinder_inertia(mass, j.link_radius, j.link_length)

        lines.append(f'{ind}<body name="{prefix}link_{i + 1}" pos="{_fmt(j.offset)}">')
        lines.append(
            f'{ind}  <inertial pos="0 0 {j.link_length * 0.5:.6f}" mass="{mass:.6f}" '
            f'diaginertia="{ixx:.6f} {iyy:.6f} {izz:.6f}"/>'
        )
        lines.append(
            f'{ind}  <joint name="{prefix}{j.name}" type="hinge" axis="{_fmt(j.axis)}" '
            f'range="{j.range[0]:.6f} {j.range[1]:.6f}" damping="{damping:.6f}" '
            f'armature="{armature:.6f}" frictionloss="{frictionloss:.6f}" limited="true"/>'
        )
    # Joint housing sphere (slightly smaller than capsule radius so surface shading stays clean)
        lines.append(
            f'{ind}  <geom name="{prefix}joint_vis_{i + 1}" type="sphere" pos="0 0 0" '
            f'size="{j.link_radius * 1.04:.6f}" rgba="{accent_rgba}" contype="0" conaffinity="0"/>'
        )
        # Link cylinder/capsule (skip hemisphere penetration on link_1 base joint)
        if i == 0:
            lines.append(
                f'{ind}  <geom name="{prefix}link_geom_{i + 1}" type="cylinder" '
                f'pos="0 0 {j.link_length * 0.5 + 0.003:.6f}" size="{j.link_radius:.6f} {max(j.link_length * 0.5 - 0.003, 0.01):.6f}" '
                f'rgba="{body_rgba}" contype="1" conaffinity="1"/>'
            )
        else:
            lines.append(
                f'{ind}  <geom name="{prefix}link_geom_{i + 1}" type="capsule" '
                f'fromto="0 0 0 0 0 {j.link_length:.6f}" size="{j.link_radius:.6f}" '
                f'rgba="{body_rgba if i % 2 == 0 else "0.86 0.88 0.91 1"}" '
                f'contype="1" conaffinity="1"/>'
            )
        # Torque motor actuator (scaled by motor_gain_scale to model actuator mismatch cleanly!)
        lim = j.torque_limit
        actuators.append(
            f'    <motor name="{prefix}act_{j.name}" joint="{prefix}{j.name}" '
            f'gear="{gain_s:.6f}" ctrllimited="true" ctrlrange="{-lim:.6f} {lim:.6f}"/>'
        )
        depth += 1

    # Gripper palm & TCP site
    g = arm.gripper
    ind = indent + "  " * depth
    p_ixx, p_iyy, p_izz = _box_inertia(0.28, 0.045, 0.095, 0.032)
    lines.append(f'{ind}<body name="{prefix}gripper_palm" pos="{_fmt(g.palm_offset)}">')
    lines.append(
        f'{ind}  <inertial pos="0 0 0.015" mass="0.280000" '
        f'diaginertia="{p_ixx:.6f} {p_iyy:.6f} {p_izz:.6f}"/>'
    )
    lines.append(
        f'{ind}  <geom name="{prefix}palm_geom" type="box" pos="0 0 0.012" size="0.022 0.048 0.014" '
        f'rgba="{accent_rgba}" contype="1" conaffinity="1"/>'
    )
    tcp_rel_z = g.tcp_offset[2] - g.palm_offset[2]
    lines.append(
        f'{ind}  <site name="{prefix}tcp" pos="0 0 {tcp_rel_z:.6f}" size="0.009" rgba="0.10 0.88 0.35 0.9"/>'
    )

    f_fric = f"{g.friction[0]:.4f} {g.friction[1]:.4f} {g.friction[2]:.4f}"
    # Left & Right prismatic jaws sliding along +/- Y
    for jside, sign in (("l", 1.0), ("r", -1.0)):
        jname = f"{prefix}jaw_{jside}"
        j_ixx, j_iyy, j_izz = _box_inertia(g.jaw_mass, 0.034, 0.012, 0.064)
        lines.append(f'{ind}  <body name="{prefix}jaw_body_{jside}" pos="0 {sign * 0.010:.6f} 0.052">')
        lines.append(
            f'{ind}    <inertial pos="0 0 0" mass="{g.jaw_mass:.6f}" '
            f'diaginertia="{j_ixx:.6f} {j_iyy:.6f} {j_izz:.6f}"/>'
        )
        lines.append(
            f'{ind}    <joint name="{jname}" type="slide" axis="0 {sign:.1f} 0" '
            f'range="0.0 {g.jaw_max_open:.6f}" damping="6.0" armature="0.02" limited="true"/>'
        )
        lines.append(
            f'{ind}    <geom name="{prefix}jaw_geom_{jside}" type="box" pos="0 0 0" '
            f'size="0.018 0.007 0.032" rgba="0.24 0.27 0.31 1" '
            f'condim="4" friction="{f_fric}" solimp="0.95 0.99 0.001" solref="0.012 1" '
            f'contype="1" conaffinity="1"/>'
        )
        lines.append(f'{ind}  </body>')
        actuators.append(
            f'    <position name="{prefix}act_jaw_{jside}" joint="{jname}" '
            f'kp="{g.kp:.2f}" kv="{g.kd:.2f}" ctrllimited="true" '
            f'ctrlrange="0.0 {g.jaw_max_open:.6f}" forcelimited="true" '
            f'forcerange="{-g.max_force:.2f} {g.max_force:.2f}"/>'
        )

    lines.append(f'{ind}</body>')
    for d in range(depth - 1, 0, -1):
        lines.append(indent + "  " * d + "</body>")
    lines.append(f"{indent}</body>")
    return "\n".join(lines), "\n".join(actuators)


def build_mjcf_xml(
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    task: SceneTask = "pick_place",
    overrides: PhysicsOverrides | None = None,
    timestep: float = 0.004,
) -> str:
    """Generate a full MuJoCo XML string from canonical specs."""
    arm_xml_parts: list[str] = []
    act_xml_parts: list[str] = []
    exclude_parts: list[str] = []
    for side in ("left", "right"):
        if side in embodiment.arms:
            b_xml, a_xml = _build_arm_body_xml(side, embodiment.arms[side], arm, overrides=overrides)
            arm_xml_parts.append(b_xml)
            act_xml_parts.append(a_xml)
            exclude_parts.append(f'    <exclude body1="{side}_base" body2="{side}_link_1"/>')
            exclude_parts.append(f'    <exclude body1="{side}_base" body2="{side}_link_2"/>')
            exclude_parts.append(f'    <exclude body1="{side}_link_5" body2="{side}_gripper_palm"/>')
            exclude_parts.append(f'    <exclude body1="{side}_link_6" body2="{side}_jaw_body_l"/>')
            exclude_parts.append(f'    <exclude body1="{side}_link_6" body2="{side}_jaw_body_r"/>')

    obj_mass_scale = overrides.obj_mass_scale if overrides else 1.0
    obj_fric_scale = overrides.obj_friction_scale if overrides else 1.0
    obj_fric = f"{1.4 * obj_fric_scale:.4f} {0.03 * obj_fric_scale:.4f} {0.005 * obj_fric_scale:.4f}"

    task_xml = ""
    if task == "pick_place":
        cmass = 0.14 * obj_mass_scale
        cixx, ciyy, cizz = _box_inertia(cmass, 0.046, 0.046, 0.050)
        task_xml = f"""
    <site name="place_target" pos="0.07 0.00 0.004" size="0.055 0.055 0.003" type="box" rgba="0.16 0.78 0.42 0.35"/>
    <body name="cube_obj" pos="0.06 0.18 0.025">
      <freejoint name="cube_free"/>
      <inertial pos="0 0 0" mass="{cmass:.6f}" diaginertia="{cixx:.6f} {ciyy:.6f} {cizz:.6f}"/>
      <geom name="cube_geom" type="box" size="0.023 0.023 0.025"
            rgba="0.93 0.62 0.12 1" condim="4" friction="{obj_fric}"
            solimp="0.95 0.99 0.001" solref="0.012 1"/>
    </body>"""
    elif task == "bimanual_lift":
        bmass = 0.36 * obj_mass_scale
        b_tot_mass = bmass + 0.04
        bixx, biyy, bizz = _box_inertia(b_tot_mass, 0.042, 0.42, 0.060)
        task_xml = f"""
    <site name="lift_target" pos="0.06 0.0 0.22" size="0.03 0.18 0.008" type="box" rgba="0.16 0.78 0.42 0.28"/>
    <body name="bar_obj" pos="0.06 0.0 0.030">
      <freejoint name="bar_free"/>
      <inertial pos="0 0 0" mass="{b_tot_mass:.6f}" diaginertia="{bixx:.6f} {biyy:.6f} {bizz:.6f}"/>
      <geom name="bar_geom" type="box" size="0.021 0.21 0.030"
            rgba="0.22 0.68 0.56 1" condim="4" friction="{obj_fric}"
            solimp="0.95 0.99 0.001" solref="0.012 1"/>
      <geom name="bar_handle_l" type="box" pos="0.0 0.175 0.0" size="0.0235 0.022 0.0308"
            rgba="0.95 0.78 0.20 1" condim="4" friction="{obj_fric}"/>
      <geom name="bar_handle_r" type="box" pos="0.0 -0.175 0.0" size="0.0235 0.022 0.0308"
            rgba="0.95 0.78 0.20 1" condim="4" friction="{obj_fric}"/>
    </body>"""
    elif task == "reach_track":
        task_xml = """
    <site name="target_l" pos="0.06 0.18 0.24" size="0.022" rgba="0.20 0.75 0.95 0.65"/>
    <site name="target_r" pos="0.06 -0.18 0.24" size="0.022" rgba="0.95 0.45 0.25 0.65"/>"""

    xml = f"""<mujoco model="{embodiment.name}_{task}">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="{timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" iterations="60" tolerance="1e-8"/>
  <visual>
    <global offwidth="1280" offheight="800"/>
    <headlight ambient="0.30 0.33 0.38" diffuse="0.45 0.45 0.44" specular="0.18 0.18 0.18"/>
    <rgba haze="0.88 0.91 0.95 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.90 0.96" rgb2="0.18 0.24 0.34" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.78 0.81 0.86" rgb2="0.69 0.73 0.79" width="512" height="512"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" reflectance="0.04"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.7 -0.8 1.6" dir="-0.4 0.45 -1.0" diffuse="0.58 0.57 0.54" specular="0.20 0.20 0.20"/>
    <light name="fill" pos="-0.8 0.8 1.2" dir="0.4 -0.4 -0.8" diffuse="0.25 0.28 0.34" specular="0.04 0.04 0.04"/>
    <geom name="table" type="box" pos="-0.08 0.0 -0.025" size="0.62 0.66 0.025" material="table_mat"
          condim="4" friction="1.1 0.02 0.005" contype="1" conaffinity="1"/>
    <geom name="floor" type="plane" pos="0 0 -0.70" size="3 3 0.1" rgba="0.55 0.59 0.65 1" contype="1" conaffinity="1"/>
{chr(10).join(arm_xml_parts)}{task_xml}
  </worldbody>
  <contact>
{chr(10).join(exclude_parts)}
  </contact>
  <actuator>
{chr(10).join(act_xml_parts)}
  </actuator>
</mujoco>
"""
    return xml


def compile_scene(
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    task: SceneTask = "pick_place",
    overrides: PhysicsOverrides | None = None,
    timestep: float = 0.004,
) -> tuple[mujoco.MjModel, mujoco.MjData, str]:
    xml = build_mjcf_xml(embodiment, arm, task=task, overrides=overrides, timestep=timestep)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, xml


def export_mjcf_file(
    path: str | Path,
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    task: SceneTask = "pick_place",
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    xml = build_mjcf_xml(embodiment, arm, task=task)
    out.write_text(xml, encoding="utf-8")
    return out


def get_arm_indices(model: mujoco.MjModel, arm: ArmModelSpec, side: str) -> dict[str, np.ndarray | int]:
    """Resolve qpos, dof, actuator, and tcp site indices cleanly by name."""
    j_qpos = []
    j_dof = []
    j_act = []
    for j in arm.joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{j.name}")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_act_{j.name}")
        j_qpos.append(int(model.jnt_qposadr[jid]))
        j_dof.append(int(model.jnt_dofadr[jid]))
        j_act.append(int(aid))
    jaw_l_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_act_jaw_l"))
    jaw_r_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_act_jaw_r"))
    jaw_l_j = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_jaw_l"))
    tcp_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp"))
    return {
        "qpos_adr": np.array(j_qpos, dtype=int),
        "dof_adr": np.array(j_dof, dtype=int),
        "act_id": np.array(j_act, dtype=int),
        "jaw_act": np.array([jaw_l_act, jaw_r_act], dtype=int),
        "jaw_qpos_adr": int(model.jnt_qposadr[jaw_l_j]),
        "tcp_site": tcp_sid,
    }
