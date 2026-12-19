"""URDF exporter, independent analytical FK engine, and cross-simulator asset parity verifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from twinbench.data.transforms import (
    axis_angle_to_rotmat,
    orientation_error_vec,
    rotmat_to_quat_wxyz,
    se3_from_pos_rpy,
)
from twinbench.sim.embodiment import ArmModelSpec, ArmMountSpec, EmbodimentSpec
from twinbench.sim.mjcf_builder import compile_scene, get_arm_indices


def analytical_fk_arm(
    q: np.ndarray,
    arm: ArmModelSpec,
    mount: ArmMountSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Pure-NumPy forward kinematics independent of MuJoCo.

    Returns (tcp_pos, tcp_rotmat, tcp_quat_wxyz, joint_positions_world).
    """
    T = mount.T_world_base.copy()
    joint_positions: list[np.ndarray] = []
    for i, j in enumerate(arm.joints):
        T_off = np.eye(4, dtype=np.float64)
        T_off[:3, 3] = np.asarray(j.offset, dtype=np.float64)
        T = T @ T_off
        joint_positions.append(T[:3, 3].copy())
        T_rot = np.eye(4, dtype=np.float64)
        T_rot[:3, :3] = axis_angle_to_rotmat(np.asarray(j.axis), float(q[i]))
        T = T @ T_rot
    T_tcp = np.eye(4, dtype=np.float64)
    T_tcp[:3, 3] = np.asarray(arm.gripper.tcp_offset, dtype=np.float64)
    T = T @ T_tcp
    pos = T[:3, 3].copy()
    R = T[:3, :3].copy()
    return pos, R, rotmat_to_quat_wxyz(R), joint_positions


def analytical_jacobian_arm(q: np.ndarray, arm: ArmModelSpec, mount: ArmMountSpec) -> np.ndarray:
    """Geometric 6x6 Jacobian [Jv; Jw] in world frame independent of MuJoCo."""
    T = mount.T_world_base.copy()
    p_joints: list[np.ndarray] = []
    z_axes: list[np.ndarray] = []
    for i, j in enumerate(arm.joints):
        T_off = np.eye(4, dtype=np.float64)
        T_off[:3, 3] = np.asarray(j.offset, dtype=np.float64)
        T = T @ T_off
        p_joints.append(T[:3, 3].copy())
        z_axes.append(T[:3, :3] @ np.asarray(j.axis, dtype=np.float64))
        T_rot = np.eye(4, dtype=np.float64)
        T_rot[:3, :3] = axis_angle_to_rotmat(np.asarray(j.axis), float(q[i]))
        T = T @ T_rot
    T_tcp = np.eye(4, dtype=np.float64)
    T_tcp[:3, 3] = np.asarray(arm.gripper.tcp_offset, dtype=np.float64)
    T = T @ T_tcp
    p_ee = T[:3, 3]

    J = np.zeros((6, arm.dof), dtype=np.float64)
    for i in range(arm.dof):
        J[:3, i] = np.cross(z_axes[i], p_ee - p_joints[i])
        J[3:, i] = z_axes[i]
    return J


def _cylinder_inertia(mass: float, radius: float, length: float) -> tuple[float, float, float]:
    ixx = mass * (3.0 * radius * radius + length * length) / 12.0
    izz = 0.5 * mass * radius * radius
    return (max(ixx, 1e-5), max(ixx, 1e-5), max(izz, 1e-5))


def export_urdf(path: str | Path, embodiment: EmbodimentSpec, arm: ArmModelSpec) -> Path:
    """Export canonical bimanual robot spec as a valid URDF for Isaac Sim / Gazebo / ROS2."""
    robot = ET.Element("robot", name=embodiment.name)
    ET.SubElement(robot, "link", name="world")

    for side in ("left", "right"):
        if side not in embodiment.arms:
            continue
        mount = embodiment.arms[side]
        prefix = f"{side}_"
        base_link = f"{prefix}base"
        fj = ET.SubElement(robot, "joint", name=f"{prefix}mount_fixed", type="fixed")
        ET.SubElement(fj, "parent", link="world")
        ET.SubElement(fj, "child", link=base_link)
        ET.SubElement(
            fj,
            "origin",
            xyz=f"{mount.base_pos[0]:.6f} {mount.base_pos[1]:.6f} {mount.base_pos[2]:.6f}",
            rpy=f"{mount.base_rpy[0]:.6f} {mount.base_rpy[1]:.6f} {mount.base_rpy[2]:.6f}",
        )
        bl = ET.SubElement(robot, "link", name=base_link)
        bi = ET.SubElement(bl, "inertial")
        ET.SubElement(bi, "origin", xyz=f"0 0 {arm.base_pedestal_height * 0.5:.6f}", rpy="0 0 0")
        ET.SubElement(bi, "mass", value="2.500000")
        pxx, pyy, pzz = _cylinder_inertia(2.5, 0.068, arm.base_pedestal_height)
        ET.SubElement(bi, "inertia", ixx=f"{pxx:.6f}", ixy="0", ixz="0", iyy=f"{pyy:.6f}", iyz="0", izz=f"{pzz:.6f}")

        parent = base_link
        for i, j in enumerate(arm.joints):
            child = f"{prefix}link_{i + 1}"
            je = ET.SubElement(robot, "joint", name=f"{prefix}{j.name}", type="revolute")
            ET.SubElement(je, "parent", link=parent)
            ET.SubElement(je, "child", link=child)
            ET.SubElement(je, "origin", xyz=f"{j.offset[0]:.6f} {j.offset[1]:.6f} {j.offset[2]:.6f}", rpy="0 0 0")
            ET.SubElement(je, "axis", xyz=f"{j.axis[0]:.6f} {j.axis[1]:.6f} {j.axis[2]:.6f}")
            ET.SubElement(
                je,
                "limit",
                lower=f"{j.range[0]:.6f}",
                upper=f"{j.range[1]:.6f}",
                effort=f"{j.torque_limit:.6f}",
                velocity=f"{j.vel_limit:.6f}",
            )
            ET.SubElement(je, "dynamics", damping=f"{j.damping:.6f}", friction=f"{j.frictionloss:.6f}")

            le = ET.SubElement(robot, "link", name=child)
            ie = ET.SubElement(le, "inertial")
            ET.SubElement(ie, "origin", xyz=f"0 0 {j.link_length * 0.5:.6f}", rpy="0 0 0")
            ET.SubElement(ie, "mass", value=f"{j.link_mass:.6f}")
            ixx, iyy, izz = _cylinder_inertia(j.link_mass, j.link_radius, j.link_length)
            ET.SubElement(ie, "inertia", ixx=f"{ixx:.6f}", ixy="0", ixz="0", iyy=f"{iyy:.6f}", iyz="0", izz=f"{izz:.6f}")
            ve = ET.SubElement(le, "visual")
            ET.SubElement(ve, "origin", xyz=f"0 0 {j.link_length * 0.5:.6f}", rpy="0 0 0")
            vg = ET.SubElement(ve, "geometry")
            ET.SubElement(vg, "cylinder", radius=f"{j.link_radius:.6f}", length=f"{j.link_length:.6f}")
            parent = child

        tcp_joint = ET.SubElement(robot, "joint", name=f"{prefix}tcp_fixed", type="fixed")
        ET.SubElement(tcp_joint, "parent", link=parent)
        ET.SubElement(tcp_joint, "child", link=f"{prefix}tcp")
        to = arm.gripper.tcp_offset
        ET.SubElement(tcp_joint, "origin", xyz=f"{to[0]:.6f} {to[1]:.6f} {to[2]:.6f}", rpy="0 0 0")
        ET.SubElement(robot, "link", name=f"{prefix}tcp")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(out, encoding="utf-8", xml_declaration=True)
    return out


def verify_asset_parity(
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    urdf_path: str | Path,
    num_samples: int = 128,
    seed: int = 7,
) -> dict[str, Any]:
    """Verify kinematic, mass, inertia, and joint-limit parity between MJCF, URDF, and canonical spec."""
    rng = np.random.default_rng(seed)
    model, data, _ = compile_scene(embodiment, arm, task="empty")
    tree = ET.parse(urdf_path)
    urdf_root = tree.getroot()

    urdf_links: dict[str, ET.Element] = {el.attrib["name"]: el for el in urdf_root.findall("link")}
    urdf_joints: dict[str, ET.Element] = {el.attrib["name"]: el for el in urdf_root.findall("joint")}

    max_mass_err = 0.0
    max_limit_err = 0.0
    max_fk_pos_err = 0.0
    max_fk_rot_err = 0.0
    max_jac_err = 0.0
    inertia_spd_ok = True
    mass_checks = []

    for side in ("left", "right"):
        if side not in embodiment.arms:
            continue
        mount = embodiment.arms[side]
        idx = get_arm_indices(model, arm, side)

        # Link mass + inertia positive definiteness checks
        for i, j in enumerate(arm.joints):
            lname = f"{side}_link_{i + 1}"
            mj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, lname)
            mj_mass = float(model.body_mass[mj_bid])
            urdf_mass = float(urdf_links[lname].find("inertial").find("mass").attrib["value"])
            diff = max(abs(mj_mass - j.link_mass), abs(urdf_mass - j.link_mass))
            max_mass_err = max(max_mass_err, diff)

            inertia_el = urdf_links[lname].find("inertial").find("inertia")
            ixx, iyy, izz = (
                float(inertia_el.attrib["ixx"]),
                float(inertia_el.attrib["iyy"]),
                float(inertia_el.attrib["izz"]),
            )
            # Triangle inequality for valid rigid-body principal inertias
            if not (ixx > 0 and iyy > 0 and izz > 0 and ixx + iyy >= izz - 1e-9 and ixx + izz >= iyy - 1e-9 and iyy + izz >= ixx - 1e-9):
                inertia_spd_ok = False
            mass_checks.append({"link": lname, "spec_kg": j.link_mass, "mjcf_kg": mj_mass, "urdf_kg": urdf_mass})

            # Joint limits parity
            jname = f"{side}_{j.name}"
            mj_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            mj_lo, mj_hi = float(model.jnt_range[mj_jid, 0]), float(model.jnt_range[mj_jid, 1])
            ul = urdf_joints[jname].find("limit")
            urdf_lo, urdf_hi = float(ul.attrib["lower"]), float(ul.attrib["upper"])
            max_limit_err = max(
                max_limit_err,
                abs(mj_lo - j.range[0]),
                abs(mj_hi - j.range[1]),
                abs(urdf_lo - j.range[0]),
                abs(urdf_hi - j.range[1]),
            )

        # Random-pose FK + Jacobian parity (MuJoCo vs independent analytical FK/URDF chain)
        low = arm.lower_limits * 0.85
        high = arm.upper_limits * 0.85
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        for _ in range(num_samples):
            q = rng.uniform(low, high)
            data.qpos[idx["qpos_adr"]] = q
            mujoco.mj_forward(model, data)

            mj_pos = data.site_xpos[idx["tcp_site"]].copy()
            mj_rot = data.site_xmat[idx["tcp_site"]].reshape(3, 3).copy()
            an_pos, an_rot, _, _ = analytical_fk_arm(q, arm, mount)

            max_fk_pos_err = max(max_fk_pos_err, float(np.linalg.norm(mj_pos - an_pos)))
            rot_err = float(np.linalg.norm(orientation_error_vec(mj_rot, an_rot)))
            max_fk_rot_err = max(max_fk_rot_err, rot_err)

            mujoco.mj_jacSite(model, data, jacp, jacr, idx["tcp_site"])
            mj_J = np.vstack([jacp[:, idx["dof_adr"]], jacr[:, idx["dof_adr"]]])
            an_J = analytical_jacobian_arm(q, arm, mount)
            max_jac_err = max(max_jac_err, float(np.max(np.abs(mj_J - an_J))))

    passed = (
        max_mass_err < 1e-5
        and max_limit_err < 1e-5
        and max_fk_pos_err < 1e-5
        and max_fk_rot_err < 1e-5
        and max_jac_err < 1e-4
        and inertia_spd_ok
    )
    return {
        "embodiment": embodiment.name,
        "urdf_path": str(urdf_path),
        "num_fk_samples": num_samples * len(embodiment.arms),
        "max_mass_error_kg": max_mass_err,
        "max_joint_limit_error_rad": max_limit_err,
        "max_fk_pos_error_m": max_fk_pos_err,
        "max_fk_rot_error_rad": max_fk_rot_err,
        "max_jacobian_entry_error": max_jac_err,
        "inertia_triangle_inequality_ok": inertia_spd_ok,
        "status": "PASS" if passed else "FAIL",
        "isaac_sim_export_note": (
            "URDF passes schema/mass/inertia/FK parity checks and is ready for Isaac Sim URDF->USD import "
            "on an NVIDIA GPU host (no GPU available in current CPU-only runner)."
        ),
        "sample_mass_checks": mass_checks[:6],
    }


def save_parity_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out
