"""Canonical embodiment registry loader and kinematic specs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from twinbench.data.transforms import se3_from_pos_rpy


@dataclass(frozen=True)
class JointSpec:
    name: str
    axis: tuple[float, float, float]
    offset: tuple[float, float, float]
    link_length: float
    link_mass: float
    link_radius: float
    range: tuple[float, float]
    vel_limit: float
    acc_limit: float
    torque_limit: float
    damping: float
    armature: float
    frictionloss: float
    kp: float
    kd: float


@dataclass(frozen=True)
class GripperSpec:
    palm_offset: tuple[float, float, float]
    tcp_offset: tuple[float, float, float]
    jaw_max_open: float
    jaw_mass: float
    kp: float
    kd: float
    max_force: float
    friction: tuple[float, float, float]


@dataclass(frozen=True)
class ArmModelSpec:
    name: str
    description: str
    base_pedestal_height: float
    joints: tuple[JointSpec, ...]
    gripper: GripperSpec

    @property
    def dof(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def lower_limits(self) -> np.ndarray:
        return np.array([j.range[0] for j in self.joints], dtype=np.float64)

    @property
    def upper_limits(self) -> np.ndarray:
        return np.array([j.range[1] for j in self.joints], dtype=np.float64)

    @property
    def vel_limits(self) -> np.ndarray:
        return np.array([j.vel_limit for j in self.joints], dtype=np.float64)

    @property
    def acc_limits(self) -> np.ndarray:
        return np.array([j.acc_limit for j in self.joints], dtype=np.float64)

    @property
    def torque_limits(self) -> np.ndarray:
        return np.array([j.torque_limit for j in self.joints], dtype=np.float64)


@dataclass(frozen=True)
class ArmMountSpec:
    side: str
    base_pos: tuple[float, float, float]
    base_rpy: tuple[float, float, float]

    @property
    def T_world_base(self) -> np.ndarray:
        return se3_from_pos_rpy(self.base_pos, self.base_rpy)


@dataclass(frozen=True)
class EmbodimentSpec:
    name: str
    description: str
    arms: dict[str, ArmMountSpec]
    source_format: str
    sample_rate_hz: float
    units: dict[str, str]
    quaternion_order: str
    frame_to_world_rpy: tuple[float, float, float]
    frame_to_world_pos: tuple[float, float, float]
    joint_map: tuple[str, ...] | None

    @property
    def T_world_source(self) -> np.ndarray:
        return se3_from_pos_rpy(self.frame_to_world_pos, self.frame_to_world_rpy)


@dataclass(frozen=True)
class EmbodimentRegistry:
    registry_version: str
    canonical_sample_rate_hz: float
    canonical_quaternion_order: str
    arm_model: ArmModelSpec
    embodiments: dict[str, EmbodimentSpec]

    def get(self, name: str) -> EmbodimentSpec:
        if name not in self.embodiments:
            raise KeyError(f"Unknown embodiment '{name}'. Available: {list(self.embodiments)}")
        return self.embodiments[name]


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_registry(path: str | Path | None = None) -> EmbodimentRegistry:
    cfg_path = Path(path) if path is not None else default_repo_root() / "configs" / "embodiment_registry.yaml"
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    am = raw["arm_model"]
    joints = tuple(
        JointSpec(
            name=j["name"],
            axis=tuple(float(v) for v in j["axis"]),
            offset=tuple(float(v) for v in j["offset"]),
            link_length=float(j["link_length"]),
            link_mass=float(j["link_mass"]),
            link_radius=float(j["link_radius"]),
            range=(float(j["range"][0]), float(j["range"][1])),
            vel_limit=float(j["vel_limit"]),
            acc_limit=float(j["acc_limit"]),
            torque_limit=float(j["torque_limit"]),
            damping=float(j["damping"]),
            armature=float(j["armature"]),
            frictionloss=float(j["frictionloss"]),
            kp=float(j["kp"]),
            kd=float(j["kd"]),
        )
        for j in am["joints"]
    )
    g = am["gripper"]
    gripper = GripperSpec(
        palm_offset=tuple(float(v) for v in g["palm_offset"]),
        tcp_offset=tuple(float(v) for v in g["tcp_offset"]),
        jaw_max_open=float(g["jaw_max_open"]),
        jaw_mass=float(g["jaw_mass"]),
        kp=float(g["kp"]),
        kd=float(g["kd"]),
        max_force=float(g["max_force"]),
        friction=tuple(float(v) for v in g["friction"]),
    )
    arm_model = ArmModelSpec(
        name=am["name"],
        description=am["description"],
        base_pedestal_height=float(am["base_pedestal_height"]),
        joints=joints,
        gripper=gripper,
    )
    embodiments: dict[str, EmbodimentSpec] = {}
    for ename, eraw in raw["embodiments"].items():
        arms = {
            side: ArmMountSpec(
                side=side,
                base_pos=tuple(float(v) for v in adata["base_pos"]),
                base_rpy=tuple(float(v) for v in adata["base_rpy"]),
            )
            for side, adata in eraw["arms"].items()
        }
        jmap = tuple(eraw["joint_map"]) if eraw.get("joint_map") is not None else None
        embodiments[ename] = EmbodimentSpec(
            name=ename,
            description=eraw["description"],
            arms=arms,
            source_format=eraw["source_format"],
            sample_rate_hz=float(eraw["sample_rate_hz"]),
            units=dict(eraw["units"]),
            quaternion_order=eraw["quaternion_order"],
            frame_to_world_rpy=tuple(float(v) for v in eraw["frame_to_world_rpy"]),
            frame_to_world_pos=tuple(float(v) for v in eraw["frame_to_world_pos"]),
            joint_map=jmap,
        )
    return EmbodimentRegistry(
        registry_version=str(raw["registry_version"]),
        canonical_sample_rate_hz=float(raw["canonical_sample_rate_hz"]),
        canonical_quaternion_order=str(raw["canonical_frame"]["quaternion_order"]),
        arm_model=arm_model,
        embodiments=embodiments,
    )
