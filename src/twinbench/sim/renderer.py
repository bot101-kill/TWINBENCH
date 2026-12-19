"""Headless MuJoCo EGL snapshot renderer for bimanual manipulation scenes."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib.image as mpimg
import mujoco
import numpy as np

from twinbench.sim.embodiment import ArmModelSpec, EmbodimentSpec
from twinbench.sim.mjcf_builder import compile_scene, get_arm_indices


def render_scene_snapshot(
    embodiment: EmbodimentSpec,
    arm: ArmModelSpec,
    task: str,
    out_path: str | Path,
    q_left: np.ndarray | None = None,
    q_right: np.ndarray | None = None,
    jaw_left: float = 0.032,
    jaw_right: float = 0.032,
    width: int = 840,
    height: int = 540,
    azimuth: float = 138.0,
    elevation: float = -24.0,
    distance: float = 1.48,
    lookat: tuple[float, float, float] = (-0.06, 0.0, 0.16),
) -> Path:
    """Render a high-resolution PNG of a MuJoCo scene via EGL."""
    model, data, _ = compile_scene(embodiment, arm, task=task)  # type: ignore[arg-type]
    idx_l = get_arm_indices(model, arm, "left")
    idx_r = get_arm_indices(model, arm, "right")
    if q_left is None:
        q_left = np.array([-0.35, 0.62, 0.85, 0.0, 1.45, 0.0], dtype=np.float64)
    if q_right is None:
        q_right = np.array([0.35, 0.62, 0.85, 0.0, 1.45, 0.0], dtype=np.float64)

    data.qpos[idx_l["qpos_adr"]] = q_left
    data.qpos[idx_r["qpos_adr"]] = q_right
    for side, jval in (("left", jaw_left), ("right", jaw_right)):
        for jside in ("l", "r"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_jaw_{jside}")
            data.qpos[model.jnt_qposadr[jid]] = jval
    mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    cam.lookat[:] = lookat

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
    finally:
        renderer.close()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mpimg.imsave(str(out), rgb)
    return out
