"""Bimanual mounting geometry & workspace manipulability study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from twinbench.sim.embodiment import ArmModelSpec, ArmMountSpec
from twinbench.sim.urdf_parity import analytical_fk_arm, analytical_jacobian_arm


def run_workspace_study(
    arm: ArmModelSpec,
    spacings_m: list[float] | None = None,
    tilts_deg: list[float] | None = None,
    samples_per_arm: int = 3500,
    seed: int = 42,
    voxel_size_m: float = 0.05,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Sweep bimanual shoulder spacing and mount forward-tilt to quantify workspace tradeoffs.

    Metrics per configuration:
    - shared_volume_l: overlapping reachable tabletop volume (liters) in x in [-0.15, 0.40], z in [0.02, 0.45]
    - mean_manipulability: Yoshikawa w = sqrt(det(J_v J_v^T)) inside the shared tabletop zone
    - isotropy_index: sigma_min / sigma_max of translational Jacobian (closer to 1 = better conditioned)
    - link_collision_rate: fraction of sampled poses whose TCPs or wrists come within 0.08 m (collision risk proxy)
    """
    spacings = spacings_m or [0.34, 0.44, 0.54, 0.64]
    tilts = tilts_deg or [0.0, 15.0, 30.0]
    rng = np.random.default_rng(seed)

    # Sample joint configs once in shared normalized space for variance reduction (paired Monte Carlo)
    low = arm.lower_limits * 0.85
    high = arm.upper_limits * 0.85
    qs_left = rng.uniform(low, high, size=(samples_per_arm, arm.dof))
    qs_right = rng.uniform(low, high, size=(samples_per_arm, arm.dof))

    # Constrain shoulder_yaw mostly forward so sampling concentrates on manipulation volume
    qs_left[:, 0] = rng.uniform(-1.35, 0.65, size=samples_per_arm)
    qs_right[:, 0] = rng.uniform(-0.65, 1.35, size=samples_per_arm)
    qs_left[:, 1] = rng.uniform(0.05, 1.55, size=samples_per_arm)
    qs_right[:, 1] = rng.uniform(0.05, 1.55, size=samples_per_arm)
    qs_left[:, 2] = rng.uniform(-0.4, 2.0, size=samples_per_arm)
    qs_right[:, 2] = rng.uniform(-0.4, 2.0, size=samples_per_arm)

    voxel_vol_l = (voxel_size_m**3) * 1000.0
    results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] | None = None
    best_score = -1e9
    best_pts_l: np.ndarray | None = None
    best_pts_r: np.ndarray | None = None
    best_manip_l: np.ndarray | None = None

    x_base = -0.34
    for sp in spacings:
        for tilt in tilts:
            tilt_rad = np.deg2rad(tilt)
            mount_l = ArmMountSpec("left", (x_base, sp * 0.5, 0.0), (0.0, tilt_rad, 0.0))
            mount_r = ArmMountSpec("right", (x_base, -sp * 0.5, 0.0), (0.0, tilt_rad, 0.0))

            pts_l = np.zeros((samples_per_arm, 3), dtype=np.float64)
            pts_r = np.zeros((samples_per_arm, 3), dtype=np.float64)
            manip_l = np.zeros(samples_per_arm, dtype=np.float64)
            iso_l = np.zeros(samples_per_arm, dtype=np.float64)
            valid_l = np.zeros(samples_per_arm, dtype=bool)
            valid_r = np.zeros(samples_per_arm, dtype=bool)
            col_count = 0

            for k in range(samples_per_arm):
                pl, _, _, jps_l = analytical_fk_arm(qs_left[k], arm, mount_l)
                pr, _, _, jps_r = analytical_fk_arm(qs_right[k], arm, mount_r)
                pts_l[k] = pl
                pts_r[k] = pr

                in_ws_l = (-0.15 <= pl[0] <= 0.42) and (-0.38 <= pl[1] <= 0.38) and (0.02 <= pl[2] <= 0.46)
                in_ws_r = (-0.15 <= pr[0] <= 0.42) and (-0.38 <= pr[1] <= 0.38) and (0.02 <= pr[2] <= 0.46)
                valid_l[k] = in_ws_l
                valid_r[k] = in_ws_r

                if in_ws_l:
                    Jv = analytical_jacobian_arm(qs_left[k], arm, mount_l)[:3, :]
                    sv = np.linalg.svd(Jv, compute_uv=False)
                    manip_l[k] = float(np.sqrt(max(np.prod(sv**2), 0.0)))
                    iso_l[k] = float(sv[-1] / max(sv[0], 1e-8))

                # Proxy inter-arm collision check using elbow/wrist/TCP distances
                min_d = np.linalg.norm(pl - pr)
                if min_d < 0.09 or np.linalg.norm(jps_l[2] - jps_r[2]) < 0.12 or np.linalg.norm(jps_l[4] - jps_r[4]) < 0.10:
                    col_count += 1

            vox_l = set(map(tuple, np.floor(pts_l[valid_l] / voxel_size_m).astype(int)))
            vox_r = set(map(tuple, np.floor(pts_r[valid_r] / voxel_size_m).astype(int)))
            shared_vox = vox_l & vox_r
            union_vox = vox_l | vox_r

            shared_vol_l = len(shared_vox) * voxel_vol_l
            jaccard = len(shared_vox) / max(len(union_vox), 1)

            # Evaluate manipulability specifically in shared workspace voxels
            if shared_vox and np.any(valid_l):
                vox_keys_l = np.floor(pts_l / voxel_size_m).astype(int)
                in_shared = np.array([bool(valid_l[i] and tuple(vox_keys_l[i]) in shared_vox) for i in range(samples_per_arm)])
                mean_w = float(np.mean(manip_l[in_shared])) if np.any(in_shared) else 0.0
                mean_iso = float(np.mean(iso_l[in_shared])) if np.any(in_shared) else 0.0
            else:
                mean_w = 0.0
                mean_iso = 0.0

            col_rate = col_count / samples_per_arm
            # Balanced design objective: reward shared volume & manipulability, penalize collision risk
            score = shared_vol_l * (0.5 + 12.0 * mean_w) * (1.0 - 1.5 * col_rate)
            entry = {
                "shoulder_spacing_m": sp,
                "mount_tilt_deg": tilt,
                "shared_volume_l": round(shared_vol_l, 3),
                "workspace_iou": round(jaccard, 4),
                "mean_manipulability": round(mean_w, 5),
                "mean_isotropy": round(mean_iso, 4),
                "collision_rate": round(col_rate, 4),
                "design_score": round(score, 4),
            }
            results.append(entry)
            if score > best_score:
                best_score = score
                best_cfg = entry
                best_pts_l = pts_l[valid_l]
                best_pts_r = pts_r[valid_r]
                best_manip_l = manip_l[valid_l]

    report = {
        "samples_per_arm": samples_per_arm,
        "voxel_size_m": voxel_size_m,
        "spacings_m": spacings,
        "tilts_deg": tilts,
        "optimal_config": best_cfg,
        "grid_results": results,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "workspace_study.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if best_pts_l is not None and best_pts_r is not None and best_manip_l is not None:
            np.savez_compressed(
                out / "workspace_best_cloud.npz",
                pts_l=best_pts_l,
                pts_r=best_pts_r,
                manip_l=best_manip_l,
            )
    return report
