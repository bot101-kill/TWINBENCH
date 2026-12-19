"""Real-hardware telemetry adapter bridging physical robot/MCU CSV logs into TwinBench SysID."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from twinbench.data.transforms import convert_angle_to_rad, convert_time_to_s, resample_array


def load_hardware_csv_log(
    csv_path: str | Path,
    dof: int = 6,
    time_col: str = "timestamp",
    time_unit: str = "s",
    angle_unit: str = "rad",
    target_rate_hz: float = 50.0,
    q_prefix: str = "q_",
    tau_prefix: str = "tau_",
    qdes_prefix: str = "q_des_",
    eef_cols: tuple[str, str, str] | None = ("eef_x", "eef_y", "eef_z"),
) -> dict[str, Any]:
    """Ingest real robot arm / MCU serial telemetry CSV into TwinBench SysID dictionary format.

    Expected columns (1-row per sample):
        timestamp, q_0..q_{dof-1}, tau_0..tau_{dof-1} (or PWM/current scaled to N*m),
        optional q_des_0..q_des_{dof-1}, optional eef_x, eef_y, eef_z (meters).

    Automatically:
    - Converts timestamps to seconds & joint angles to radians
    - Sorts & drops duplicate/non-monotonic timestamps from UART/USB packet bursts
    - Interpolates isolated dropped samples (NaN)
    - Estimates empirical sampling rate, timestamp jitter, and packet-drop rate
    - Resamples onto a uniform target_rate_hz grid and differentiates velocity via gradient
    """
    df = pd.read_csv(csv_path)
    if time_col not in df.columns:
        raise ValueError(f"Missing time column '{time_col}' in {csv_path}")

    t_raw = convert_time_to_s(df[time_col].to_numpy(dtype=np.float64), time_unit)
    order = np.argsort(t_raw, kind="mergesort")
    t_sorted = t_raw[order]
    keep = np.concatenate([[True], np.diff(t_sorted) > 1e-6])
    n_dedup = int(np.sum(~keep))
    idx = order[keep]
    t_s = t_sorted[keep] - t_sorted[keep][0]

    dts = np.diff(t_s)
    med_dt = float(np.median(dts)) if len(dts) > 0 else 1.0 / target_rate_hz
    raw_hz = 1.0 / max(med_dt, 1e-9)
    jitter_std_s = float(np.std(dts)) if len(dts) > 1 else 0.0
    gap_drops = int(np.sum(dts > 1.8 * med_dt)) if len(dts) > 0 else 0

    def _read_cols(prefix: str, unit_fn: Any = None, default_zero: bool = False) -> np.ndarray:
        cols = [f"{prefix}{j}" for j in range(dof)]
        if all(c in df.columns for c in cols):
            arr = df.iloc[idx][cols].to_numpy(dtype=np.float64)
        elif default_zero:
            arr = np.zeros((len(idx), dof), dtype=np.float64)
        else:
            missing = [c for c in cols if c not in df.columns]
            raise ValueError(f"Missing columns {missing} in {csv_path}")
        if unit_fn is not None:
            arr = unit_fn(arr)
        # Linearly fill isolated NaN packets
        for c in range(dof):
            mask = np.isfinite(arr[:, c])
            if 0 < int(np.sum(~mask)) < len(t_s) - 1:
                arr[~mask, c] = np.interp(t_s[~mask], t_s[mask], arr[mask, c])
        return arr

    q = _read_cols(q_prefix, lambda x: convert_angle_to_rad(x, angle_unit))
    tau = _read_cols(tau_prefix, default_zero=False)
    q_des = _read_cols(qdes_prefix, lambda x: convert_angle_to_rad(x, angle_unit), default_zero=True)

    n_dst = int(round(float(t_s[-1]) * target_rate_hz)) + 1
    t_dst = np.linspace(0.0, (n_dst - 1) / target_rate_hz, n_dst, dtype=np.float64)
    q_r = resample_array(t_s, q, t_dst, "linear")
    tau_r = resample_array(t_s, tau, t_dst, "linear")
    q_des_r = resample_array(t_s, q_des, t_dst, "linear")
    qd_r = np.gradient(q_r, t_dst, axis=0)
    qd_des_r = np.gradient(q_des_r, t_dst, axis=0)

    out: dict[str, Any] = {
        "t": t_dst,
        "q": q_r,
        "qd": qd_r,
        "tau": tau_r,
        "q_des": q_des_r,
        "qd_des": qd_des_r,
        "diagnostics": {
            "raw_samples": int(len(df)),
            "deduped_timestamps": n_dedup,
            "estimated_raw_rate_hz": round(raw_hz, 2),
            "target_rate_hz": target_rate_hz,
            "dt_jitter_std_s": round(jitter_std_s, 6),
            "detected_packet_gaps": gap_drops,
        },
    }
    if eef_cols is not None and all(c in df.columns for c in eef_cols):
        eef_raw = df.iloc[idx][list(eef_cols)].to_numpy(dtype=np.float64)
        out["eef_pos"] = resample_array(t_s, eef_raw, t_dst, "linear")
    return out
