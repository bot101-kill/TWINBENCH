# TwinBench

**Closed-Loop Data Harmonization, System Identification, Cross-Platform Asset Parity & Sim-to-Real Evaluation Framework for Bimanual Manipulation**

TwinBench is a lightweight, CPU-only MuJoCo portfolio project engineered specifically for **Data, Simulation & Evaluation** workflows in robotics research (targeting **Robotics System Research Scientist** / **Robotics Systems Engineer** roles).

```text
                     configs/embodiment_registry.yaml
                        (Canonical Single Source)
                                    │
          ┌─────────────────────────┼──────────────────────────┐
          ▼                         ▼                          ▼
   Parametric MJCF          Isaac/ROS URDF Export      Heterogeneous Raw Data
  (MuJoCo 6-DOF x2)       + Independent NumPy FK      (HDF5 deg/mm/ms 100 Hz,
          │                 (Parity: 4.5e-13 mm)       Parquet 30 Hz & 50 Hz)
          ▼                         │                          │
  Bimanual Workspace        Asset Parity Gate                  ▼
  & Mounting Sweep          (PASS / FAIL + SPD)        Harmonization Pipeline
  (Volume / w / Risk)                                  (SE(3), SLERP, 50 Hz)
          │                                                    │
          ▼                                                    ▼
  Sim-as-Real Plant         Two-Stage SysID            Independent Snapshot Gate
  (Hidden Friction,         (OLS Regressor k=3.9       (SHA-256, FK Round-Trip,
   Damping, Latency,         + Closed-Loop TRF NLS)     Leakage=0, DQS=100/100)
   Zero-Offset, Noise)      Val RMSE: -93.6%                   │
          │                 Latency: 2/2 exact                 ▼
          └─────────────────────────┬──────────────────  releases/v1.0.0/
                                    ▼
                     Standardised Policy Benchmark
                 (3 Tasks x 3 Regimes x 4 Policies, N=432)
                 Wilson 95% CI | Paired Bootstrap | McNemar
                 Spearman rho | Failure Taxonomy | Regression Gate
                                    │
                                    ▼
                        artifacts/report.html
               (Standalone Self-Contained HTML Dashboard)
```

> **Methodology Transparency:** Because physical robotic hardware is not attached in this CPU-only environment, the "physical twin" is a perturbed MuJoCo plant with hidden friction, viscous damping, armature, motor-gain, payload-mass, encoder zero-offset bias, sensor noise, and 2-step control latency. All metrics below come from live headless MuJoCo executions — no mocked result tables.

---

## Verified Benchmark Results (Latest Run)

| Module | Key Verified Metric | Result |
| --- | --- | --- |
| **Asset Parity (MJCF ↔ URDF)** | Max TCP FK pos / Jacobian error (256 poses) | `4.48e-13 mm` / `1.11e-15` (**PASS**) |
| **Bimanual Mounting Study** | Best score config / Low-collision tradeoff | `0.34 m, 0°` (`40.0 L`, `7.1%` risk) vs `0.54 m, 0°` (`33.6 L`, `1.8%` risk) |
| **Data Pipeline & Release Gate** | Harmonized canonical Parquet (`v1.0.0`) | `12 eps` / `1,452 frames`, **DQS `100.0/100`**, `0` leakage, `0.004 mm` FK round-trip, **5/5** corruptions rejected |
| **System Identification** | Held-out val RMSE / R² / Lag-1 autocorr / Latency | `0.0470 → 0.0030 rad` (**`-93.6%`**), R² `0.9686 → 0.99987`, autocorr `0.981 → 0.519`, latency **`2/2` exact** |
| **Closed-Loop Eval (Physical Twin)** | `pi_v0` → `pi_v1` → **`pi_v2` (SysID)** vs `pi_v3` | `33.3%` → `77.8%` → **`100.0%`** (+22.2 pp vs `v1`, McNemar `p = 0.00781`) vs `2.8%` (**REGRESSION_FLAGGED**) |
| **Test Suite** | `pytest` unit + integration checks | **`9 / 9 passed`** (`3.08 s`) |

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run unit + parity + corruption-gate tests
pytest

# Execute full end-to-end pipeline (~2 minutes on CPU)
MUJOCO_GL=egl MPLBACKEND=Agg python -m twinbench run-all --samples 3000 --episodes-per-cell 12

# Open artifacts/report.html in your browser
```

Individual subcommands:
- `python -m twinbench check-parity`
- `python -m twinbench render`
- `python -m twinbench workspace-study --samples 3000`
- `python -m twinbench data-pipeline --episodes-per-source 4`
- `python -m twinbench sysid`
- `python -m twinbench benchmark --episodes-per-cell 12`
- `python -m twinbench report`

---

## Companion Docs

- **`BLUEPRINT.md`** — 2-week execution roadmap, mathematical derivations, scale-coupling identifiability analysis, real-hardware / Isaac Sim upgrade path, and 8 Research Scientist interview Q&As.
- **`RESUME_ENTRY.md`** — Tailored, ATS-ready, strictly honest resume bullets for **Robotics System Research Scientist (Miko — Data, Simulation & Evaluation)**.
- **`artifacts/report.html`** — Standalone interactive HTML dashboard with base64-embedded MuJoCo EGL renders and plots (zero external CDN dependencies).
