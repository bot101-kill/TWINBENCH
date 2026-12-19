# TwinBench — Technical Blueprint, 2-Week Sprint & Interview Guide

Target Role: **Robotics System Research Scientist** (Miko — Data, Simulation & Evaluation Team)  
Constraints: **CPU-only laptop**, **1–2 week sprint**, **zero fake hardware claims**.

---

## 1. Why This Single Project Covers the Entire Miko JD

| Miko JD Responsibility | TwinBench Implementation |
| --- | --- |
| Benchmarking frameworks across sim & hardware | `eval/benchmark.py` runs deterministic paired-seed matrix (`3 tasks × 3 regimes × 4 checkpoints = 432 episodes`) |
| Standardised protocols & checkpoint tracking | `configs/eval_protocol.yaml`, `eval/stats.py` (Wilson 95% CIs, paired bootstrap, exact McNemar test, Spearman ρ) |
| Diagnostics & sim-to-real gap quantification | Failure mode taxonomy (`grasp_missed`, `bar_drop`, `bimanual_tilt_desync`, `tracking_error`, `joint_saturation`), automated regression gate (`REGRESSION_FLAGGED`), nominal vs DR predictivity bias/Brier |
| Multi-source data ingestion & harmonization | `data/ingest.py` harmonizes Parquet 50 Hz, HDF5 100 Hz (`deg`/`mm`/`ms`, +90° rotated frame, `xyzw`, NaNs), and LeRobot-style Parquet 30 Hz (swapped wrist joints, `xyzw`) into canonical 50 Hz Parquet |
| Embodiment registry & unit/frame/rate reconciliation | `configs/embodiment_registry.yaml` + `data/transforms.py` (SE(3), quaternion `xyzw↔wxyz`, antipodal sign continuity, SLERP) |
| Dataset quality metrics & independent snapshot release gate | `data/validate.py` (JSON-Schema, kinematics/FK round-trip, DQS 0–100) + `data/snapshot.py` (SHA-256 immutable manifest, zero train/val leakage, 5/5 corruption audit) |
| Simulation environments (MuJoCo + cross-platform parity) | `sim/mjcf_builder.py` (parametric bimanual 6-DOF + gripper) + `sim/urdf_parity.py` (URDF export ready for Isaac Sim USD import, `4.48e-13 mm` FK parity) |
| System identification vs physical hardware | `sysid/plant.py` + `sysid/identify.py` (Sim-as-Real hidden-physics twin, Schroeder multisine excitation, Stage 1 OLS regressor κ=3.86, Stage 2 closed-loop TRF NLS, −93.6% val RMSE, exact latency `2/2`) |
| Bimanual workspace & mounting geometry study | `sim/workspace_study.py` (12-config spacing × tilt sweep measuring shared volume in L, Yoshikawa manipulability, isotropy, collision risk) |

---

## 2. Core Mathematical Formulations (Know These Cold for Interviews)

1. **Damped Least-Squares (Levenberg-Marquardt) IK with Nullspace Posture:**
   $$\Delta q = J^T (J J^T + \lambda^2 I)^{-1} e + \alpha (I - J^\dagger J)(q_{\text{rest}} - q)$$
   Why damping $\lambda = 0.06$? Prevents joint-velocity blow-up near wrist/elbow singularities while keeping sub-millimeter steady-state accuracy (`pos_tol = 1–2 mm`).

2. **Bimanual Workspace Manipulability & Isotropy:**
   $$w(q) = \sqrt{\det(J_v(q) J_v(q)^T)} = \prod_i \sigma_i, \qquad \iota(q) = \frac{\sigma_{\min}(J_v)}{\sigma_{\max}(J_v)}$$
   Paired Monte Carlo sampling across the exact same normalized joint samples reduces variance across mounting configurations.

3. **Two-Stage System Identification:**
   - **Stage 1 (Linear-in-Parameters Rigid-Body Regressor):**
     $$\tau_{\text{cmd}, i} = \frac{1}{g_i}\tau_{\text{rb}, i}(q,\dot q,\ddot q) + \frac{\Delta I_i}{g_i}\ddot q_i + \frac{b_i}{g_i}\dot q_i + \frac{f_{c,i}}{g_i}\tanh\!\left(\frac{\dot q_i}{0.04}\right) + c_i$$
     Solved via column-normalized Ridge OLS (mean condition number $\kappa = 3.86$).
   - **Stage 2 (Closed-Loop Nonlinear Least Squares + TCP Calibration):**
     $$\hat\theta = \arg\min_\theta \sum_k \|q_{\text{sim},k}(\theta) + \Delta q_0 - q_{\text{meas},k}\|_2^2 + \|w_p (p_{\text{eef},k}(\theta) - p_{\text{cam},k})\|_2^2$$
     Adding external TCP position residuals breaks **closed-loop feedback masking** (under pure joint PD control, a constant encoder zero-offset $\Delta q_0$ cancels in $q_{\text{meas}} \approx q_{\text{des}}$, becoming observable only in Cartesian/gravity space). Parameter 95% CIs come from $\mathrm{Cov}(\hat\theta) = s^2 (J^T J + \lambda I)^{-1}$.
   - **Identifiability Finding (Huge Research-Scientist Signal!):** Holding reflected rotor inertia (`armature`) fixed at `1.0` during Stage 2 causes exact proportional **scale coupling** between `motor_gain_scale` (`0.73–0.79` vs true `0.86–0.92`), `damping_scale` (`1.12–1.37` vs true `1.30–1.55`), and `payload_mass_delta` (`−0.004` vs `+0.28 kg`). Trajectory prediction still improves **93.6%** (`R² = 0.99987`), *yet* blindly dividing closed-loop feedback $K_p, K_d$ by the biased gain inverse destabilized contact (`97.7%` saturation, bar drop). Fixing this via **passivity-safe feedforward-only gain scaling** eliminated saturation (`0.000`) and lifted bimanual lift success from `0% → 100%`.

4. **Discrete-Time Delay Stability Check:**
   With `dt = 0.004 s` and 2-step latency (`8 ms`), explicit derivative gain stability requires $K_d (dt + \tau_d) / I_{\text{eff}} \ll 1$. Initial wrist gains (`kd = 5.0`, `I_eff = 0.015`) gave ratio `4.0` (bang-bang oscillation ±18 Nm). Retuning wrist damping from discrete-delay physics (`kd = 0.85`) dropped saturation from `97% → 0%`.

5. **Evaluation Statistics (No Unqualified Percentages):**
   - **Wilson 95% CI** (better coverage than Wald interval at $N = 12$–$36$ and at $p = 0\%$ or $100\%$).
   - **Paired Bootstrap CI** + **Exact McNemar Test** across matched episode seeds.
   - **Sim-to-Real Predictivity**: Mean bias ($S_{\text{sim}} - S_{\text{real}}$), Brier score, and **Spearman rank correlation $\rho$**.

---

## 3. Two-Week Execution & Ownership Plan

| Days | Focus | Deliverable / Check |
| --- | --- | --- |
| **Day 1–2** | Clone/run repo, read `embodiment_registry.yaml`, `transforms.py`, `mjcf_builder.py`, `urdf_parity.py`. Re-run `pytest` & `check-parity`. | Draw the 6-DOF frame tree on paper (`Z-Y-Y-Z-Y-Z`) and derive $J_v, J_\omega$. |
| **Day 3–4** | Study `workspace_study.py`. Extend sweep with a 4th variable: base `x_base` offset or roll inward angle (`±15°`). | Push your own Pareto table + plot commit. |
| **Day 5–7** | Deep-dive `data/ingest.py`, `validate.py`, `snapshot.py`. **Optional high-ROI upgrade:** ingest 10 real episodes from a public LeRobot/Hugging Face dataset (e.g. `lerobot/aloha_sim_transfer_cube_human` or `pusht`) via a 4th adapter! | Verify SHA-256 tamper rejection and add 1 custom corruption test (e.g., duplicate frame burst). |
| **Day 8–10** | Master `sysid/plant.py` & `identify.py`. **Research experiment:** unfreeze `armature_scale` and add an open-loop torque-replay Stage 2 pass — check whether `payload_mass_delta` and `motor_gain_scale` decouple! | Document before/after parameter error table in `README.md`. |
| **Day 11–12** | Extend `eval/tasks.py` or `policies.py` with a 5th policy (e.g., learned small MLP behavior-cloning policy trained on the harmonized `train.parquet` dataset!). | Report held-out policy evaluation + Wilson CI + Spearman $\rho$. |
| **Day 13–14** | Clean Git history, add screenshots to GitHub README, rehearse 8 interview Q&As below out loud without notes. | Live GitHub repo ready before applying to Miko. |

---

## 4. Upgrading to Real Hardware & NVIDIA Isaac Sim Later

- **Physical Arm Plug-In (SO-101 / WidowX / Franka / xArm):** Implement a single logger outputting joint positions, velocities, commanded torques, timestamps, and ArUco/AprilTag TCP poses in the exact dictionary format returned by `simulate_excitation_episode()`. Zero changes needed to `identify.py` or `validate.py`!
- **NVIDIA Isaac Sim Parity:** On any NVIDIA GPU host, import `artifacts/urdf/twin_arm_v1.urdf` via `omni.importer.urdf` into USD, record TCP poses at the same 256 seeded joint configs saved in `parity_report.json`, and compare Isaac PhysX vs MuJoCo contact dynamics (step impulse & friction cone parity).

---

## 5. Eight Tough Miko Interview Questions (& Winning Answers)

1. **"You didn't use a real robot arm. How do you know your SysID works on real hardware?"**
   > "I explicitly framed it as Sim-as-Real digital-twin validation with hidden unmodeled dynamics—Coulomb friction, damping drift, rotor armature, motor-gain error, payload delta, zero-offset bias, 2-step control latency, encoder/torque noise, and timestamp jitter. That caught real identifiability bugs before touching hardware: closed-loop zero-offset masking, phantom base-link contact, and armature/gain scale coupling. On real hardware, the exact same interface ingests motor-current torque estimates and AprilTag/motion-capture poses."
2. **"Why did your SysID reduce validation RMSE by 93.6%, yet underestimate `motor_gain_scale` and `payload_mass_delta`?"**
   > "Because I held armature fixed at 1.0 in Stage 2, the trajectory residual depends strongly on ratios like $b/g$ and $I/g$. That proportional coupling let `gain_scale` absorb unmodeled armature and payload. Crucially, naively dividing feedback gains $K_p, K_d$ by the biased gain inverse caused 97% actuator saturation and dropped the bar in bimanual lift—whereas switching to passivity-safe feedforward-only scaling dropped saturation to 0% and hit 100% task success. Next experiment is decoupling with open-loop static gravity holds plus joint excitation of `armature`."
3. **"Why Wilson score intervals and McNemar's test instead of normal approximation / t-tests?"**
   > "Task success is binary and paired across matched environment seeds. At $N=12$–$36$ or extreme rates like `100%` or `0%`, Wald intervals collapse to `[100%, 100%]` (false certainty), whereas Wilson stays asymmetric and valid. Exact McNemar exploits seed pairing—only discordant pairs `(win, loss)` vs `(loss, win)` matter—giving much higher statistical power than an unpaired two-proportion z-test."
4. **"In dataset harmonization, why can't you linearly interpolate quaternions?"**
   > "Linear interpolation leaves the unit hypersphere $S^3$ (norm shrinks below 1) and ignores antipodal double-cover ($q$ and $-q$ represent the same rotation—lerping across a flip rotates the long way around by ~360°). I normalize, enforce sign continuity ($\langle q_{t-1}, q_t \rangle \ge 0$), and use SLERP."
5. **"Why make the snapshot validator *independent* of the ingestion pipeline?"**
   > "If the validator trusts metadata emitted by ingestion, a silent unit bug (`deg` stored in a `rad` column) or flipped quaternion passes quietly. My snapshot gate recomputes SHA-256 checksums, re-checks train/val episode disjointness, re-runs JSON-Schema validation, and runs an *independent pure-NumPy analytical FK* round-trip check against stored EEF poses—catching all 5 injected corruptions."
6. **"Why measure Spearman ρ in simulation benchmarking?"**
   > "Absolute success gap matters for calibration, but for model selection, *ranking fidelity* ($\rho$) tells you whether improving a policy in sim actually improves it on the robot. If Nominal Sim says A > B but real says B > A, researchers optimize the wrong objective."
7. **"What actually broke your bimanual controller during development?"**
   > "Two real physics bugs: (1) a phantom internal contact between `link_1`'s capsule hemisphere and `pedestal` polluted finite-difference Jacobians during SysID; (2) wrist gains violated the discrete-time explicit-delay damping stability bound $K_d(dt + \tau_d)/I_{\text{eff}} < 1$ under 8 ms delay, creating ±18 Nm limit cycles. Inspecting contact pairs and torque-saturation ratios caught both directly."
8. **"How would you scale this to 10,000+ demonstrations and real policy checkpoints at Miko?"**
   > "Partition canonical Parquet shards by `(embodiment, task, release_version)` on object storage (S3/GCS) with DuckDB/Polars lazy queries and DVC/LakeFS snapshots; run GPU-batched MuJoCo MJX / Isaac Lab evaluation workers across fixed versioned seed banks; store checkpoint metrics in MLflow/W&B; and wire the independent snapshot gate and McNemar regression gate directly into GitHub Actions / CI."
9. **"How does your physical hardware / PID bring-up experience inform your simulation & SysID design?"**
   > "Working directly with physical actuators, sensors, firmware, and PID loops taught me why ideal rigid-body sim fails on hardware: UART/USB logging introduces duplicate or dropped timestamps and jitter (`hardware_adapter.py` handles all three), finite encoder resolution/noise amplifies derivative gain `K_d`, and unmodeled backlash/Coulomb stiction plus communication delay cause high-gain limit cycles—exactly what triggered TwinBench's ±18 Nm wrist oscillation until we retuned damping for the 8 ms delay stability margin."
