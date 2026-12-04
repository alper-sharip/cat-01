# Milestones

Status key: ✅ done · 🔨 in progress · ⬜ planned. Nothing is marked done
until its exit criteria are met and checked.

| # | Milestone | Status | Runs on |
|---|---|---|---|
| 1 | Repository, documentation, dev environment | ✅ (see exit criteria) | Mac |
| 2 | Mechanical model and joint configuration (kinematics + URDF) | ✅ (see exit criteria) | Mac |
| 3 | Simulate CAT-01: **MuJoCo ✅**; Isaac Sim 🔨 (code written, not run, no GPU) | ✅ / 🔨 | Mac / GPU host |
| 4 | Validate articulation, physics, collisions (MuJoCo) | ✅ | Mac |
| 5 | Conventional (scripted) locomotion (MuJoCo) | ✅ | Mac |
| 6 | Articulated spine vs locked spine (MuJoCo) | ✅ | Mac |
| 7 | Disturbance-recovery experiments (MuJoCo, scripted) | ✅ | Mac |
| 8 | PPO training pipeline in Isaac Lab | ⬜ | GPU host |
| 9 | Adaptive spine + self-righting policies | ⬜ | GPU host |
| 10 | Evaluation, figures, write-up | ⬜ | both |
| 11 | Physical prototyping, sim-to-real | ⬜ | hardware |

## Milestone 1 — detail

**Goal:** a repository a stranger could clone, install and test in five
minutes, which encodes the design and the research plan so later milestones
build on it instead of around it.

| Deliverable | Where |
|---|---|
| Feasibility, prior work, contribution | `docs/feasibility.md` |
| Mechanical architecture + 14-DOF evaluation | `docs/mechanical_design.md` |
| Isaac compatibility + remote workflow | `docs/simulation_setup.md`, `configs/platform.yaml` |
| Repo architecture + layering rule | `docs/architecture.md` |
| Research questions, experiment protocol | `docs/research_questions.md`, `docs/experiments.md` |
| Robot spec as validated data | `configs/robot.yaml`, `src/cat01/config.py` |
| First-order mass/torque/fall-time budget | `src/cat01/description/budget.py` (`cat01-budget`) |
| Environment doctor | `src/cat01/utils/doctor.py` (`cat01-doctor`) |
| Seeding + run manifests | `src/cat01/utils/reproducibility.py` |
| Tests + CI | `tests/`, `.github/workflows/ci.yml` |

**Exit criteria**
- [x] `pip install -e ".[dev]"` works on Python 3.11 and 3.12
- [x] `pytest` passes; `isaac` tests auto-skip without Isaac
- [x] `ruff check` clean
- [x] `cat01-doctor` reports `local-dev` on a machine without a GPU
- [x] `cat01-budget` prints the 14-DOF budget from `robot.yaml`
- [x] CI green on GitHub (Ubuntu + macOS × Python 3.11/3.12)
- [ ] GPU host provisioned and `cat01-doctor` reports `gpu-host` → moved to M3

**Explicitly not in M1:** USD model, kinematics, any simulation. Stubs in
`scripts/` refuse to run rather than pretend.

## Milestone 2 — detail

**Goal:** a kinematically correct, physically plausible robot description,
generated from the spec and verified before any simulator touches it.

| Deliverable | Where |
|---|---|
| Leg FK, IK, Jacobian, τ = Jᵀ F | `src/cat01/kinematics/leg.py` |
| Spine transform, whole-body positions, clearance checks | `src/cat01/kinematics/body.py` |
| URDF generator + committed URDF | `src/cat01/description/urdf.py`, `assets/robot/cat01.urdf` |
| Conventions, decisions, findings | `docs/kinematics.md`, ADR 0004 |

**Exit criteria**
- [x] IK ∘ FK round trip exact on 200 random poses per leg (inside the IK domain)
- [x] τ = Jᵀ F matches the M1 lever-arm budget (two independent methods)
- [x] Knee direction decided and enforced by tests
- [x] Body segments don't collide anywhere in the spine range (≥ 1.5 mm)
- [x] URDF: 14 revolute joints, single tree, mass = budget, valid inertias
- [x] Third-party URDF parser agrees with our FK to < 1e-9 m
- [ ] Viewed in Isaac Sim → Milestone 3

**Design changes made in M2:** spine gap 2 → 3 cm, spine yaw ±30° → ±26°
(collision found), hip offset 2.5 cm added, spine cross-block link added.

## Milestone 3 — detail

**Goal:** CAT-01 standing in Isaac Sim, with every number traceable to
`robot.yaml` / `simulation.yaml`.

| Deliverable | Where | State |
|---|---|---|
| Joint names, default pose, actuator groups (pure Python) | `src/cat01/description/joints.py` | ✅ tested |
| Explicit-PD stability check, armature | `src/cat01/control/actuator.py` | ✅ tested |
| Isaac Lab `ArticulationCfg` (URDF spawn, DCMotor, PhysX + Newton) | `src/cat01/sim/robot_cfg.py` | written, API-checked against v3.0.0 source, **not run** |
| Stand-still launch + acceptance check | `scripts/launch_sim.py` | written, **not run** |
| `isaac` tests (both backends) | `tests/simulation/test_launch_sim.py` | written, auto-skipped without Isaac |
| GPU host install guide | `docs/gpu_host_setup.md` | written, **not tested** |
| Decision record | ADR 0005 | ✅ |

**Findings so far**
- Isaac Lab 3.0 GA runs Newton without Isaac Sim; M1 PyTorch/CUDA pins corrected.
- Explicit PD on the light leg links is unstable without armature (knee
  spectral radius 28 → 0.90 with 0.005 kg·m² armature).

**Exit criteria**
- [x] Joint names in code == URDF; default pose inside limits; every joint in exactly one actuator group
- [x] Configured gains are stable on every joint type (discrete check)
- [x] Pure packages never import Isaac (enforced by a test)
- [ ] GPU host provisioned; `cat01-doctor` → `gpu-host`
- [ ] `launch_sim.py --check` passes on PhysX
- [ ] `launch_sim.py --check` passes on Newton (or the difference is documented)
- [ ] Robot viewed over livestream; screenshot in `results/figures/`

## Milestones 3–7 on MuJoCo (no GPU available; ADR 0006)

Everything below ran on CPU and is reproducible with the scripts named. All
results are **MuJoCo, scripted control**.

### M3: Simulate CAT-01 ✅ (MuJoCo) · Isaac Lab code 🔨
- `cat01.mujoco_sim`: the model is built from the same URDF (free joint, floor,
  armature, one torque motor per joint) with the same DC-motor PD law as Isaac Lab.
- It stands at 0.116 m (expected 0.118) with < 0.5° tilt. Peak leg torque is
  0.151 N·m, vs 0.147 N·m from the M1 hand budget.
- `scripts/view_mujoco.py` gives an interactive viewer on the Mac (`mjpython`),
  and `scripts/render_video.py` renders MP4s.
- Still open: the Isaac Lab exit criteria in the M3 detail section above.

### M4: Physics validation ✅
Report: `results/reports/m4_validation.md` (`scripts/validate_physics.py`).
- Mass matches the spec to the gram. Free fall matches the integrator's discrete
  solution exactly, and the expected first-order Euler offset to 2.45 mm.
- **Finding:** the M2 segment-clearance check missed edge-to-edge overlap. With
  MuJoCo's exact distance, the segments overlapped by 3.2 mm. Limits are now yaw
  ±20° / pitch ±30°, with 2.08 mm clearance. The check is fixed and pinned to
  MuJoCo in a test.
- Results are insensitive to dt (1–4 ms). The robot can't stand without
  armature, and trotting depends noticeably on the armature estimate, so it needs
  system identification (M11).

### M5: Scripted locomotion ✅
Report: `results/reports/m5_m6_locomotion.md`; design: `docs/locomotion.md`.
- Stand, walk, trot, turn, reverse, crouch and stand-up from a collapse: 0 falls
  in 135 runs, and 15/15 stand-ups. Speed tracking is within ~3 % (straight) and
  ~7 % (turning).
- Raibert foot-placement feedback was tuned on separate seeds.

### M6: Rigid vs locked vs active spine ✅
- Straight trotting: the active spine gives slightly less body tilt (e.g. 3.55°
  → 3.24° RMS at 0.25 m/s).
- **Turning: the naive turn-assist hurts.** Turning in place under-turns by 13 %,
  wobbles 4× more and crab-walks at 7 cm/s. Trot + turn costs 19 % more energy.
  Spine and gait need coordinating, which is a target for M9.

### M7: Push recovery (Experiments 1–2) ✅
Report: `results/reports/m7_push_recovery.md`. 6,480 trials, paired design,
gains tuned beforehand on separate seeds.
- **H2 disconfirmed:** the locked spine falls 3.1 pp more often than the rigid
  body (95 % CI −3.8 to −2.3).
- **H1 not supported as pre-registered:** the active spine falls 1.0 pp less
  than locked (CI +0.5 to +1.6), but the critical-impulse CIs overlap. Active is
  still 2.0 pp worse than rigid.
- Exploratory (not pre-registered): a 5× stiffer locked spine closes about half
  the gap to rigid (`results/reports/m7_explore_spine_stiffness.md`).
- **Analysis correction, disclosed:** the first analysis used a "recovered"
  outcome that undisturbed trotting robots fail 30/30. The report now uses the
  pre-registered fall-based outcome, with a built-in calibration step.

### Before M8: what the scripted results say to do next
1. Treat spine **stiffness** as a design variable, not just "locked vs active".
2. Make the gait generator spine-aware (plan front feet in the rear frame), or
   let the learned policy own both.
3. Re-run M7 in Isaac Lab once training starts, as a cross-simulator check.
