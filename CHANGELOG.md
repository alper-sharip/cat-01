# Changelog

## Unreleased — spine fixes (2026-12-17)

### Added
- `TrialSpec.mass_normalised` (push scaled by robot mass ÷ unmodified mass) and
  `TrialSpec.push_at_trunk` (diagnostic for the rigid push bug below).
- `ReflexServo` (soft spine that stiffens for a hold time on a thresholded body signal);
  the env supplies idealised signals to spine actuators that sense them.
- `experiments/spine_fixes/config.yaml` (pre-registered), `scripts/run_spine_fixes.py`,
  `scripts/calibrate_reflex.py`; report `results/reports/spine_fixes.md`.

### Changed
- `scripts/run_actuator_sweep.py`: analysis split into helpers reused by the new script. The
  actuator sweep report, summary and figure regenerate byte for byte.

### Known issue (found, measured, not yet fixed by default)
- In the rigid model the push split indexes the last body, so 1.8 % of every push lands on the
  rear-right shank instead of the trunk. Worth +1.7 pp [1.2, 2.3] of survival to the rigid
  baseline in M7 and the actuator sweep. `push_at_trunk=True` applies the push correctly; the
  default is unchanged so earlier results still reproduce.

## 0.4.0 — Milestones 3–7 in MuJoCo (2026-12-03)

### Added
- MuJoCo backend (`cat01.mujoco_sim`): model from the URDF, env, push trials;
  `RobotState` as the simulator-neutral interface; DC-motor PD law shared with Isaac Lab.
- Scripted locomotion: gait generator (trot, walk, turn, reverse, crouch), Raibert
  foot placement, stand-up behaviour; spine controllers for rigid/locked/active.
- Scripts: `validate_physics.py` (M4), `evaluate_locomotion.py` (M5–M6),
  `tune_controllers.py`, `run_push_experiment.py` (M7), `explore_spine_stiffness.py`,
  `view_mujoco.py`, `render_video.py`. Reports in `results/reports/`, figures in
  `results/figures/`.
- Statistics: Wilson intervals, logistic critical impulse, (paired) bootstrap.
- `docs/locomotion.md`, ADR 0006; 100+ tests including MuJoCo tests in CI.

### Changed
- Spine limits yaw ±26° → ±20°, pitch ±35° → ±30°: the M2 clearance check missed an
  edge-to-edge overlap that MuJoCo's exact distance found. The check now samples edges.
- IK `clamp=True` projects unreachable targets onto the workspace edge (controllers never crash).
- The env recomputes derived quantities after stepping (the CoM/contacts were one step stale).

### Fixed (analysis)
- The M7 analysis first used a "recovered" outcome that undisturbed trotting robots fail;
  it now uses the pre-registered fall-based outcome plus a calibration step.

## 0.3.0-dev — Milestone 3, code written, not yet run (2026-12-03)

### Added
- `cat01.description.joints`: joint names, default standing pose, actuator groups.
- `cat01.control.actuator`: discrete-time stability check for explicit PD; armature.
- `cat01.sim.robot_cfg`: Isaac Lab 3.0 `ArticulationCfg` (URDF spawn, DCMotor actuators,
  PhysX + Newton settings). API-checked against the v3.0.0 source; **not run yet**.
- `scripts/launch_sim.py`: stand-still simulation with `--check` acceptance test and manifest.
- `isaac` tests for both backends; layering-rule test; `docs/gpu_host_setup.md`; ADR 0005.

### Changed
- Version pins corrected from Isaac Lab 3.0 GA: Newton is the default backend, Isaac Sim is
  optional, PyTorch uses CUDA 13.0, driver ≥ 580.65.06.
- `cat01-doctor` recognises a Newton-only GPU host.
- PD gains moved from `locomotion.yaml` to `simulation.yaml` (actuators section).

## 0.2.0 — Milestone 2 (2026-12-03)

### Added
- Leg kinematics: FK, analytic IK, Jacobian, static torques (`cat01.kinematics.leg`).
- Whole-body kinematics: spine transform, foot/knee positions, nominal stance,
  segment and knee clearance checks (`cat01.kinematics.body`).
- `cat01-urdf`: URDF generated from `robot.yaml`; committed `assets/robot/cat01.urdf`
  with staleness check in tests and CI; independent FK cross-check via `yourdfpy`.
- `docs/kinematics.md`, ADR 0004.

### Changed
- Spine gap 2 → 3 cm and spine yaw limit ±30° → ±26°: the M1 draft let the body
  segments overlap by ~1 mm at combined yaw/pitch extremes.
- Added `hip_offset_y` (2.5 cm), `knee_direction` (inward, cat-like) and a
  `spine_cross` link to the spec.

## 0.1.0 — Milestone 1 (2026-12-03)

### Added
- Feasibility assessment, prior-work review, contribution plan (`docs/feasibility.md`).
- Mechanical architecture and 14-DOF trade study (`docs/mechanical_design.md`).
- Isaac Sim 6.2 / Isaac Lab 3.0 compatibility and remote-GPU workflow (`docs/simulation_setup.md`).
- Validated robot spec `configs/robot.yaml` + loader `cat01.config`.
- `cat01-budget`: first-order mass, CoM, torque and fall-time budget.
- `cat01-doctor`: environment role check (local-dev / gpu-host).
- Seeding and run manifests (`cat01.utils.reproducibility`).
- Unit tests, `isaac` test marker, GitHub Actions CI (Ubuntu + macOS, Python 3.11/3.12).

### Not yet implemented
- Robot USD model, kinematics, simulation, controllers, training (Milestones 2+).
