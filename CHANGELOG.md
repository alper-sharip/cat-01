# Changelog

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
