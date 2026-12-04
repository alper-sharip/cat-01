# Changelog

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
