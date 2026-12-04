# Architecture Decision Records

One short file per significant decision: context, decision, consequences.
Never edit an accepted ADR's decision — supersede it with a new one.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-src-layout-single-package.md) | Single `cat01` package in `src/` layout | Accepted |
| [0002](0002-isaac-versions-and-remote-gpu.md) | Isaac Sim 6.2 + Isaac Lab 3.0 on a remote GPU host | Accepted (re-check at M3) |
| [0003](0003-fourteen-dof-in-simulation.md) | 14 DOF in simulation; hardware DOF decided at M11 | Accepted |
| [0004](0004-urdf-generated-from-spec.md) | URDF generated from robot.yaml; root = rear segment | Accepted |
| [0005](0005-dual-backend-dc-motor-armature.md) | PhysX + Newton backends; DC-motor actuators with armature | Accepted (Isaac side untested) |
| [0006](0006-mujoco-development-backend.md) | MuJoCo for M3–M7 (no GPU); Isaac Lab for RL from M8 | Accepted |
