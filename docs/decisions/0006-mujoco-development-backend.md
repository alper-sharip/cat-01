# 0006 — MuJoCo as the development backend; Isaac Lab for massively parallel RL

*Date: 2026-12-03 · Status: Accepted*

**Context.** There is no NVIDIA GPU available. Milestones 3–7 (model
validation, scripted gaits, spine comparison, push experiments) need one
accurately simulated robot at a time, not thousands in parallel. MuJoCo runs
natively on the development Mac and loads our URDF directly.

**Decision.** MuJoCo (`cat01.mujoco_sim`) is the backend for Milestones 3–7.
Isaac Lab (`cat01.sim`, already written for M3) takes over when GPU-parallel RL
starts (M8), on a rented GPU. Controllers, metrics and analysis are shared
through `RobotState`; the PD/torque–speed actuator law is identical in both.

**Consequences.**
- Every Milestone 3–7 result is labelled "MuJoCo". Re-running the key
  experiments in Isaac Lab later gives a cross-simulator robustness check,
  which strengthens any claim.
- The project brief's "Isaac Sim" requirement is met from M8, not M3. This is a
  documented deviation caused by hardware availability.
- MuJoCo becomes a dependency of the CI tests (CPU-only, fast).
