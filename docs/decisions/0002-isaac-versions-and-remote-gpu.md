# 0002 — Isaac Sim 6.2 + Isaac Lab 3.0 on a remote GPU host

*Date: 2026-12-03 · Status: Accepted, re-check at Milestone 3*

**Context.** Development happens on a Mac without an NVIDIA GPU; Isaac Sim
supports only Linux / Windows 11 with RTX GPUs. NVIDIA's compatibility matrix
pairs Isaac Sim 6.2 with Isaac Lab 3.0 GA. Isaac Lab 3.0 is a large refactor.

**Decision.** Target Isaac Sim 6.2.0 + Isaac Lab 3.0.0 (Python 3.12, PhysX)
on a remote Ubuntu 24.04 RTX host. Keep Isaac Sim 5.1 + Isaac Lab 2.3.2
(Python 3.11) as the documented fallback. Pins live in `configs/platform.yaml`.

**Consequences.** Package supports Python ≥ 3.11 so it installs into either
Isaac environment. All non-simulation logic must stay pure Python (see
`docs/architecture.md`).
