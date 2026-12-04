# Milestones

Status key: ✅ done · 🔨 in progress · ⬜ planned. Nothing is marked done
until its exit criteria are met and checked.

| # | Milestone | Status | Runs on |
|---|---|---|---|
| 1 | Repository, documentation, dev environment | ✅ (see exit criteria) | Mac |
| 2 | Mechanical model and joint configuration (kinematics + USD) | ⬜ | Mac (+ GPU host to view) |
| 3 | Import CAT-01 into Isaac Sim | ⬜ | GPU host |
| 4 | Validate articulation, physics, collisions | ⬜ | GPU host |
| 5 | Conventional (scripted) locomotion | ⬜ | both |
| 6 | Articulated spine vs locked spine | ⬜ | both |
| 7 | Disturbance-recovery experiments | ⬜ | GPU host |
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
- [ ] CI green on GitHub (after first push)
- [ ] GPU host provisioned and `cat01-doctor` reports `gpu-host` → moved to M3

**Explicitly not in M1:** USD model, kinematics, any simulation. Stubs in
`scripts/` refuse to run rather than pretend.

## Milestone 2 — preview

1. Forward kinematics for one leg (pure NumPy) + tests against hand-computed
   poses. *Concepts: homogeneous transforms, DH vs. product-of-exponentials.*
2. Analytical IK for the 3-DOF leg + round-trip tests (IK ∘ FK = identity).
3. Spine geometry: hip positions as a function of spine yaw/pitch.
4. Decide knee direction; workspace plots.
5. Generate the robot description (URDF/MJCF-free: we'll write USD via a
   generator script reading `robot.yaml`, or URDF → Isaac importer — decision
   recorded as an ADR in M2).
