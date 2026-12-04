# Milestones

Status key: ✅ done · 🔨 in progress · ⬜ planned. Nothing is marked done
until its exit criteria are met and checked.

| # | Milestone | Status | Runs on |
|---|---|---|---|
| 1 | Repository, documentation, dev environment | ✅ (see exit criteria) | Mac |
| 2 | Mechanical model and joint configuration (kinematics + URDF) | ✅ (see exit criteria) | Mac |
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

## Milestone 3 — preview

1. Provision the GPU host; `cat01-doctor` → `gpu-host`.
2. Convert `cat01.urdf` → USD with Isaac Lab's URDF converter (check the tool
   path for Isaac Lab 3.0), and record the converter settings in a config file.
3. Isaac Lab `ArticulationCfg` for CAT-01 that reads limits and gains from
   `robot.yaml`.
4. `scripts/launch_sim.py`: spawn CAT-01 on flat ground and hold the nominal
   stance (from `body.nominal_stance`); view it over livestream.
5. `isaac`-marked tests: joint names and limits in USD match `robot.yaml`.
