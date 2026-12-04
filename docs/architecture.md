# Repository Architecture

## Layout

```
CAT-01/
├── README.md, LICENSE, CHANGELOG.md, pyproject.toml, Makefile
├── configs/                 # ALL numbers live here, never hard-coded
│   ├── robot.yaml           # geometry, joints, actuators, mass budget (source of truth)
│   ├── platform.yaml        # Isaac Sim / Lab / Python / driver pins
│   ├── simulation.yaml      # physics dt, friction, scene   (draft)
│   ├── locomotion.yaml      # scripted gait parameters       (planned)
│   ├── training.yaml        # PPO hyper-parameters, seeds    (planned)
│   └── spine_conditions.yaml# rigid / locked / active definitions
├── src/cat01/               # the installable Python package
│   ├── config.py            # load + validate robot.yaml -> RobotSpec
│   ├── description/         # mass/torque budget [M1], URDF generator  [M2]
│   ├── kinematics/          # leg FK/IK/Jacobian, spine, clearances    [M2]
│   ├── control/             # DC-motor PD law, stability check, ScriptedController [M3-6]
│   ├── sensors/             # RobotState: the simulator-neutral interface [M3]
│   ├── locomotion/          # gait generator, Raibert feedback, behaviours [M5]
│   ├── spine/               # rigid / locked / active spine controllers  [M6]
│   ├── evaluation/          # Wilson/bootstrap/logistic stats, push analysis [M7]
│   ├── mujoco_sim/          # MuJoCo model, env, push trials (mujoco)   [M3-7]
│   ├── sim/                 # Isaac Lab ArticulationCfg   (Isaac only)  [M3, not run]
│   ├── learning/            # tasks, rewards, PPO         (Isaac only)  [M8+]
│   └── utils/               # doctor, seeding, run manifests            [M1]
├── assets/                  # USD robot + environments (small, text USD only)
├── experiments/             # protocol + config per experiment
├── scripts/                 # thin CLI entry points (launch, train, evaluate)
├── tests/{unit,simulation,integration}/
├── results/                 # git-ignored outputs; figures/reports kept
└── docs/                    # design, decisions (ADRs), experiments, references
```

## Changes from the suggested structure, and why

1. **`src/cat01/` package instead of top-level `robot/`, `simulation/`,
   `learning/`.** Top-level folders named `robot` or `simulation` become
   global import names that can collide with other packages, and they only
   import when you run from the repo root. A single installed package
   (`import cat01.kinematics`) works the same in tests, scripts, notebooks and
   on the GPU host. The `src/` layout also guarantees tests run against the
   installed package, not stray files. (ADR 0001)
2. **`configs/platform.yaml`** added so version pins are data, read by
   `cat01-doctor`, not prose that drifts.
3. **`configs/spine_conditions.yaml`** added because the rigid/locked/active
   comparison is the heart of the project and must be defined once.
4. **`docs/decisions/`** (Architecture Decision Records): short, dated notes of
   *why* a choice was made. Future-you will thank present-you.
5. **No `assets/textures/`** yet — visuals are deliberately last.

## The layering rule (most important design decision)

```
          ┌───────────────────────────────┐
          │ scripts/  (CLI entry points)  │
          └──────────────┬────────────────┘
          ┌──────────────▼────────────────┐
  sim     │ cat01.mujoco_sim (CPU)        │  may import mujoco
  layer   │ cat01.sim  cat01.learning     │  may import isaacsim / isaaclab / torch (GPU)
          └──────────────┬────────────────┘
          ┌──────────────▼────────────────┐
  any     │ kinematics control sensors    │  NumPy + PyYAML only; never imports a simulator
  machine │ locomotion spine evaluation   │  -> unit-tested on the Mac and in CI (enforced by a test)
          │ description config utils      │
          └───────────────────────────────┘
```

Arrows point downward only: pure-Python modules never import the Isaac layer.
This is what makes development on a Mac productive — the hard logic (gaits,
kinematics, metrics, rewards maths) is testable in milliseconds, and the GPU
host only does what genuinely needs physics.

## Data and artifact policy

- **In git:** code, configs, docs, small text USD (`.usda`), final figures,
  short CSV summaries.
- **Not in git:** checkpoints (`*.pt`), logs, videos, large binary USD, raw
  rollouts. These go to the GPU host disk / object storage, or GitHub Release
  assets for milestone snapshots. Every result folder carries `manifest.json`.
- No Git LFS for now (GitHub LFS quotas are small and it complicates clones);
  revisit if binary assets become necessary.

## Testing tiers

| Tier | Folder | Runs where | Marker |
|---|---|---|---|
| Unit | `tests/unit/` | Mac, CI | — |
| MuJoCo | `tests/mujoco/` | Mac, CI | skipped if `mujoco` missing |
| Simulation | `tests/simulation/` | GPU host | `@pytest.mark.isaac` (auto-skipped elsewhere) |
| Integration | `tests/integration/` | GPU host | `isaac` — full launch → step → metrics path (M4+) |
