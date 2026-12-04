# CAT-01 — Adaptive Spine Quadruped

A compact (~29 cm, ~1.4 kg design target), cat-inspired quadruped with an
**actively controlled two-axis spine**, developed in NVIDIA Isaac Sim / Isaac
Lab with PyTorch.

**Research question:** can an actively controlled articulated spine improve the
stability, disturbance recovery and dynamic locomotion of a compact quadruped?
CAT-01 answers it with a controlled ablation — **rigid vs locked vs active
spine** on the same 12-DOF-leg robot.

> **Project status: Milestones 1–2 of 11 complete; Milestone 3 code written but
> not yet run** (waiting on a GPU machine). Design documents, a validated robot
> spec, leg/spine kinematics, a tested URDF and the Isaac Lab robot config
> exist. The robot has **not been simulated yet**, and there are no
> controllers, trained policies or experimental results. See [docs/milestones.md](docs/milestones.md).

## What works today

```bash
git clone https://github.com/alper-sharip/cat-01.git && cd cat-01
make setup          # python3 -m venv .venv && pip install -e ".[dev]"
make test           # unit tests (Isaac tests auto-skip without a GPU)
make doctor         # what can this machine run? (local-dev / gpu-host)
make budget         # first-order mass / torque / fall-time budget
make urdf           # regenerate assets/robot/cat01.urdf from configs/robot.yaml
```

`make budget` prints, from `configs/robot.yaml`:

```
Degrees of freedom : 14 (12 leg + 2 spine)
Total mass         : 1.383 kg  (actuators 58% of mass)
Front half / rear  : 0.694 / 0.689 kg (ratio 1.01)
...
```

These are hand-calculation estimates, **not simulation results**.

## Design at a glance

| | |
|---|---|
| Body | two 110 × 90 × 50 mm segments + head (≈30 cm long), joined by a yaw (±26°) → pitch (±35°) universal joint |
| Legs | 4 × (hip ab/ad, hip flex, knee); 70 mm thigh, 70 mm shank |
| DOF | 14 actuated (12 leg + 2 spine); tail is an optional later extension |
| Sim stack | Isaac Lab 3.0 · Isaac Sim 6.2 / PhysX (Newton also configured) · Python 3.12 · PyTorch (PPO) |
| Dev setup | Mac for code + unit tests; remote Linux RTX GPU for simulation/training |

## Documentation

- [Feasibility & prior work (incl. MIT CSAIL Felis)](docs/feasibility.md)
- [Mechanical architecture & 14-DOF trade study](docs/mechanical_design.md)
- [Kinematics & robot description (URDF)](docs/kinematics.md)
- [Simulation setup & version compatibility](docs/simulation_setup.md) · [GPU host setup](docs/gpu_host_setup.md)
- [Repository architecture](docs/architecture.md)
- [Research questions](docs/research_questions.md) · [Experimental protocol](docs/experiments.md)
- [Milestones](docs/milestones.md) · [Design decisions](docs/decisions/) · [References](docs/references.md)

## Acknowledgement of prior work

CAT-01's spine topology (a two-axis universal joint between two body segments)
follows the classic falling-cat model and is shared with MIT CSAIL's Felis.
CAT-01 is independently engineered; it does not reuse Felis's design and makes
no claim to its results. Its focus differs: a full-DOF-leg platform for
controlled spine ablations. See [docs/feasibility.md](docs/feasibility.md).

## Research integrity

Every reported number must trace to a run with a `manifest.json` (git commit,
config hashes, seed, versions). Planned features are labelled as planned.
Scripted and learned controllers are always reported separately.

## License

MIT — see [LICENSE](LICENSE).
