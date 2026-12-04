# Simulation Setup and Compatibility

*Checked against NVIDIA documentation on 2026-12-03 and re-checked against the
Isaac Lab v3.0.0 source in Milestone 3. Version pins live in
`configs/platform.yaml`; update both together. Step-by-step host install:
[gpu_host_setup.md](gpu_host_setup.md).*

> **M3 correction.** Isaac Lab 3.0 GA installs the **Newton** physics engine by
> default and runs **without Isaac Sim**. Isaac Sim (and PhysX) is an optional
> `isaacsim` extra. Headless Newton training doesn't need an RTX GPU. The M1
> PyTorch pin (2.10, CUDA 12.8) came from beta notes; GA installs PyTorch with
> CUDA 13.0. See ADR 0005.

## Two simulators (decided in M3, ADR 0006)

| | MuJoCo (now) | Isaac Lab (from M8) |
|---|---|---|
| Runs on | the Mac / any CPU | NVIDIA GPU host (rented) |
| Used for | M3–M7: validation, scripted gaits, spine comparison, push experiments | M8–M9: massively parallel PPO training |
| Code | `src/cat01/mujoco_sim/` | `src/cat01/sim/` (written, not yet run) |
| Shared | URDF, `RobotState`, controllers, DC-motor PD law, metrics, analysis | same |

**On the Mac:**

```bash
pip install -e ".[dev,mujoco,analysis]"
mjpython scripts/view_mujoco.py              # 3D viewer + gait demo (macOS needs mjpython)
python scripts/validate_physics.py           # M4 report
python scripts/evaluate_locomotion.py        # M5–M6 report
python scripts/run_push_experiment.py        # M7 sweep (~10–20 min on 2 cores)
python scripts/render_video.py               # MP4 of the demo (needs ffmpeg)
```

## The constraint: two machines

Isaac Sim needs an NVIDIA RTX GPU on Linux or Windows 11. It does **not** run
on macOS, so the development Mac cannot run the simulator at all — not even
slowly.

| Machine | Role | Runs |
|---|---|---|
| Mac (local) | `local-dev` | editing, docs, pure-Python modules (config, kinematics, control maths, metrics), unit tests, plotting results |
| Remote Linux + NVIDIA RTX GPU | `gpu-host` | Isaac Sim (viewer via streaming), Isaac Lab training/evaluation, `isaac`-marked tests |

`cat01-doctor` reports which role a machine can play.

## Version selection

| | **Primary** | Fallback |
|---|---|---|
| Isaac Sim | **6.2.0** (GA) | 5.1.0 |
| Isaac Lab | **3.0.0** (GA; `v3.0.0` tag / `release/3.0.0` branch) | 2.3.2 |
| Python | 3.12 | 3.11 |
| PyTorch | CUDA 13.0 build, installed by Isaac Lab | per Isaac Lab 2.3 installer |
| OS | Ubuntu 24.04 (22.04 still works but is deprecated) | Ubuntu 22.04 / 24.04 |
| Linux driver | ≥ 580.65.06 (Isaac Lab); Isaac Sim's listed version for PhysX/rendering | 580.65.06 |
| Physics | PhysX via Isaac Sim (default); Newton also configured | PhysX |

**Why primary = 6.2 / 3.0:** it's the current GA pairing on NVIDIA's
cross-product compatibility matrix, and starting a new project on the old line
means a migration later. **Why keep a fallback:** 3.0 introduced a large
multi-backend refactor (PhysX, Newton, kit-less), and NVIDIA's forums show
driver-specific crashes are common; if the newest line blocks us for more than a
day at Milestone 3, drop to 5.1 / 2.3.2 and record the decision in
`docs/decisions/`.

**Driver warning:** Isaac Sim is sensitive to the exact NVIDIA driver branch.
Install the version listed in the requirements page for the chosen Isaac Sim,
not simply "latest".

**PyTorch:** never `pip install torch` yourself on the GPU host. Isaac Lab's
installer pins a specific build; a second torch install is a classic source of
CUDA/NCCL conflicts.

## GPU host options

Minimum spec per NVIDIA: GeForce RTX 4080-class, 16 GB VRAM, 32 GB RAM, 50 GB
SSD. GPUs **without RT cores (A100, H100) are not supported.** Practical
choices:

- Cloud instances with RT-core GPUs (A10G, L4, L40S, RTX 4090/5090/PRO 6000).
  Run NVIDIA's *Isaac Sim Compatibility Checker* on the instance first.
- NVIDIA Brev (an officially supported cloud route).
- A lab/university workstation, if available.

For headless RL training a 24 GB card is comfortable for thousands of parallel
small-robot environments; for the GUI you need streaming (below).

## Workflow

```
Mac: edit + unit test ──git push──▶ GitHub ──git pull──▶ GPU host
                                                          │ train / evaluate (headless)
Mac: plots, reports ◀── rsync results/ (not git) ─────────┘
Mac: view robot     ◀── Isaac Sim WebRTC livestream ──────┘
```

1. On the Mac: `make setup && make test` (or the commands in the README).
2. On the GPU host: install Isaac Sim + Isaac Lab following NVIDIA's guide for
   the pinned versions, then `pip install -e ".[dev]"` **into Isaac Lab's
   Python environment**, then `cat01-doctor` should report `Role: gpu-host`.
3. Run `pytest -m isaac` on the host to execute the simulation smoke tests.
4. Checkpoints, videos and raw logs stay on the host / object storage; only
   small summaries (CSV, figures) come back, and the run's `manifest.json`
   always travels with them.

Detailed host install steps: [gpu_host_setup.md](gpu_host_setup.md) (written in
M3, still untested).

## ROS 2 (evaluation, not yet adopted)

ROS 2 is the likely bridge to real hardware (Milestone 11), and Isaac Sim
ships ROS 2 bridges. We are **not** adding it now: it brings a large dependency
and build system with no benefit until there is hardware or an external
planner to talk to. Re-evaluate at M10; check the Isaac ROS / ROS workspace
pairing in NVIDIA's compatibility matrix at that time.
