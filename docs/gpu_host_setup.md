# GPU Host Setup (Milestone 3)

> **Status: not yet tested.** These steps are written from the Isaac Lab
> v3.0.0 installation docs and source. The first time you run them, fix this
> page wherever reality differs, and commit the fix along with the first run.

## 1. Choose a machine

| Need | Requirement |
|---|---|
| PhysX backend (our default) and viewing the robot | Isaac Sim 6.2: Ubuntu 22.04+/24.04, RTX GPU with RT cores, ≥ 16 GB VRAM, ≥ 32 GB RAM, ≥ 50 GB SSD |
| Newton backend, headless training only | Any CUDA GPU of Turing generation or newer (compute capability ≥ 7.5); Isaac Sim not needed |
| Driver | ≥ 580.65.06 for Isaac Lab 3.0. For Isaac Sim, use the version listed on its requirements page (595.58.03 at the time of writing); Isaac Sim is sensitive to the exact driver branch |

Good options are a cloud instance with an L4, A10G or L40S (all have RT
cores), NVIDIA Brev, or a lab workstation. Data-centre A100/H100 GPUs cannot
run Isaac Sim, but they *can* run Newton-only training later.

## 2. Install Isaac Lab 3.0 (with Isaac Sim)

```bash
# uv (Isaac Lab 3.0's recommended environment manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Isaac Lab at the pinned tag
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab

# Create the environment WITH Isaac Sim (PhysX). Omit --extra isaacsim for Newton-only.
uv sync --extra isaacsim
source .venv/bin/activate

# Smoke test from Isaac Lab's own docs
uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
    --task Isaac-Cartpole-Direct physics=isaacsim_physx
```

Do **not** `pip install torch` yourself. Isaac Lab pins its own CUDA 13 build.

## 3. Install CAT-01 into that environment

```bash
cd ..
git clone https://github.com/alper-sharip/cat-01.git
cd cat-01
uv pip install -e ".[dev]"     # into IsaacLab/.venv, which is still active
cat01-doctor                   # expect: Role: gpu-host
pytest -q                      # unit tests: all pass
```

If `uv run` inside the Isaac Lab folder later removes `cat01` (it re-syncs the
environment), call `python` from the activated `.venv` instead of `uv run`.

## 4. Milestone 3 acceptance test

```bash
python scripts/launch_sim.py --headless --check                      # PhysX
python scripts/launch_sim.py --headless --check --physics newton_mjwarp
pytest -m isaac -s                                                   # both, as tests
```

A pass means: the simulator sees exactly our 14 joints; after 2 s of settling,
the root stays within 1.5 cm of the expected standing height (0.118 m) and
tilts less than 5° for 8 s. Results and `manifest.json` go to
`results/m3_stand/<timestamp>/`.

## 5. Viewing the robot from the Mac

```bash
python scripts/launch_sim.py --livestream 2     # Isaac Sim WebRTC livestream
```

Then connect with NVIDIA's Isaac Sim WebRTC Streaming Client on the Mac. You
may need to open its ports or use an SSH tunnel; check the Isaac Sim
livestream docs for the ports your version uses. Alternatively, record a
video on the host and copy it back.

## 6. If something fails

| Symptom | Likely cause | First thing to try |
|---|---|---|
| Robot explodes or jitters on spawn | Explicit PD unstable, or interpenetration | Check `armature` in `simulation.yaml`; reduce `dt` to 0.002 |
| Robot sinks or slowly collapses | Gains too low for the load | Raise `kp`; compare `max_applied_torque_Nm` against stall torque (1.5 N·m) |
| Joint-name mismatch printed | Importer renamed joints | Fix the generator or name mapping; never hand-edit the URDF |
| Crash at startup | Driver version | Install the exact driver listed for Isaac Sim 6.2 |
