# Mechanical Architecture

*Status: draft architecture (Milestone 1). The numbers live in
`configs/robot.yaml`; this document explains the reasoning behind them.*

## Overview

```
          head (camera/ToF mount)
            │
   ┌────────┴────────┐  spine U-joint   ┌─────────────────┐
   │  FRONT SEGMENT  │═══(yaw → pitch)══│  REAR SEGMENT   │
   │ compute, IMU #1 │   2 actuators    │ battery, IMU #2 │
   └──┬──────────┬───┘                  └───┬──────────┬──┘
      FL         FR                         RL         RR
  abad→flex→knee (3 DOF per leg, 12 total)
```

Body frame: x forward, y left, z up; origin at the spine joint centre.

## Body and spine

- **Two segments**, each 110 × 90 × 50 mm, 30 mm gap (widened from 20 mm in
  M2 after a collision check — see `kinematics.md`). Overall length with head
  ≈ 300 mm (target 250–300 mm).
- **Universal joint, yaw axis then pitch axis**, no roll. This is the
  "bend without twist" topology of the Kane–Scher falling-cat model and of
  Felis. Limits: **yaw ±20°, pitch ±30°**, reduced twice from ±30°/±35° (M2,
  then M4 after MuJoCo's exact collision check; see `kinematics.md`) so the
  segments can't collide (2.1 mm worst-case clearance). At 20° yaw the front
  half's CoM (~8 cm ahead of the joint) swings ~2.7 cm sideways relative to the
  rear, a useful lever for balance, while the joint stays compact.
- **Why yaw-then-pitch?** Yaw first keeps the pitch axis horizontal relative to
  the rear segment, so the rear legs' "sagittal plane" stays well defined for
  gait generation. This is a design choice to revisit in M2 with kinematics.
- **Two IMUs** (one per segment): cheap, and give the spine angle a second,
  independent estimate besides the encoders — useful for sim-to-real.
- **Mass placement**: compute + IMU front, battery rear, so the halves weigh the
  same (0.69 kg each) and the CoM sits ~3 mm ahead of the spine.

## Legs (3 DOF each)

- Joint order from body outward: **hip ab/adduction (x)** → **hip
  flexion/extension (y)** → **knee (y)**.
- Hip offset 25 mm (ab/ad axis to leg plane). Thigh 70 mm, shank 70 mm, nominal stance height 110 mm (79 % of full reach;
  a straight leg is a singularity, so we never stand fully extended).
- **Motor placement:** ab/ad motor in the body; hip-flex motor on the hip
  bracket; knee motor high on the thigh driving the knee through a linkage.
  Keeping mass near the hip lowers leg inertia, which makes swing faster and
  impacts gentler.
- Knee direction (decided in M2): **inward, cat-like** — front knees point
  backward, rear knees forward. Configurable; see `kinematics.md`.

## Actuators

Placeholder class: smart servo, 1.5 N·m stall, 0.5 N·m continuous, 6 rad/s,
57 g (roughly a Dynamixel XL430-class part — **verify against the datasheet**).
The budget shows this is sufficient to stand and trot, marginal for hard
landings and pushes (see `docs/feasibility.md` §4). Alternatives to evaluate at
M11: higher-torque servos (heavier), or small quasi-direct-drive BLDC modules
(better backdrivability and impact tolerance, more cost and electronics).

## Tail

Optional extension, not in the 14-DOF baseline. A 1–2 DOF tail adds a third
inertia for angular-momentum management. We will only add it if the
reorientation envelope study (contribution 3) shows the spine alone is the
limiting factor — and then as its own ablation.

## 14-DOF design vs simpler alternatives

| Option | DOF | Gains | Loses |
|---|---|---|---|
| **A. 12 leg + 2 spine (proposed)** | 14 | Full foot placement incl. lateral stepping; clean spine ablation on a conventional quadruped | Most actuators → heaviest, priciest hardware |
| B. 8 leg (2/leg, no ab/ad) + 2 spine | 10 | Lighter, cheaper (Petoi-like) | No lateral stepping → weak lateral push recovery (Experiment 1); spine and missing ab/ad confounded |
| C. 12 leg + 1 spine (pitch only) | 13 | Simpler joint | No yaw: loses turning assist and the bend-and-sweep reorientation |
| D. Felis-style, 1/leg + 2 spine | 6 | Minimal, already demonstrated | Duplicates prior work; can't answer our question |
| E. 12 leg, rigid body | 12 | Simplest baseline | No research question |

**Decision:** use **A in simulation**. In simulation extra DOF cost almost
nothing, and A *contains* B, C and E as ablations — we can lock joints from
config. The hardware DOF count is decided at Milestone 11 using simulation
evidence (e.g. if ab/ad barely matters, build B). See
`docs/decisions/0003-fourteen-dof-in-simulation.md`.

## Mechanical requirements checklist (for M2–M4)

- [x] Inertia tensors from geometry (boxes/cylinders), not defaults (M2, URDF)
- [x] Joint limits and effort/velocity limits from `robot.yaml` (M2, URDF)
- [x] Simple collision shapes (boxes, cylinders, sphere feet) separate from visuals (M2)
- [ ] Self-collision between segments enabled for spine limits
- [ ] USD split into modules: body segments, spine, leg (instanced ×4), head
