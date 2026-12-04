# CAT-01 Feasibility Assessment and Prior Work

*Status: Milestone 1 assessment, 2026-12-03. Numbers marked "budget" come from
`cat01-budget` (first-order hand calculations), not simulation.*

## 1. Verdict in one paragraph

**Simulation: feasible.** A 14-DOF quadruped with a 2-axis spine is well within
what Isaac Lab trains routinely (its locomotion examples use 12-DOF robots with
thousands of parallel environments). **Hardware at 25–30 cm: feasible but tight.**
With smart-servo-class actuators the robot lands around **1.4 kg, ~58 % of it
actuators**, and dynamic trotting/landing loads exceed the continuous torque
rating (fine for short bursts, not sustained). **Full 180° mid-air self-righting
from table height is probably not feasible** at this scale and should be
reframed as a measured *reorientation envelope* (see §4). Ground self-righting
(lying on the back → feet) is feasible.

## 2. Prior work

### MIT CSAIL — Felis (2026)

The closest prior work and the one the project brief points to.

- Two body segments joined by a **motor-driven two-axis universal joint** ("bends
  without twisting") — the same spine topology proposed for CAT-01.
- **Six motors total**: one per leg plus the spine. Legs are 130 mm hip-to-foot,
  with a 200 mm add-on leg module that adds no motors.
- Demonstrated (mostly in physics simulation, with renders): self-righting from
  upside-down in ~0.66 s, reorientation in a simulated zero-g module, forward and
  backward walking, turning in place, jumping, "dancing". A social-media post
  mentions 17/17 successful landings in sim-to-real; the technical report is
  "coming soon" at the time of writing, so mass, controller and hardware details
  are not yet public.
- Lineage: HKU (2023) → UPenn → MIT CSAIL (Computational Design and Fabrication
  Group). Code link: `Frank-ZY-Dou/Computational-Design-Fabrication/tree/main/Felis`.

**What Felis is optimising:** *minimal actuation* — move complexity from the
legs into the body. **What that leaves open:** with one motor per leg, Felis
cannot place its feet laterally or regulate per-leg forces the way a 3-DOF-leg
robot can, so it is not the right platform to ask how a spine helps a
*conventional* quadruped under pushes and rough terrain.

> We will not reproduce Felis's design or claim its capabilities. When its
> technical report is published, update this section and `references.md`.

### Other spine and falling-cat work (non-exhaustive)

| Work | Relevance |
|---|---|
| Kane & Scher (1969), falling-cat model | Classic two-body, no-twist model of zero-angular-momentum reorientation — the physics basis for a 2-axis U-joint spine. |
| CMU Biorobotics "Falling Cat" | 2-DOF reorientation robot targeting a full 180° within ~1 s at room drop heights. |
| Laika (arXiv:1804.06527) | Tensegrity actuated spine; spine motion used to balance on obstacles. |
| SCIQ (NSF PAR 10492610) | Lockable compliant prismatic spine module on a small QDD quadruped; compares spine modules on one platform. |
| Petoi Nybble / Bittle | Open-source servo cat/dog robots — useful hardware reference for scale and cost (no actuated spine). |
| Rudin et al. (2022), massively parallel RL | Standard recipe for PPO locomotion in Isaac; our training baseline. |

Full citations: `docs/references.md`. Entries marked *(verify)* there were cited
from memory and must be checked before any write-up.

## 3. Where CAT-01 can contribute something distinct

The brief's central question — *does an active spine improve stability,
disturbance recovery and locomotion of a compact quadruped?* — is best answered
with a **controlled ablation on a full-DOF leg platform**, which is exactly
what Felis's minimal-actuation design is not. Candidate contributions, in
decreasing order of how defensible they are for an independent project:

1. **Spine ablation study (core).** Same robot, same mass, same leg controller,
   same disturbances: rigid vs locked vs active spine (`configs/spine_conditions.yaml`).
   Measured effect sizes with confidence intervals across seeds — including the
   honest possibility that the effect is small or negative.
2. **Spine for *grounded* push recovery.** Most falling-cat work is aerial. Using
   spine yaw/pitch to shift the CoM and re-time foot placement during lateral
   pushes is less studied at this scale.
3. **Reorientation envelope vs drop height.** Instead of claiming "lands on its
   feet", map *how many degrees* the robot can reorient as a function of fall
   time, initial orientation and actuator limits — and where the 3-DOF legs help
   (variable inertia) versus the spine alone.
4. **Energy cost of the spine.** Does active spine motion pay for itself in
   cost of transport, or only in robustness?

Contribution 1 is the minimum viable research result; 2–4 are extensions.

## 4. Key feasibility numbers (budget)

From `cat01-budget` with the draft `configs/robot.yaml`:

| Quantity | Value | Comment |
|---|---|---|
| DOF | 14 (12 leg + 2 spine) | |
| Total mass | 1.38 kg | actuators ≈ 58 % — typical of small servo robots, and why every gram matters |
| Front / rear half | 0.69 / 0.69 kg | near-equal halves — good for falling-cat reorientation, which works best with similar inertias |
| CoM from spine joint | +3 mm (+2.6 mm after M2 changes) | battery in the rear balances head + compute in the front |
| Knee torque, trot (static) | 0.29 N·m | 0.59 × continuous rating |
| Knee torque, trot (2 g) | 0.59 N·m | 1.17 × continuous — OK in bursts |
| Knee torque, front-pair landing (3 g) | 0.88 N·m | 1.76 × continuous, 0.59 × stall |
| Hip torque, friction-limited push | 0.75–1.12 N·m | 1.5–2.2 × continuous — the hip, not the knee, is the bottleneck for hard pushes |

**Falling-time reality check.** Free fall from 0.75 m (table) lasts 0.39 s; from
1.0 m, 0.45 s. Felis's reported simulated righting time of ~0.66 s corresponds
to a ~2.1 m free fall. The spine's *joint* speed is not the limit (full-range
sweeps take ~0.15–0.20 s at no-load speed); the limits are the achievable
rotation per sweep (inertia ratio, joint range) and the time left to extend
legs for landing. Hence the reframing in contribution 3.

## 5. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Sim-to-real gap for small servos (backlash, compliance, torque–speed curve) | Policies that only work in sim | Actuator model with torque–speed limits from M4; domain randomisation; possibly an actuator network (Hwangbo et al. 2019) at M11 |
| Isaac version churn (3.0 is new) | Lost time | Pins in `configs/platform.yaml`; fallback pairing (Sim 5.1 / Lab 2.3.2) |
| No local GPU | Slow iteration | Keep logic pure-Python and unit-tested on the Mac; GPU only for sim/training |
| Spine effect is small | "Negative" result | Still publishable as a careful ablation; pre-register metrics in `docs/experiments.md` |
| Hardware mass growth | Torque margins vanish | Mass budget is code; CI catches regressions once targets are set |
