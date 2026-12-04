# Locomotion and Spine Control (Milestones 5–6)

*Scripted, conventional control: no learning. Code in `src/cat01/locomotion/`,
`src/cat01/spine/`, `src/cat01/control/`. Measured results:
[`results/reports/m5_m6_locomotion.md`](../results/reports/m5_m6_locomotion.md).*

## Control architecture

```
RobotState ──► ScriptedController ──► 14 joint targets ──► DC-motor PD (500 Hz) ──► simulator
 (sensors)     ├─ GaitGenerator (legs, 50 Hz)      kp 8, kd 0.2, torque–speed clip
               └─ SpineController (rigid/locked/active)
```

Everything left of the simulator is pure Python and identical for MuJoCo
(now) and Isaac Lab (Milestone 8). The PD law and torque–speed clipping
mirror Isaac Lab's `DCMotor` exactly (`cat01.control.actuator.dc_motor_torque`).

## Gait generator

A gait is a cycle with phase φ ∈ [0, 1). Each leg has a phase offset; while
its local phase is below the **duty factor** the foot is in **stance** and slides
backward under the hip (pushing the body forward), and otherwise it **swings**
forward on a sine arc. Stride length = the leg's ground velocity × stance time.
Turning adds ω × r_hip to each hip's velocity, so the outer legs take longer
strides. Foot targets go through the analytic IK.

| Gait | Offsets (FL, FR, RL, RR) | Frequency | Duty | Step height |
|---|---|---|---|---|
| trot | 0, ½, ½, 0 (diagonal pairs) | 2.5 Hz | 0.55 | 25 mm |
| walk | 0, ½, ¾, ¼ (lateral sequence) | 1.2 Hz | 0.75 | 20 mm |

**Feedback: Raibert foot placement.** During swing, each touchdown point shifts
by `k · (v_measured − v_commanded)`: if the body is being pushed sideways, the
feet land further that way and catch it. A standing robot that gets pushed
faster than 0.08 m/s starts stepping. `k = 0.15 s` was chosen on tuning seeds
(success on hard pushes 35.4 % → 40.3 %).

**Robustness:** the IK clamps targets beyond reach onto the workspace edge, so
no command can crash the controller. A random-command test enforces this.

**Recovery from a collapsed posture:** a two-waypoint minimum-jerk joint
trajectory (tuck the feet under the hips, then rise). It succeeded in 15/15
runs across all spine conditions.

## Spine conditions

| Condition | Model | Spine targets |
|---|---|---|
| A · rigid | spine joints deleted (segments welded, identical mass/inertia) | — |
| B · locked | joints present | PD to 0 rad, same gains as C |
| C · active | joints present | scripted reactive law (below) |

**Active law (hand-designed heuristic, not optimal):**
`yaw = k_turn·ω_cmd + k_lat·(v_y − v_y,cmd)`, `pitch = −k_pitch·(pitch rate)`,
low-pass filtered (τ = 50 ms) and limited to 90 % of the joint range. `k_turn =
0.3` was fixed by design; `k_lat = −0.3` and `k_pitch = 0` were selected on tuning
seeds. Every gain combination tried scored 34–42 % on the tuning pushes, so
**the tuning found no strong spine effect**, which is itself informative.

## What we measured (5 seeds × 10 s per cell, friction 0.6–1.0)

- **All 27 behaviour × condition combinations ran with 0 falls in 135 runs.**
  Speed tracking error was within ~3 % for straight trotting and within ~7 % for
  turning.
- **Straight trotting:** the active spine (lateral term only) slightly reduces
  body tilt, for example tilt RMS at 0.25 m/s of 3.55° (locked) vs 3.24° (active),
  at a ~2 % speed cost. The effect is small, but consistent across seeds.
- **Turning: the naive turn-assist term makes things worse.** Turning in place
  with the spine bent into the turn under-turns (0.74 vs 0.85 rad/s), wobbles 4×
  more (tilt RMS 3.9° vs 0.9°), and in combined trot + turn it over-rotates.
  The gait generator plans foot positions in each segment's own frame and
  doesn't account for the front hips moving when the spine bends, so legs and
  spine work against each other. Coordinating them is exactly what a learned
  policy (Milestone 9) or a spine-aware gait planner would have to do.
- **Cost of transport** falls with speed (≈3.1 at 0.10 m/s → ≈1.9 at 0.25 m/s,
  mechanical work only, electrical losses ignored) and is essentially the same
  across spine conditions for straight trotting.

## Limitations

- These are open-loop gaits plus one feedback term, with no body-attitude
  control. They're baselines, not a polished locomotion stack.
- Results are for the simulated robot with an *estimated* armature
  (0.005 kg·m²). The M4 sensitivity table shows trotting behaviour depends on it
  noticeably, so hardware system identification (M11) matters.
- 5 seeds per cell is enough to show large differences and consistent small
  ones, but not to rank small effects confidently.
