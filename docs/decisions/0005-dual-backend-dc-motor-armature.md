# 0005 — Dual physics backend, explicit DC-motor actuators with armature

*Date: 2026-12-03 · Status: Accepted, untested until a GPU host runs it*

**Context.** Reading the Isaac Lab v3.0.0 source (rather than the beta notes
used in M1) showed that Isaac Lab 3.0 installs the Newton physics engine by
default and runs without Isaac Sim. PhysX still requires the `isaacsim`
extra. Separately, a discrete-time stability check showed that an explicit
PD controller at dt = 5 ms is unstable on CAT-01's very light leg links
(spectral radius 28 at the knee, 6.5 at the hip).

**Decision.**
1. PhysX via Isaac Sim stays the default (it's what the project brief
   specifies). The articulation config also carries Newton settings, so
   `--physics newton_mjwarp` works with no code changes. The M3 acceptance test
   runs on both.
2. Actuators use Isaac Lab's `DCMotor` model: stall torque and no-load speed
   from `robot.yaml` give a linear torque-speed curve, and the effort clip is at
   stall. The continuous rating becomes a thermal metric, not a hard limit.
3. Each joint gets **armature** (reflected rotor inertia, estimated at
   0.005 kg·m²). This is physically real for highly geared servos and brings
   the spectral radius to about 0.90 on every joint. A unit test records
   that, without armature, the knee and hip would be unstable.

**Consequences.** A comparison across backends becomes possible, which is a
cheap robustness check for every result. The armature value is an estimate
and needs to be identified (M4 sensitivity study, M11 hardware SysID). The
fallback to Isaac Lab 2.3 is now expensive, because its launch API differs
(AppLauncher vs `launch_simulation`).
