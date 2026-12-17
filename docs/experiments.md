# Experimental Protocol

*Status: Experiments 1–2 run in MuJoCo with scripted control (Milestone 7);
Experiments 3–4 planned for M9. See "As run" below for exactly what was done
and how it differs from this plan.*

## Rules that apply to every experiment

1. **Conditions** come from `configs/spine_conditions.yaml` (A rigid, B locked,
   C active). Mass, inertia, leg controller, terrain, disturbance schedule and
   seeds are identical across conditions.
2. **Trials and seeds.** ≥ 5 training seeds for any learned controller; ≥ 100
   evaluation episodes per condition per disturbance level (cheap in parallel
   sim). Seeds are listed in the experiment config, not chosen after the fact.
3. **Statistics.** Report mean and 95 % bootstrap confidence intervals.
   Success rates use Wilson intervals. Effects are reported as differences with
   CIs, not just p-values.
4. **Provenance.** Every run calls `cat01.utils.reproducibility.start_run`,
   which writes `manifest.json` (git commit + dirty flag, config hashes, seed,
   versions). A figure without a manifest behind it is not used.
5. **No fabrication, no cherry-picking.** All runs of a pre-declared sweep are
   reported, including failures. Videos are labelled as representative or
   best-case.

## Experiment 1 — Disturbance recovery

- **Disturbance:** external force applied at the CoM of the front segment
  (later: rear, and spine joint) as a rectangular pulse.
- **Sweep:** direction {forward, backward, left, right} × magnitude × duration
  {50, 100, 200 ms}. Magnitudes are expressed as impulse relative to body
  momentum scale (m·√(g·h)) so they transfer across mass changes.
- **States:** quiet stand, trot in place, trot forward.
- **Recovery success:** no body–ground contact other than feet, and body roll
  and pitch back within ±10° within 2 s of disturbance end.
- **Metrics:** success rate; recovery time; max CoM displacement; max body
  angular velocity; falls. **Critical impulse** = impulse at which success
  crosses 50 % (logistic fit).

## Experiment 2 — Spine control comparison

The A/B/C comparison applied across Experiments 1, 3 and 4. In addition, a
spine-specific study: active-spine controllers of increasing capability
(fixed posture offsets → reactive scripted → learned) to see *which* spine
behaviour produces any benefit.

## Experiment 3 — Self-righting

- **Ground righting:** start lying on back/side at rest; success = upright on
  four feet within 5 s. Sweep initial roll in 15° steps.
- **Aerial reorientation:** release at drop height *h* ∈ {0.3, 0.5, 0.75, 1.0,
  1.5, 2.0} m with initial roll ∈ {0°, 45°, …, 180°}, zero initial angular
  velocity. Metrics: body roll at touchdown, landing success (feet-first, no
  body contact), peak landing acceleration and peak joint torque.
- **Expected limitation:** first-order budget gives 0.39 s of fall from 0.75 m;
  full 180° righting at that height is not expected. The output is the
  *envelope*: achievable reorientation angle vs fall time.

## Experiment 4 — Adaptive locomotion

- **Terrains:** flat; random rough (height noise levels); inclines {5°, 10°,
  15°, 20°}; discrete obstacles (step heights as fractions of stance height);
  moving-ground disturbance.
- **Metrics:** success (reach goal without falling), velocity tracking error,
  roll/pitch RMS, foot slip, estimated cost of transport
  (Σ|τ·ω| dt / (m g d), mechanical — electrical losses ignored and stated).

## Outputs

`results/<experiment>/<run_id>/` with `manifest.json`, `episodes.csv`,
`summary.csv`; figures to `results/figures/` produced only by scripts, never
by hand.

## As run — Experiments 1–2 (Milestone 7, MuJoCo, scripted control)

Config: `experiments/disturbance_recovery/config.yaml`. Code:
`src/cat01/mujoco_sim/push.py`, `scripts/tune_controllers.py`,
`scripts/run_push_experiment.py`. Report:
[`results/reports/m7_push_recovery.md`](../results/reports/m7_push_recovery.md).

**Procedure**
1. **Tuning (seeds ≥ 1000 only).** Stage 1: Raibert gain ∈ {0, 0.05, 0.1, 0.15,
   0.2} on the locked condition. Stage 2: active-spine k_lat ∈ {−0.6 … 0.6} ×
   k_pitch ∈ {−0.1, 0, 0.1}. Rule: highest success rate, with ties going to the
   smaller gain. 144 trials per setting.
2. **Evaluation (seeds 0–9).** 3 conditions × 2 states (stand, trot 0.15 m/s) ×
   4 directions × 9 impulses (0.6–4.0 N·s) × 3 durations (0.04, 0.1, 0.2 s)
   × 10 seeds = 6,480 trials.
3. **Paired design.** Each seed fixes ground friction (U[0.6, 1.0]), push delay
   (U{0…0.4 s}, a full trot cycle) and direction jitter (±10°), identically
   for every condition. Condition differences are estimated with a paired
   bootstrap over matched disturbances.
4. **Push.** A constant force for the duration, split between the two
   segments in proportion to their subtree masses (≈ through the whole-robot CoM).

**Deviations from the plan above (and why)**
| Plan | As run | Reason |
|---|---|---|
| ≥ 100 episodes per condition per disturbance level | 30 per (condition, state, direction, impulse); 270 per critical-impulse fit | CPU-only budget (2 cores). CIs are reported so the precision is visible |
| Success: roll/pitch within ±10° within 2 s | No body–ground contact and tilt > 60° never reached; then tilt < 8° **and** roll/pitch rate < 1 rad/s held for 0.3 s within the 3 s window | A rate condition prevents counting a robot that is still swinging through upright as "recovered" |
| Push at front-segment CoM | Split across segments ≈ at whole-robot CoM | Applying it to one segment would favour one spine condition |
| Magnitudes as impulse relative to m·√(g·h) | Absolute impulse in N·s (the scale m·√(g·h) = 1.49 N·s is noted) | Same robot mass in every condition, so normalising changes nothing |
| Experiment 2's controller ladder (offsets → reactive → learned) | Only the reactive scripted controller so far | Learned controllers are M9 |

## Spine actuator sweep (MuJoCo, scripted control; exploratory)

Question: does the *kind* of spine motor change push recovery? 13 variants
(`experiments/spine_actuators/config.yaml`: bus servo at kp 8 and kp 40, with 0.5° gear play,
an XM430-class servo, a series-elastic actuator, a backdrivable BLDC/QDD at two stiffnesses, a
passive spring, each locked or with the M7 active law) on the exact M7 push grid and seeds
(2,160 paired pushes each). Models live in `src/cat01/control/spine_actuators.py`. Report:
`results/reports/actuator_sweep.md`; raw data: `results/actuator_sweep/20261216-201239/`.
Not pre-registered. Four ablation rows were added after seeing the first results.

What it shows:

1. **Stiffness is the lever, the motor type is not.** At kp 8, the bus servo, the same servo
   with 0.5° backlash and a backdrivable BLDC are indistinguishable (−3.1 pp vs rigid). At
   kp 40, bus servo, BLDC and SEA all land around −1.7 pp. Backlash, reflected inertia
   (0.0002–0.0094 kg·m²), damping (kd 0.45 vs 0.6), torque limit and elastic vs stiff
   transmission made no difference we could resolve. That fits M7's measurement that the spine
   never needs more than 0.39 N·m or 1.6 rad/s.
2. **The apparent XM430 win is a mass effect.** The XM430-class variant matched the rigid body
   (+0.2 pp). Removing its extra 50 g dropped it to −2.3 pp. Adding the same 50 g to the cheap
   kp 8 servo lifted it by +2.5 pp. Pushes are fixed impulses, so 3.6 % more mass means a
   smaller velocity change per push. Any hardware comparison must be mass-matched (or pushes
   scaled by mass) before it says anything about the motor.
3. **Active control adds about 0.5–1 pp** on every motor, and on every motor it costs turning
   (yaw rate 0.72–0.74 vs 0.83–0.85 rad/s commanded 0.8; turning tilt RMS about 3.5° vs about
   0.7°). This is the same naive-turn-assist problem seen in M7.
4. Nothing fell during undisturbed walking or turning with any variant (9/9 each).

Limits: estimated parameters are marked `est.` in the config. These are rigid-body MuJoCo
actuator models (no thermal, friction or encoder effects), and the controllers are scripted,
not learned. A learned (M8+) controller may use a compliant spine differently.
