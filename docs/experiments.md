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

## Spine fixes (MuJoCo, scripted control; pre-registered, with one amendment and one post-hoc reading)

Three follow-ups to the actuator sweep. Config, comparisons and decision rules:
`experiments/spine_fixes/config.yaml`, committed (3b6b8b5) before any run. Code:
`scripts/run_spine_fixes.py`, `scripts/calibrate_reflex.py`, `cat01.control.spine_actuators.ReflexServo`.
Report with every table: [`results/reports/spine_fixes.md`](../results/reports/spine_fixes.md).
Figure: `results/figures/spine_fixes_survival.png`. Raw data: `results/spine_fixes/20261217-020425/`
(run from commit ffdcdd8, clean tree). 21 variants × 2,160 pushes on the M7 grid, seeds 0–9.
Differences are percentage points (pp) of survival with a 95 % paired bootstrap CI.

**Order of events** (it matters for what counts as pre-registered):
1. Config, code and tests committed. While writing them a bug was found in how the *rigid*
   model is pushed (below); a diagnostic variant for it went into the config.
2. Stability pre-check on a tuning seed (`results/spine_fixes_stability/`): every new variant
   stands and trots at dt 0.002 and 0.001 s; explicit-PD spectral radius 0.32–0.86 using the
   armature alone as inertia.
3. Reflex calibration on tuning seeds (≥ 1000). The first run had a bug (the acceleration
   window was not yet full at the first gait step) and was withdrawn; the corrected run is
   `results/reflex_calibration/20261217-014951/`.
4. **Amendment 1**, before any evaluation run: the three pre-registered trigger signals did not
   separate pushes from normal gait, so two more candidates and a perfect-detector diagnostic
   were added (4 variants). The original reflex variants were kept unchanged.
5. One evaluation run. Nothing was rerun or dropped.
6. **Post-hoc**, after seeing the data: every variant compared against the rigid body with
   the push bug fixed. Same trials, different reference.

### Fix 1 — mass-normalised pushes: the motor-mass advantage disappears

`TrialSpec.mass_normalised` scales the push by (robot mass ÷ mass of the unmodified model), so
every variant gets the same velocity change. Gate: with the flag on, the five variants without
added mass reproduce the earlier sweep exactly, 10,800 of 10,800 trials identical in every
stored column. Then the +50 g variants (push ×1.036):

| Variant | Fixed impulses (earlier) vs rigid | Mass-normalised vs rigid |
|---|---|---|
| XM430-class, locked | +0.2 [−0.3, +0.6] | −2.5 [−3.1, −1.9] |
| XM430-class, active | +0.6 [+0.0, +1.1] | −1.2 [−1.8, −0.6] |
| Bus servo kp 8 + 50 g | −0.6 [−1.2, −0.0] | −3.2 [−4.0, −2.5] |

XM430 with vs without its mass: −0.1 [−0.6, +0.2]. kp 8 with vs without the mass:
−0.2 [−0.6, +0.3]. Both include 0: by the pre-registered rule, mass no longer helps. The
XM430's earlier "win" was entirely the mass.

### Fix 2 — stiffness: a plateau from kp 40 upward

| Locked spine | Survival | vs rigid (pre-registered) | vs rigid, push bug fixed (post-hoc) |
|---|---|---|---|
| kp 8 | 68.0 % | −3.1 [−3.8, −2.4] | −1.3 [−1.9, −0.8] |
| kp 40 | 69.3 % | −1.8 [−2.3, −1.2] | −0.0 [−0.4, +0.3] |
| kp 80 | 69.4 % | −1.6 [−2.1, −1.0] | +0.1 [−0.2, +0.6] |
| kp 160 | 69.4 % | −1.7 [−2.2, −1.1] | +0.0 [−0.3, +0.4] |
| kp 320 | 69.2 % | −1.9 [−2.5, −1.2] | −0.1 [−0.5, +0.2] |
| near-weld diagnostic (kp 1000, 20 N·m) | 69.2 % | −1.8 [−2.4, −1.2] | −0.1 [−0.4, +0.2] |
| kp 320, active | 70.5 % | −0.6 [−1.1, +0.0] | +1.2 [+0.6, +1.7] |

**Pre-registered verdict: the gap to `rigid` does not close.** kp 80, 160, 320 and even a
near-weld joint all stop 1.6–1.9 pp short; kp 320 is no better than kp 40 (−0.1 [−0.5, +0.3]).
Raising the torque limit from 1.5 to 20 N·m at kp 320 changed no outcome (2,160 of 2,160 the
same), so torque is not what limits a locked spine here.

**Why it stops there: the rigid baseline was pushed differently (bug).** The rigid model has no
front segment, and the code that splits the push between the two body segments then indexes
the *last* body in the model. So in every earlier rigid run (M7, the actuator sweep) 1.8 % of
the push force landed on the rear-right shank instead of the trunk. Total force was right;
the application point was not. With the whole push on the trunk (the pre-registered
diagnostic `rigid_trunk_push`), the rigid body survives 69.3 %, i.e. −1.7 [−2.3, −1.2] against
the rigid body as pushed before, and the sign is the same in all 8 state × direction cells.
That is the size of the plateau. A near-weld joint should behave like a rigid body, and it
agrees with the fixed rigid body in 2,146 of 2,160 outcomes (2,115 with the old one).

**Post-hoc reading (exploratory, not pre-registered):** against the fixed rigid body the
locked spine matches it from kp 40 upward, and only kp 8 is clearly worse (−1.3). The active law
on a stiff spine is the only variant above it (+1.2 [+0.6, +1.7]). This needs a rerun with the
baseline fixed in the code and the comparison declared in advance before it is a result.

Hardware note (est.): a plain hobby servo reaches stall within a few degrees of error, roughly
30 N·m/rad for a 1.5 N·m servo, so kp 40 and above probably needs a bus servo with a settable
position gain. kp 320 reaches 1.5 N·m at 0.27° of error.

### Fix 3 — reflex spine (kp 8, switching to kp 320 for 0.5 s when a push is sensed)

Calibration rule (written first): threshold = 1.5 × the largest value in undisturbed standing,
trotting and turning (soft and stiff spine, locked and active, 120 runs); pick the signal with
the best separation (10th percentile of push peaks ÷ largest undisturbed value). Signals are
noise-free.

| Trigger | Separation | Tuning pushes detected | False triggers (60 undisturbed runs) |
|---|---|---|---|
| spine joint speed > 6.911 rad/s | 0.10 | 0 / 288 | — |
| roll/pitch gyro > 6.074 rad/s | 0.72 | 65 / 288 | — |
| horizontal accel, 10 ms > 20.76 m/s² (**pre-registered choice**) | 0.78 | 73 / 288 | 0 |
| horizontal accel, 50 ms > 7.002 m/s² (**amendment 1 choice**) | 1.55 | 272 / 288 | 0 |
| horizontal accel, 100 ms > 5.81 m/s² | 1.53 | 266 / 288 | — |

Ordinary trotting and turning produce spine speeds, gyro rates and 10 ms accelerations as
large as most pushes (foot strikes, gait start, the active law moving the spine), so none of
the three original signals works with a safe threshold. Averaging acceleration over 50 ms
removes the foot-strike spikes.

Evaluation, locked mode (active mode in the report shows the same pattern):

| Reflex | Pushes detected in time | vs always soft (kp 8) | vs always stiff (kp 320) |
|---|---|---|---|
| Pre-registered trigger | 696 / 2,160 (32 %) | +0.5 [+0.1, +0.9] | −0.7 [−1.2, −0.1] |
| Amendment 1 trigger | 1,323 / 2,160 (61 %); 626 of its 670 falls | +1.0 [+0.6, +1.5] | −0.2 [−0.6, +0.4] |
| Perfect detector (diagnostic) | 2,160 / 2,160 | +1.0 [+0.5, +1.6] | −0.2 [−0.8, +0.4] |

- The pre-registered reflex is **not a working fix** by its rule: it beats the soft spine but is
  worse than the always-stiff one, because it misses two pushes in three.
- The amended reflex **meets all three criteria** (better than soft, not worse than stiff, no
  falls and no false triggers when walking or turning), and it already does as well as a
  perfect detector. The pushes it misses are the weak ones that nothing falls from.
- No false triggers anywhere: 0 in the walking/turning check and 0 before the push in all
  8,640 reflex push trials with a real trigger.
- What the reflex does **not** do is beat the always-stiff spine, and in this simulation the
  soft spine has no walking advantage to protect: always-stiff kp 320 walks and turns the same
  or slightly better (turning tilt 0.47° vs 0.96°). So here the reflex buys nothing over
  simply being stiff. It would only earn its complexity if softness helps somewhere this
  experiment does not look (rough ground, landings, a learned controller).

### Walking and turning side effects

9 runs per variant (3 commands × seeds 0–2 × 8 s). No variant fell and none was flagged by the
pre-registered thresholds. The locked stiffness ladder matches the rigid body (tilt 3.70–3.75°,
cost of transport 1.86–1.87, turn rate 0.82–0.83 rad/s for a 0.8 command). The reflex variants
are identical to the kp 8 servo in every number, as they must be with zero triggers. The
active law still costs turning on every spine (0.72–0.74 rad/s, turning tilt 3.5–3.9°).

### Deviations from the plan, and what was decided after seeing data

| What | When | Why |
|---|---|---|
| `rigid_trunk_push` and `k320_strong` diagnostics added (17 variants, not 15) | Before any run, in the pre-registration commit | The rigid push bug was found while writing the code; the second separates stiffness from the torque limit |
| First reflex calibration withdrawn and rerun | Before evaluation | Bug in the calibration script (acceleration window not full at the first gait step); threshold moved from 21.63 to 20.76 m/s² |
| Amendment 1: `reflex2_*` and `reflex_oracle_*` (4 more variants, 21 in total) | After calibration, before evaluation | The pre-registered signals did not separate pushes from gait; decided on tuning-seed data only |
| Comparison of every variant against `rigid_trunk_push` | **After seeing the evaluation data (post-hoc)** | The bug turned out to be as large as the remaining gap |
| The rigid push bug is *not* fixed in the default code path | — | Fixing it changes every earlier rigid number; `rigid` still reproduces M7 exactly. Needs a deliberate rerun of M7 and the sweep |

**Limits.** MuJoCo only; scripted control; idealised actuators (no thermal limits, joint
friction, or backlash on the new variants) and noise-free trigger signals in the world frame;
detection delay, hold time, armature and the hobby-servo stiffness figure are estimates; the
walking check is a screen, not a measurement; no correction for multiple comparisons (21
pre-registered and 10 amendment comparisons). The post-hoc reading is exploratory.

## Spine confirmation run (MuJoCo, scripted control; pre-registered, fresh seeds)

Why: the spine-fixes run found the rigid push bug and, against the corrected rigid body, a
post-hoc hint that a stiff active spine survives more pushes (+1.2 pp [+0.6, +1.7], seeds 0–9).
A comparison chosen after seeing the data is a hypothesis, so it was tested once on new pushes.

What was done, in order:

1. **Rigid push fixed.** The whole push now lands on the trunk by default (`push_split`,
   regression tests). `--legacy-rigid-push` reproduces any run made before the fix. Gate
   (`scripts/verify_rigid_push_fix.py`): the new default equals the stored `rigid_trunk_push`
   trials, the legacy switch equals the stored `rigid` trials, and a spined variant is
   unchanged, 2,160 of 2,160 trials each in all 34 stored columns.
2. **Pre-registration** (`experiments/spine_confirmation/config.yaml`, commit bffddb9, pushed
   before the run): seeds 10–29, never used before; 7 variants × 4,320 identical pushes; one
   primary test (P1) and seven secondary comparisons with their rules.
3. **One run**, uninterrupted, from a clean tree: `results/spine_confirmation/20261217-075959/`.
   Report: `results/reports/spine_confirmation.md`.

Result:

- **P1 confirmed.** Stiff spine (kp 320) with the active law minus rigid body: **+0.9 pp
  [+0.5, +1.3]**. Only the spine survived 53 pushes, only the rigid body 14 (exact McNemar
  p = 1.8e-06). Resampling seeds instead of pushes gives [+0.6, +1.2]; the spine was ahead in
  18 of 20 seeds and behind in 1.
- **The realistic servo does it too** (secondary): kp 40 with the active law, +1.1 pp
  [+0.7, +1.5] against rigid.
- **A stiff locked spine costs nothing** (secondary, equivalence within ±1 pp): kp 40
  −0.3 [−0.6, +0.0]; kp 320 −0.0 [−0.3, +0.3].
- **A soft spine does cost** (secondary): kp 8 locked −1.4 [−1.9, −1.0]; kp 8 with the active
  law is still below rigid, −0.6 [−1.0, −0.2] (reported, no rule).
- The active law adds +0.9 pp at kp 8 and at kp 320 (both CIs above 0).
- Descriptive: the gain is in sideways pushes (+1.3 to +1.7 pp in the four left/right cells,
  each CI above 0) and absent for front/back pushes (−0.2 to +0.7, all CIs include 0).

How to read it: the effect is real in this simulation and small — about 9 more pushes survived
per 1,000. It answers "does an actively controlled spine help push recovery at all?" with a
qualified yes, for sideways pushes, when the spine is stiff. It is not H1's original
criterion (critical impulse), and the same active law still slows and destabilises turning.
Limits as before: MuJoCo only, scripted control, idealised actuators, estimated parameters.

## Turning fix (tuning seeds) and real-motor comparison (pre-registered, fresh seeds 30–49)

### Turning fix: the turn assist is switched off (active law v2)

The first active law bent the spine into a commanded turn (`k_turn = 0.3`). On tuning seeds
(`experiments/turning_fix/config.yaml`, `results/turning_fix/`):

- The turn assist was the whole cause of the turning penalty: turn rate 0.735 vs 0.833 rad/s
  for a 0.8 command and tilt 3.5° vs 0.7°. With `k_turn = 0` the active spine turns like the
  locked one (0.832 rad/s, 0.68°). The sideways-motion term is harmless.
- Hypothesis tested and rejected: the feet were placed as if the body were straight. A
  spine-aware foot placement (`GaitGenerator.spine_aware`) made it slightly worse (0.707).
  Bending the other way wobbled just as much, and even a 2.6° bend tripled the tilt. So with
  this gait the bend itself is the problem. Why is not established.
- Dose test with the rule written first: every non-zero `k_turn` (0.05–0.30) failed it.
- **`k_turn` is now 0** (`configs/spine_conditions.yaml`). Push trials command no turn, so no
  push result changes (288 of 288 sampled trials identical apart from the recorded gain).
- Confirmed on evaluation seeds 30–34 (T1 in the motor run): PASSED. Active vs locked on the
  same servo: 0.834 vs 0.836 and 0.823 vs 0.824 rad/s, tilt never higher.

### Which spine motor works best?

Six purchasable motors with datasheet torque, speed and mass, all with the active law v2 at
kp 40 (`experiments/spine_motors/config.yaml`, commit 03c9663, pushed before the run).
Run `results/spine_motors/20261218-214903/`; report `results/reports/spine_motors.md`.
4,320 fair (mass-normalised) pushes per motor, 2,160 as-built (fixed-impulse) pushes, and
25 walking/turning runs per motor.

- **Four motors are indistinguishable on fair pushes**, all above the rigid body: XC330-T288
  +1.1 pp [+0.7, +1.5], AKE40-6 +0.9 [+0.5, +1.4], XL430-W250 +0.9 [+0.5, +1.3], XM430-W350
  +0.9 [+0.5, +1.3]. This is the third set of fresh seeds on which a kp 40 active spine beats
  the rigid body by about one point.
- **Feetech STS3215: +0.8 [+0.4, +1.2].** By the rule it falls just outside the top group
  (−0.3 [−0.7, −0.05] against the leader). Post-hoc: against the XL430 the difference is
  −0.16 pp (22 vs 29 discordant pushes), i.e. nothing. Its 0.9° gear play is an estimate.
- **XL330-M288 is disqualified**: it survives fewer pushes than the rigid body
  (−0.6 [−1.0, −0.1]), hits its 0.52 N·m limit in 87 % of pushes and trots at 107 % of its
  rated torque. The spine needs about 1 N·m of peak torque at kp 40 (median push peak
  0.9 N·m), more than the 0.39 N·m measured at kp 8 in M7.
- **As built, weight dominates**: with fixed impulses the heavy AKE40-6 (+166 g) scores +6.7 pp
  and the XM430 (+50 g) +2.7, while the light XC330 (−68 g) scores −1.5. That is the robot's
  mass, not the motor; ballast would do the same.
- Walking and turning: no falls with any motor; turn rate 0.83 rad/s for all; trotting energy
  within 5 % of each other.
- **Verdict by the pre-registered rules: Dynamixel XL430-W250-T** (top group, within 2 % of the
  lowest trotting energy, cheapest of those). It is also the servo already in the mass budget.

New default spine: kp 40, kd 0.45 (`configs/simulation.yaml: actuators.spine`). Everything up
to M7 is pinned to the old gains and still reproduces (M7 240 of 240 sampled trials, M5/M6 8
of 8 sampled runs, motor variants 108 of 108).

Limits: MuJoCo only; scripted control; idealised actuators; gains, backlash and reflected
inertia are estimates; the rated-torque check is a proxy for heating; the AKE40 is modelled
without its driver and at half its rated voltage.

Erratum (found while writing up, after the run): the "17-20" USD price recorded for the
Feetech STS3215 in `experiments/spine_motors/config.yaml` comes from listings of the 7.4 V
version; the 12 V version's price was not confirmed. The config is left as pre-registered.
Price was only the last tie-break and the STS3215 was not in that tie, so the verdict is
unaffected.
