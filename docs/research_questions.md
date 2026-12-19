# Research Questions and Hypotheses

**Central question.** Can an actively controlled articulated spine improve the
stability, disturbance recovery and dynamic locomotion of a compact quadruped?

Hypotheses are written *before* experiments so results can't quietly reshape
them. Each names the comparison, the metric and what would count as
disconfirming evidence.

| ID | Hypothesis | Comparison | Primary metric | Disconfirmed if |
|---|---|---|---|---|
| H1 | An active spine increases the lateral push impulse the robot survives while standing and trotting. | C vs B (and A) | Critical impulse at 50 % fall rate | C's critical impulse CI overlaps or falls below B's |
| H2 | Simply *having* a spine joint (locked) does not degrade stability vs a rigid body. | B vs A | Fall rate under the same push schedule | B falls significantly more than A |
| H3 | Spine + legs reorient the body further in a given fall time than legs alone. | C vs B, mid-air | Reorientation angle vs fall time | No significant difference at any tested height |
| H4 | An active spine improves success on uneven terrain and inclines. | C vs B | Success rate, body roll/pitch RMS | No improvement on any terrain class |
| H5 | The stability benefit (if any) costs extra energy. | C vs B | Estimated cost of transport | (exploratory — no prediction direction) |

**Scripted vs learned.** Each hypothesis is tested first with scripted
controllers where possible (M5–M7), then with learned policies (M8–M9). Results
are always reported per controller type; they are never pooled.

**Scope limits stated up front.**
- Simulation results are claims about the simulated robot. Hardware claims
  need hardware data (M11).
- Self-righting from *every* orientation is not assumed; the goal is to map
  where it works and why it fails.

## Status after Milestone 7 (MuJoCo, scripted control only)

| ID | Status | Evidence |
|---|---|---|
| H1 | **Not supported** by its pre-registered criterion: critical-impulse CIs overlap in all 8 state × direction cells. A small paired effect exists: the active spine falls 1.0 pp [0.5, 1.6] less than locked | `results/reports/m7_push_recovery.md` |
| H2 | **Disconfirmed:** the locked spine falls 3.1 pp [2.3, 3.8] more than rigid, consistently across states and directions | same |
| H3 | Not yet tested (M9) | — |
| H4 | Not yet tested on terrain (M9). Flat-ground trotting: slightly less tilt with the active spine; turning is worse | `results/reports/m5_m6_locomotion.md` |
| H5 | Flat-ground trotting: no energy difference. Trot + turn: active costs 19 % more | same |

These results are about **this scripted active controller** in **simulation**. They
don't show that an active spine can't help; they show that a naive reactive one
doesn't help much, and that a compliant spine joint has a stability cost that any
controller must first pay back.

### Spine actuator sweep (exploratory, after M7)

Choosing among realistic spine motors changes push survival by at most ~1.5 pp at equal mass;
spine stiffness (kp 8 → 40) accounts for nearly all of it, and +50 g of body mass matters more
than any motor property tested. No motor closes the locked-vs-rigid gap at equal mass. See
`docs/experiments.md` → "Spine actuator sweep".

### Spine fixes (pre-registered follow-up to the sweep)

- **Correction to H2.** The rigid baseline in M7 and the actuator sweep was pushed slightly
  differently from the spined models (1.8 % of the force on a rear shank instead of the trunk,
  a code bug). With that fixed, the rigid body survives 1.7 pp [1.2, 2.3] less. Read post-hoc
  against the fixed baseline, the locked kp 8 spine is 1.3 pp [0.8, 1.9] worse than rigid, not
  3.1, and a locked spine at kp 40 or stiffer is indistinguishable from rigid. H2's
  "disconfirmed" stands for the soft M7 spine but at under half the size reported; M7 has not
  been rerun with the fix.
- Mass-normalised pushes remove the motor-mass advantage completely (XM430 with vs without its
  50 g: −0.1 pp [−0.6, +0.2]).
- A reflex spine (soft, stiff for 0.5 s when horizontal acceleration averaged over 50 ms
  exceeds 7.0 m/s²) recovers the stiff spine's push survival with no false triggers, but in
  this simulation it does nothing an always-stiff spine does not.
- Post-hoc and exploratory: the active law on a stiff spine is 1.2 pp [0.6, 1.7] above the fixed
  rigid body. That is the first hint in favour of H1, and it needs its own pre-registered run.

See `docs/experiments.md` → "Spine fixes" and `results/reports/spine_fixes.md`.

### Spine confirmation run (pre-registered, fresh seeds 10–29, rigid push fixed)

- **H2, corrected and confirmed on new pushes.** A locked spine at kp 40 or kp 320 is equivalent
  to the rigid body within ±1 pp (−0.3 [−0.6, +0.0] and −0.0 [−0.3, +0.3]). A soft locked spine
  (kp 8) falls 1.4 pp [1.0, 1.9] more. So "having a spine joint" costs stability only if the
  joint is soft. M7's −3.1 pp was 1.7 pp of push bug plus 1.4 pp of softness.
- **H1, direction supported by a new pre-registered test.** A stiff spine with the active law
  survives +0.9 pp [+0.5, +1.3] more pushes than the rigid body (kp 320; +1.1 [+0.7, +1.5] at
  kp 40), with the gain in sideways pushes. H1's original criterion (non-overlapping
  critical-impulse CIs) was not re-tested and stays unmet from M7.
- Still open: the active law's turning penalty; whether a learned controller finds a larger
  effect; whether any of this holds outside MuJoCo.

See `docs/experiments.md` → "Spine confirmation run" and `results/reports/spine_confirmation.md`.

### Turning fix and motor comparison (Dec 18)

- The active law no longer bends into turns (`k_turn = 0`): the bend was the whole turning
  penalty. The remaining law (react to sideways motion) keeps the push benefit and turns as
  well as a locked spine (confirmed on evaluation seeds).
- On a third set of fresh seeds (30–49) a kp 40 active spine again beats the rigid body by
  about one point with four different motors (+0.9 to +1.1 pp). The motor does not matter as
  long as it can deliver about 1 N·m; a 0.52 N·m servo cannot and ends up below rigid.
- Spine default is now kp 40 with the XL430-W250-T class servo.

See `docs/experiments.md` → "Turning fix … and real-motor comparison".

