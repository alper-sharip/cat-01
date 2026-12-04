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
