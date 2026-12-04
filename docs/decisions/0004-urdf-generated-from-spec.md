# 0004 — Robot description: URDF generated from robot.yaml, root = rear segment

*Date: 2026-12-03 · Status: Accepted*

**Context.** Isaac Sim works in USD, but USD with physics schemas is hard to
write and test without Isaac. Our development machine has no Isaac.

**Decision.** `cat01-urdf` generates `assets/robot/cat01.urdf` from
`configs/robot.yaml`. The URDF is committed (small text) and guarded by a
staleness test and by an independent FK cross-check (`yourdfpy`). USD is
produced on the GPU host by Isaac's URDF importer in Milestone 3, and is not
committed. The kinematic root is the rear segment.

**Consequences.** Every model number has one source. URDF can't express
everything (e.g. capsules, actuator models, contact sensors); those are added
in the Isaac Lab articulation config in M3–M4, still reading values from
`robot.yaml`.
