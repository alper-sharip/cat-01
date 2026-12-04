# 0003 — 14 DOF in simulation; hardware DOF decided at M11

*Date: 2026-12-03 · Status: Accepted*

**Context.** Alternatives considered: 10 DOF (2/leg + spine), 13 DOF (pitch-only
spine), 6 DOF (Felis-style), 12 DOF rigid. See `docs/mechanical_design.md`.

**Decision.** Model 12 leg + 2 spine DOF. Simpler variants are run as
ablations by locking joints from config.

**Consequences.** Extra DOF are nearly free in simulation and keep the spine
comparison unconfounded. The hardware build may use fewer DOF if simulation
shows some joints contribute little; that choice will be its own ADR.
