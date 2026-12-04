# 0001 — Single `cat01` package in `src/` layout

*Date: 2026-12-03 · Status: Accepted*

**Context.** The suggested layout had top-level `robot/`, `simulation/` and
`learning/` folders. Those names only import when Python runs from the repo
root and can clash with other installed packages.

**Decision.** One installable package, `src/cat01/`, with sub-packages per
concern. Isaac-dependent code is confined to `cat01.sim` and `cat01.learning`.

**Consequences.** `pip install -e .` once, then `import cat01.x` works from
tests, scripts and the GPU host alike. Slightly longer import paths.
