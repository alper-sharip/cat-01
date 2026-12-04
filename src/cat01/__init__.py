"""CAT-01 — Adaptive Spine Quadruped research platform.

Layering rule: everything in this package except ``cat01.sim`` and
``cat01.learning`` must import without Isaac Sim, Isaac Lab or a GPU, so it can
be developed and unit-tested on a laptop. See docs/architecture.md.
"""

__version__ = "0.3.0.dev0"
