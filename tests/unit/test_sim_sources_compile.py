"""Isaac-only code can't run on the Mac, but it must at least be valid Python
and must not leak into the pure-Python packages."""

import ast
import py_compile

import pytest

from cat01.config import REPO_ROOT

ISAAC_ONLY = [
    REPO_ROOT / "src" / "cat01" / "sim" / "robot_cfg.py",
    REPO_ROOT / "scripts" / "launch_sim.py",
]
PURE_PACKAGES = [
    "config.py",
    "description",
    "kinematics",
    "control",
    "utils",
    "sensors",
    "locomotion",
    "spine",
    "evaluation",
]


@pytest.mark.parametrize("path", ISAAC_ONLY, ids=lambda p: p.name)
def test_isaac_sources_compile(path):
    py_compile.compile(str(path), doraise=True)


def test_pure_packages_never_import_isaac():
    """Enforces the layering rule from docs/architecture.md."""
    src = REPO_ROOT / "src" / "cat01"
    files = []
    for item in PURE_PACKAGES:
        p = src / item
        files += [p] if p.is_file() else sorted(p.rglob("*.py"))
    for f in files:
        for node in ast.walk(ast.parse(f.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                forbidden = (
                    "isaac",
                    "omni",
                    "pxr",
                    "mujoco",
                    "cat01.sim",
                    "cat01.mujoco_sim",
                    "cat01.learning",
                )
                assert not m.startswith(forbidden), f"{f.relative_to(REPO_ROOT)} imports {m}"
