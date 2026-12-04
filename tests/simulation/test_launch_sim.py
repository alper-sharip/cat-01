"""Milestone 3 acceptance test — GPU host only (auto-skipped elsewhere).

Runs scripts/launch_sim.py headless in a subprocess (Isaac's runtime is best
kept out of the pytest process) and requires it to pass its stand-still check.
"""

import importlib.util
import subprocess
import sys

import pytest

from cat01.config import REPO_ROOT


@pytest.mark.isaac
@pytest.mark.parametrize("physics", ["isaacsim_physx", "newton_mjwarp"])
def test_robot_stands_still(physics):
    if physics == "isaacsim_physx" and importlib.util.find_spec("isaacsim") is None:
        pytest.skip("PhysX via Isaac Sim needs the isaacsim extra")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "launch_sim.py"),
        "--headless",
        "--check",
        "--physics",
        physics,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    print(result.stdout[-4000:])
    assert result.returncode == 0, result.stderr[-4000:]
