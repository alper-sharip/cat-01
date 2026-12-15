"""Compare the browser controller (web/sim.js, run by web/parity_check.mjs) with Python.

Same scenario in both: stand 1 s, then trot at 0.15 m/s for 3 s, active spine.
Prints the largest difference in the robot's full state.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import Cat01MujocoEnv


def main() -> int:
    js = json.load(open(sys.argv[1]))
    loc = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
    env = Cat01MujocoEnv("active")
    ctl = ScriptedController(env.spec, "active", loc)
    s, T = env.reset(), env.control_dt
    for _ in range(50):
        s = env.step(ctl.compute(s, Command(), T))
    d1 = np.abs(np.array(js["stand_qpos"]) - env.data.qpos).max()
    for _ in range(150):
        s = env.step(ctl.compute(s, Command(vx=0.15), T))
    d2 = np.abs(np.array(js["trot_qpos"]) - env.data.qpos).max()
    print(f"max |JS - Python| state difference: stand {d1:.2e}, after 3 s trot {d2:.2e}")
    return 0 if d2 < 1e-5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
