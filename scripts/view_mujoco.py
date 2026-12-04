"""Watch CAT-01 in MuJoCo's 3D viewer (runs on the Mac).

On macOS the interactive viewer needs MuJoCo's ``mjpython`` launcher:

    mjpython scripts/view_mujoco.py                       # demo, active spine
    mjpython scripts/view_mujoco.py --condition rigid     # compare conditions
    mjpython scripts/view_mujoco.py --push 1.2            # add a 1.2 N·s sideways push
    python  scripts/view_mujoco.py --headless             # no window (CI / servers)

The demo plays: stand -> trot forward -> turn left -> trot + turn -> reverse
-> walk -> crouch -> stand, printing the measured state as it goes. Drag with
the mouse to orbit; double-click a body to select it; Ctrl+right-drag pushes it.
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco
import numpy as np

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import Cat01MujocoEnv

SCRIPT = [
    ("stand", 2.0, Command()),
    ("trot forward 0.15 m/s", 4.0, Command(vx=0.15)),
    ("turn left 0.8 rad/s", 3.0, Command(yaw_rate=0.8)),
    ("trot + turn", 4.0, Command(vx=0.15, yaw_rate=0.5)),
    ("reverse 0.12 m/s", 3.0, Command(vx=-0.12)),
    ("walk 0.06 m/s", 4.0, Command(vx=0.06, gait="walk")),
    ("crouch", 2.0, Command(height=0.08)),
    ("stand", 2.0, Command()),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="active", choices=["rigid", "locked", "active"])
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--push", type=float, default=0.0, help="sideways push impulse (N·s) at t=1 s")
    args = ap.parse_args()

    env = Cat01MujocoEnv(args.condition)
    ctl = ScriptedController(
        env.spec, args.condition, load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
    )
    s = env.reset()
    T = env.control_dt

    viewer = None
    if not args.headless:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(env.model, env.data)
        viewer.cam.distance, viewer.cam.elevation = 0.9, -20

    pushed = False
    for label, secs, cmd in SCRIPT:
        print(f"[{s.t:5.1f}s] {label}")
        for _ in range(int(secs / T)):
            tick = time.time()
            if args.push and not pushed and s.t >= 1.0:
                env.push(np.array([0.0, args.push / 0.1, 0.0]))
                pushed = True
            elif pushed and s.t >= 1.1:
                env.push(np.zeros(3))
            s = env.step(ctl.compute(s, cmd, T))
            if env.fallen(s):
                print(f"[{s.t:5.1f}s] FELL (tilt {math.degrees(s.tilt):.0f}°)")
                return 1
            if viewer is not None:
                if not viewer.is_running():
                    return 0
                viewer.cam.lookat[:] = s.base_pos
                viewer.sync()
                time.sleep(max(0.0, T - (time.time() - tick)))  # real time
        print(
            f"         pos=({s.base_pos[0]:+.2f}, {s.base_pos[1]:+.2f}) m  "
            f"tilt={math.degrees(s.tilt):.1f}°  spine=({math.degrees(s.q[0]):+.1f}°, "
            f"{math.degrees(s.q[1]):+.1f}°)"
        )
    if viewer is not None:
        while viewer.is_running():
            time.sleep(0.05)
    print(f"done (MuJoCo {mujoco.__version__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
