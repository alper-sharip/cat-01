"""Render the viewer demo (scripts/view_mujoco.py's script) to an MP4, offscreen.

    MUJOCO_GL=egl python scripts/render_video.py --condition active --out results/figures/demo.mp4

Needs ffmpeg. On the Mac, rendering uses the default OpenGL (omit MUJOCO_GL).
Videos are ignored by git (see .gitignore): attach them to a GitHub release.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from view_mujoco import SCRIPT  # noqa: E402  (same directory)

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.mujoco_sim.env import Cat01MujocoEnv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="active", choices=["rigid", "locked", "active"])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "figures" / "demo.mp4")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", default="960x540")
    args = ap.parse_args()
    w, h = (int(v) for v in args.size.split("x"))

    env = Cat01MujocoEnv(args.condition)
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = w, h
    ctl = ScriptedController(
        env.spec, args.condition, load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
    )
    renderer = mujoco.Renderer(env.model, h, w)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 0.75, -18.0, 135.0
    s = env.reset()
    T = env.control_dt
    every = max(1, round(1.0 / (args.fps * T)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(round(1.0 / (every * T))),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            str(args.out),
        ],
        stdin=subprocess.PIPE,
    )
    k = 0
    for _, secs, cmd in SCRIPT:
        for _ in range(int(secs / T)):
            s = env.step(ctl.compute(s, cmd, T))
            if k % every == 0:
                cam.lookat[:] = s.base_pos + np.array([0.0, 0.0, -0.03])
                renderer.update_scene(env.data, camera=cam)
                ff.stdin.write(renderer.render().tobytes())
            k += 1
    ff.stdin.close()
    ff.wait()
    print(f"wrote {args.out} ({s.t:.0f} s of simulation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
