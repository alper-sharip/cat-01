"""Why does the active spine hurt turning, and what fixes it? TUNING SEEDS ONLY (>= 1000).

Runs undisturbed turning and trotting with several versions of the active law on the kp 40
servo, plus the locked spine and the rigid body as references.

    python scripts/tune_turning.py --processes 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.control.spine_variants import load_spine_variants
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import Cat01MujocoEnv
from cat01.spine.controllers import ActiveSpineGains
from cat01.utils.reproducibility import start_run

CONFIG = REPO_ROOT / "experiments" / "turning_fix" / "config.yaml"
LOC = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def run_one(job: dict) -> dict:
    law, cmd_cfg, seed, secs = job["law"], job["command"], job["seed"], job["secs"]
    known = load_spine_variants()
    mode = law["mode"]
    env = Cat01MujocoEnv(mode)
    if mode != "rigid":
        env.use_spine_variant(known[law["servo"]])
    env.model.geom_friction[:, 0] = float(np.random.default_rng(seed).uniform(0.6, 1.0))
    gains = ActiveSpineGains(k_turn=law.get("k_turn", 0.0), k_lat=law.get("k_lat", 0.0))
    ctl = ScriptedController(
        env.spec, mode, LOC, spine_gains=gains, spine_aware_gait=bool(law.get("spine_aware", False))
    )
    cmd = Command(vx=cmd_cfg.get("vx", 0.0), yaw_rate=cmd_cfg.get("yaw_rate", 0.0))
    T, s = env.control_dt, env.reset()
    for _ in range(int(1.0 / T)):
        s = env.step(ctl.compute(s, Command(), T))
    p0 = env.com()[:2].copy()
    last, path, energy, fell = p0.copy(), 0.0, 0.0, False
    yaws, tilts, spine, vy, tau = [yaw_of(s.base_quat)], [], [], [], []
    for _ in range(int(secs / T)):
        s = env.step(ctl.compute(s, cmd, T))
        energy += env.mechanical_power() * T
        now = env.com()[:2]
        path += float(np.linalg.norm(now - last))
        last = now.copy()
        yaws.append(yaw_of(s.base_quat))
        tilts.append(math.degrees(s.tilt))
        spine.append(float(s.q[0]) if mode != "rigid" else 0.0)
        vy.append(float(s.base_lin_vel_b[1]))
        tau.append(np.abs(s.tau[:2]).copy() if mode != "rigid" else np.zeros(2))
        if env.fallen(s):
            fell = True
            break
    dur = len(tilts) * T
    mass = float(env.model.body_mass.sum())
    travelling = abs(cmd.vx) > 0 and path > 0.05
    return dict(
        law=job["name"],
        command=cmd_cfg["name"],
        seed=seed,
        fell=fell,
        cmd_vx=cmd.vx,
        cmd_yaw_rate=cmd.yaw_rate,
        yaw_rate=(np.unwrap(yaws)[-1] - yaws[0]) / dur,
        path_speed=path / dur,
        drift_m=float(np.linalg.norm(env.com()[:2] - p0)),
        tilt_rms_deg=float(np.sqrt(np.mean(np.square(tilts)))),
        tilt_max_deg=float(max(tilts)),
        lateral_speed_rms=float(np.sqrt(np.mean(np.square(vy)))),
        spine_yaw_mean_deg=math.degrees(float(np.mean(spine))),
        cost_of_transport=energy / (mass * 9.81 * path) if travelling else float("nan"),
        power_W=energy / dur,
        energy_per_m=energy / path if travelling else float("nan"),
        mass_kg=mass,
        spine_torque_rms=float(np.sqrt(np.mean(np.square(tau), axis=0)).max()),  # worse axis
        spine_torque_peak=float(np.max(tau)),
    )


def summarise(rows: list[dict], laws: dict, commands: list[dict]) -> dict:
    out = {}
    for law in laws:
        out[law] = {}
        for c in commands:
            sub = [r for r in rows if r["law"] == law and r["command"] == c["name"]]
            m = lambda k: float(np.nanmean([r[k] for r in sub]))  # noqa: E731, B023
            out[law][c["name"]] = dict(
                runs=len(sub),
                falls=sum(r["fell"] for r in sub),
                yaw_rate=m("yaw_rate"),
                path_speed=m("path_speed"),
                drift_m=m("drift_m"),
                tilt_rms_deg=m("tilt_rms_deg"),
                lateral_speed_rms=m("lateral_speed_rms"),
                spine_yaw_mean_deg=m("spine_yaw_mean_deg"),
                cost_of_transport=m("cost_of_transport") if c.get("vx") else float("nan"),
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--stage", default="diagnose", help="section of the config to run")
    args = ap.parse_args()
    cfg = load_yaml(CONFIG)
    st = cfg[args.stage]
    seeds = range(st["seeds"]["start"], st["seeds"]["start"] + st["seeds"]["count"])
    assert min(seeds) >= 1000, "tuning must not touch evaluation seeds"
    run = REPO_ROOT / "results" / "turning_fix" / f"{args.stage}-{time.strftime('%Y%m%d-%H%M%S')}"
    start_run(f"turning_fix_{args.stage}", 0, {"turning_fix": CONFIG}, run)
    jobs = [
        dict(name=n, law=law, command=c, seed=s, secs=st["seconds"])
        for n, law in st["laws"].items()
        for c in st["commands"]
        for s in seeds
    ]
    t0 = time.time()
    with Pool(args.processes) as pool:
        rows = pool.map(run_one, jobs, chunksize=2)
    with open(run / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows, st["laws"], st["commands"])
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(rows)} runs in {time.time() - t0:.0f} s -> {run}")
    for c in st["commands"]:
        print(f"\n{c['name']}")
        print(f"  {'law':<34}falls  yaw_rate  speed   drift   tilt   v_lat   spine°   CoT")
        for law in st["laws"]:
            r = summary[law][c["name"]]
            print(
                f"  {law:<34}{r['falls']}/{r['runs']}   {r['yaw_rate']:+.3f}   "
                f"{r['path_speed']:.3f}  "
                f"{r['drift_m']:.3f}  {r['tilt_rms_deg']:5.2f}  {r['lateral_speed_rms']:.3f}  "
                f"{r['spine_yaw_mean_deg']:+6.1f}  {r['cost_of_transport']:.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
