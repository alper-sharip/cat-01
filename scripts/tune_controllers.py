"""Tune the scripted controllers on the TUNING seed set only (Milestones 5-6).

Stage 1: Raibert foot-placement gain for the shared leg controller (locked spine).
Stage 2: active-spine gains (k_lat, k_pitch_rate) with the stage-1 leg gain.

Selection rule (pre-registered): highest success rate; ties -> the smaller
magnitude gain (prefer the simpler controller). Writes results/tuning/<run>/.

    python scripts/tune_controllers.py --processes 2
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time

from cat01.config import REPO_ROOT, load_yaml
from cat01.mujoco_sim.push import TrialSpec, run_trials
from cat01.utils.reproducibility import start_run

CFG = REPO_ROOT / "experiments" / "disturbance_recovery" / "config.yaml"


def grid(cfg, condition, **gains):
    tc = cfg["tuning"]
    seeds = range(tc["seed_start"], tc["seed_start"] + tc["n_seeds"])
    return [
        TrialSpec(condition, st, d, j, dur, seed, observe=cfg["observe"], **gains)
        for st, d, j, dur, seed in itertools.product(
            tc["states"], tc["directions"], tc["impulses"], tc["durations"], seeds
        )
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()
    cfg = load_yaml(CFG)
    tc = cfg["tuning"]
    out = REPO_ROOT / "results" / "tuning" / time.strftime("%Y%m%d-%H%M%S")
    start_run(
        "tuning",
        tc["seed_start"],
        {
            "experiment": CFG,
            "locomotion": REPO_ROOT / "configs" / "locomotion.yaml",
            "simulation": REPO_ROOT / "configs" / "simulation.yaml",
        },
        out,
    )
    rows, summary = [], {"stage1": {}, "stage2": {}}

    for k in tc["raibert_gains"]:
        r = run_trials(grid(cfg, "locked", raibert_gain=k), args.processes)
        rows += [{**x, "stage": 1} for x in r]
        summary["stage1"][k] = sum(x["success"] for x in r) / len(r)
        print(f"stage 1  raibert={k:<5} success={summary['stage1'][k]:.3f}", flush=True)
    best_k = max(tc["raibert_gains"], key=lambda k: (summary["stage1"][k], -abs(k)))

    for kl, kp in itertools.product(tc["k_lat"], tc["k_pitch_rate"]):
        r = run_trials(
            grid(cfg, "active", raibert_gain=best_k, k_lat=kl, k_pitch_rate=kp), args.processes
        )
        rows += [{**x, "stage": 2} for x in r]
        summary["stage2"][f"{kl},{kp}"] = sum(x["success"] for x in r) / len(r)
        print(
            f"stage 2  k_lat={kl:<5} k_pitch_rate={kp:<5} "
            f"success={summary['stage2'][f'{kl},{kp}']:.3f}",
            flush=True,
        )
    best = max(
        summary["stage2"],
        key=lambda key: (summary["stage2"][key], -sum(abs(float(v)) for v in key.split(","))),
    )
    kl, kp = (float(v) for v in best.split(","))
    summary["selected"] = {"raibert_gain": best_k, "k_lat": kl, "k_pitch_rate": kp}

    with open(out / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("selected:", summary["selected"], "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
