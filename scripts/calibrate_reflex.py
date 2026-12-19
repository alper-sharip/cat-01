"""Calibrate the reflex spine's trigger on TUNING seeds only (seeds >= 1000).

Rule (pre-registered in experiments/spine_fixes/config.yaml -> reflex_calibration):

1. Record three candidate signals (spine joint speed, roll/pitch gyro rate, horizontal
   acceleration) during undisturbed standing, trotting and turning, on the soft and the
   stiff spine, locked and active.
2. Record the same signals during the tuning-grid pushes on the soft spine.
3. Per signal: threshold = 1.5 x largest undisturbed value; separation = 10th percentile of
   the push peaks / largest undisturbed value. Choose the signal with the largest separation.
4. Write the choice to experiments/spine_fixes/reflex_calibration.yaml, then check the real
   ReflexServo with it: false triggers when undisturbed, fraction of pushes detected.

    python scripts/calibrate_reflex.py --processes 2     # -> results/reflex_calibration/<run>/
    python scripts/calibrate_reflex.py --amended         # amendment 1: five candidate signals,
                                                         # -> reflex_calibration_amended.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from run_actuator_sweep import CONDITION, LOC, PUSH, write_csv

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.control.spine_variants import (
    FIXES_CONFIG,
    REFLEX_CALIBRATION,
    REFLEX_CALIBRATION_AMENDED,
    load_spine_variants,
)
from cat01.locomotion.gait import Command
from cat01.mujoco_sim import push
from cat01.mujoco_sim.env import SIGNALS, Cat01MujocoEnv
from cat01.mujoco_sim.push import TrialSpec, run_trial, run_trials
from cat01.spine.controllers import ActiveSpineGains
from cat01.utils.reproducibility import start_run


def undisturbed(args) -> dict:
    """One undisturbed run: per-signal maximum after the excluded settle, plus reflex stats."""
    name, cmd, seed, settle, secs = args
    v = load_spine_variants()[name]
    mode = CONDITION[v["mode"]]
    env = Cat01MujocoEnv(mode, legacy_spine_gains=True)
    env.use_spine_variant(v)
    env.model.geom_friction[:, 0] = float(np.random.default_rng(seed).uniform(0.6, 1.0))
    ctl = ScriptedController(env.spec, mode, load_yaml(LOC))
    s, T = env.reset(), env.control_dt
    # Log from the reset so the acceleration windows are already full when the excluded
    # settle ends, exactly as a reflex servo (which senses from t = 0) would see them.
    # (The first calibration run started the log after the settle; the half-filled window
    # then turned the first gait step into a spurious acceleration spike.)
    env.signal_log = []
    for _ in range(int(round(settle / T))):
        s = env.step(ctl.compute(s, Command(), T))
    reflex = env.spine_actuators[0] if env._sensing else None
    trig0, stiff0 = (reflex.triggers, reflex.stiff_time) if reflex else (0, 0.0)
    command, fell = Command(vx=cmd["vx"], yaw_rate=cmd["yaw_rate"]), False
    for _ in range(int(round(secs / T))):
        s = env.step(ctl.compute(s, command, T))
        if env.fallen(s):
            fell = True
            break
    log = np.array(env.signal_log)
    log = log[log[:, 0] >= settle - 1e-9]  # drop the excluded settle
    row = dict(spine=name, mode=v["mode"], command=cmd["label"], seed=seed, fell=fell)
    for i, sig in enumerate(SIGNALS):  # every signal the env computes, candidate or not
        k = int(np.argmax(log[:, i + 1]))
        row[f"max_{sig}"] = float(log[k, i + 1])
        row[f"t_max_{sig}"] = float(log[k, 0])
    row["finite"] = bool(np.isfinite(log).all())
    row["reflex_triggers"] = (reflex.triggers - trig0) if reflex else 0
    row["reflex_stiff_s"] = (reflex.stiff_time - stiff0) if reflex else 0.0
    return row


def push_window(args) -> dict:
    """One push on a soft spine: each signal's trace inside the detection window."""
    spec, after = args
    trace: dict = {}
    res = run_trial(spec, trace=trace)
    log, t0 = trace["log"], trace["t_push"]
    win = log[(log[:, 0] >= t0 - 1e-9) & (log[:, 0] <= trace["t_end"] + after + 1e-9)]
    return dict(spec=spec, fell=res.fell, t=win[:, 0] - t0, signals=win[:, 1:])


def push_specs(names, grid, seeds, impulses, durations, observe) -> list[TrialSpec]:
    loc, g, variants = load_yaml(LOC), ActiveSpineGains.from_config(), load_spine_variants()
    return [
        TrialSpec(
            CONDITION[variants[n]["mode"]],
            st,
            d,
            j,
            dur,
            seed,
            raibert_gain=loc["trot"]["raibert_gain"],
            k_lat=g.k_lat,
            k_pitch_rate=g.k_pitch_rate,
            k_turn=g.k_turn,
            observe=observe,
            spine_variant=n,
        )
        for n, st, d, j, dur, seed in itertools.product(
            names, grid["states"], grid["directions"], impulses, durations, seeds
        )
    ]


def round_sig(x: float, n: int = 4) -> float:
    return float(f"{x:.{n}g}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--amended", action="store_true", help="amendment 1: five candidate signals")
    args = ap.parse_args()
    cfg = load_yaml(FIXES_CONFIG)
    cal, grid = cfg["reflex_calibration"], load_yaml(PUSH)
    target, reflex_names = REFLEX_CALIBRATION, cfg["groups"]["fix3_reflex"]
    if args.amended:
        cal = {**cal, **cfg["reflex_calibration_amendment"]}
        target, reflex_names = REFLEX_CALIBRATION_AMENDED, cal["reflex_variants"]
    candidates = cal["signals"]
    assert set(candidates) <= set(SIGNALS)
    seeds = cal["seeds"]
    assert min(seeds) >= 1000 and min(cal["report_only"]["extended_seeds"]) >= 1000
    assert seeds == list(
        range(
            grid["tuning"]["seed_start"], grid["tuning"]["seed_start"] + grid["tuning"]["n_seeds"]
        )
    )
    out = REPO_ROOT / "results" / "reflex_calibration" / time.strftime("%Y%m%d-%H%M%S")
    start_run(
        "reflex_calibration_amended" if args.amended else "reflex_calibration",
        min(seeds),
        {
            "spine_fixes": FIXES_CONFIG,
            "push_grid": PUSH,
            "locomotion": LOC,
            "simulation": REPO_ROOT / "configs" / "simulation.yaml",
        },
        out,
        notes=f"tuning seeds only; writes {target.relative_to(REPO_ROOT)}",
    )
    und, after = cal["undisturbed"], cal["pushes"]["window_after_push_end_s"]
    factor = cal["threshold_factor"]

    with Pool(args.processes) as pool:
        # 1. undisturbed motion ------------------------------------------------------
        jobs = [
            (n, c, s, und["settle_excluded_s"], und["duration_s"])
            for n in und["spines"]
            for c in und["commands"]
            for s in seeds
        ]
        calm = pool.map(undisturbed, jobs, chunksize=2)
        write_csv(out / "undisturbed.csv", calm)
        if any(r["fell"] or not r["finite"] for r in calm):
            raise RuntimeError("an undisturbed calibration run fell or went non-finite")
        largest = {sig: max(r[f"max_{sig}"] for r in calm) for sig in candidates}
        threshold = {sig: round_sig(factor * largest[sig]) for sig in candidates}
        print("largest undisturbed:", largest, "\nthresholds:", threshold, flush=True)

        # 2. pushes on the soft spine: tuning grid (selection) + extended (report only) --
        tc = grid["tuning"]
        ext_seeds, obs = cal["report_only"]["extended_seeds"], grid["observe"]
        soft = cal["pushes"]["spines"]
        tuning = push_specs(soft, tc, seeds, tc["impulses"], tc["durations"], obs)
        extended = push_specs(soft, grid, ext_seeds, grid["impulses"], grid["durations"], obs)
        traces = pool.map(push_window, [(s, after) for s in tuning + extended], chunksize=8)
    rows = []
    for i, tr in enumerate(traces):
        sp = tr["spec"]
        row = dict(
            sample="tuning" if i < len(tuning) else "extended",
            spine=sp.spine_variant,
            state=sp.state,
            direction=sp.direction,
            impulse=sp.impulse,
            duration=sp.duration,
            seed=sp.seed,
            fell=tr["fell"],
        )
        for sig in candidates:
            x = tr["signals"][:, SIGNALS.index(sig)]
            over = np.nonzero(x > threshold[sig])[0]
            row[f"peak_{sig}"] = float(x.max())
            row[f"detected_{sig}"] = bool(len(over))
            row[f"latency_{sig}"] = float(tr["t"][over[0]]) if len(over) else float("nan")
        rows.append(row)
    write_csv(out / "pushes.csv", rows)

    # 3. the pre-registered choice ---------------------------------------------------
    tune = [r for r in rows if r["sample"] == "tuning"]
    per_signal = {}
    for sig in candidates:
        peaks = np.array([r[f"peak_{sig}"] for r in tune])
        lat = np.array([r[f"latency_{sig}"] for r in tune])
        ext = [r for r in rows if r["sample"] == "extended"]
        per_signal[sig] = dict(
            largest_undisturbed=largest[sig],
            threshold=threshold[sig],
            push_peak_p10=float(np.percentile(peaks, 10)),
            push_peak_min=float(peaks.min()),
            push_peak_median=float(np.median(peaks)),
            separation=float(np.percentile(peaks, 10) / largest[sig]),
            tuning_detected=int(sum(r[f"detected_{sig}"] for r in tune)),
            tuning_n=len(tune),
            tuning_median_latency_s=float(np.nanmedian(lat)) if np.isfinite(lat).any() else None,
            extended_detected=int(sum(r[f"detected_{sig}"] for r in ext)),
            extended_n=len(ext),
            extended_detected_by_impulse={
                str(j): [
                    int(sum(r[f"detected_{sig}"] for r in ext if r["impulse"] == j)),
                    sum(r["impulse"] == j for r in ext),
                ]
                for j in grid["impulses"]
            },
            undisturbed_max_by_command={
                c["label"]: max(r[f"max_{sig}"] for r in calm if r["command"] == c["label"])
                for c in und["commands"]
            },
        )
    best = max(cal["signals"], key=lambda sig: per_signal[sig]["separation"])  # ties: first
    chosen = dict(signal=best, threshold=threshold[best])
    target.write_text(
        "# Written by scripts/calibrate_reflex.py from tuning seeds only. Do not edit by hand.\n"
        "# Rule: experiments/spine_fixes/config.yaml -> reflex_calibration"
        f"{'_amendment' if args.amended else ''}. Run: {out.name}\n"
        f"signal: {best}\n"
        f"threshold: {threshold[best]}   # {factor} x largest undisturbed value "
        f"({largest[best]:.6g})\n"
        f"source_run: results/reflex_calibration/{out.name}\n"
    )
    push._VARIANTS = None  # reflex variants now resolve with the calibrated trigger
    print("chosen:", chosen, flush=True)

    # 4. check the real ReflexServo with the chosen trigger ---------------------------
    with Pool(args.processes) as pool:
        jobs = [
            (n, c, s, und["settle_excluded_s"], und["duration_s"])
            for n in reflex_names
            for c in und["commands"]
            for s in seeds
        ]
        check_calm = pool.map(undisturbed, jobs, chunksize=2)
    write_csv(out / "reflex_undisturbed.csv", check_calm)
    check_specs = push_specs(reflex_names, tc, seeds, tc["impulses"], tc["durations"], obs)
    n_tune = len(check_specs)
    check_specs += push_specs(
        reflex_names, grid, ext_seeds, grid["impulses"], grid["durations"], obs
    )
    check = run_trials(check_specs, args.processes)
    delay = cfg["variants"][reflex_names[0]]["actuator"]["delay"]
    for i, r in enumerate(check):
        r["sample"] = "tuning" if i < n_tune else "extended"
        lat = r["spine_trigger_latency"]
        # same window as step 2: the signal must cross by push end + `after`
        r["detected_in_window"] = bool(
            r["spine_stiff_at_push"]
            or (lat is not None and lat - delay <= r["duration"] + after + 1e-9)
        )
        r["detected_ever"] = bool(r["spine_stiff_at_push"] or r["spine_triggers_post"] > 0)
    write_csv(out / "reflex_pushes.csv", check)

    def frac(sample, key, **f):
        sel = [r for r in check if r["sample"] == sample and all(r[k] == v for k, v in f.items())]
        return [int(sum(r[key] for r in sel)), len(sel)]

    summary = dict(
        amended=bool(args.amended),
        candidates=candidates,
        reflex_variants=reflex_names,
        chosen=chosen,
        rule=dict(threshold_factor=factor, window_after_push_end_s=after, seeds=seeds),
        signals=per_signal,
        reflex_check=dict(
            undisturbed_runs=len(check_calm),
            undisturbed_falls=int(sum(r["fell"] for r in check_calm)),
            undisturbed_nonfinite=int(sum(not r["finite"] for r in check_calm)),
            false_triggers_total=int(sum(r["reflex_triggers"] for r in check_calm)),
            false_triggers_by_command={
                c["label"]: int(
                    sum(r["reflex_triggers"] for r in check_calm if r["command"] == c["label"])
                )
                for c in und["commands"]
            },
            pre_push_triggers_total=int(sum(r["spine_triggers_pre"] for r in check)),
            stiff_at_push_total=int(sum(r["spine_stiff_at_push"] for r in check)),
            tuning_detected_in_window=frac("tuning", "detected_in_window"),
            tuning_detected_ever=frac("tuning", "detected_ever"),
            extended_detected_in_window=frac("extended", "detected_in_window"),
            extended_detected_ever=frac("extended", "detected_ever"),
            extended_detected_in_window_by_impulse={
                str(j): frac("extended", "detected_in_window", impulse=j) for j in grid["impulses"]
            },
            median_time_to_stiff_s=float(
                np.median(
                    [
                        r["spine_trigger_latency"]
                        for r in check
                        if r["spine_trigger_latency"] is not None
                    ]
                )
            ),
            all_finite=bool(all(math.isfinite(r["max_displacement"]) for r in check)),
        ),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("->", out, "and", Path(target).relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
