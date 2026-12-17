"""Spine actuator sweep: the M7 push experiment, once per spine hardware variant.

Variants: experiments/spine_actuators/config.yaml. Push grid and evaluation seeds:
experiments/disturbance_recovery/config.yaml (identical to M7, so trials are paired
across variants). Also runs a short locomotion check per variant.

    python scripts/run_actuator_sweep.py --processes 2          # ~45 min on 2 cores
    python scripts/run_actuator_sweep.py --analyze results/actuator_sweep/<run>
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.evaluation import push_analysis as pa
from cat01.evaluation.metrics import wilson_interval
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import Cat01MujocoEnv
from cat01.mujoco_sim.push import TrialSpec, run_trials
from cat01.spine.controllers import ActiveSpineGains
from cat01.utils.reproducibility import start_run

SWEEP = REPO_ROOT / "experiments" / "spine_actuators" / "config.yaml"
PUSH = REPO_ROOT / "experiments" / "disturbance_recovery" / "config.yaml"
LOC = REPO_ROOT / "configs" / "locomotion.yaml"
MODE_COLOR = {"rigid": "#257de0", "locked": "#f47230", "active": "#00b894"}  # validated palette
MODE_MARK = {"rigid": "o", "locked": "s", "active": "^"}
CONDITION = {"rigid": "rigid", "locked": "locked", "active": "active"}
LEGACY_HELP = (
    "push the rigid body as before the 2026-12-17 fix (1.8 %% of the force on a rear shank); "
    "needed to reproduce the committed results of this experiment"
)


def push_specs(
    name: str,
    v: dict,
    grid: dict,
    mass_normalised: bool = False,
    legacy_rigid_push: bool = False,
    seeds: range | None = None,
) -> list[TrialSpec]:
    """`legacy_rigid_push` reproduces runs made before the rigid push fix (2026-12-17); a
    variant with `push_at_trunk: true` (the old diagnostic) always gets the fixed push."""
    loc = load_yaml(LOC)
    g = ActiveSpineGains.from_config()
    return [
        TrialSpec(
            CONDITION[v["mode"]],
            st,
            d,
            j,
            dur,
            seed,
            raibert_gain=loc["trot"]["raibert_gain"],
            k_lat=g.k_lat,
            k_pitch_rate=g.k_pitch_rate,
            k_turn=g.k_turn,
            observe=grid["observe"],
            spine_variant=None if v["mode"] == "rigid" else name,
            mass_normalised=mass_normalised,
            legacy_rigid_push=legacy_rigid_push and not v.get("push_at_trunk", False),
        )
        for st, d, j, dur, seed in itertools.product(
            grid["states"],
            grid["directions"],
            grid["impulses"],
            grid["durations"],
            seeds if seeds is not None else range(grid["n_seeds"]),
        )
    ]


def locomotion_check(name: str, v: dict, seeds=range(3), secs=8.0) -> list[dict]:
    loc = load_yaml(LOC)
    rows = []
    for label, cmd in [
        ("trot 0.25 m/s", Command(vx=0.25)),
        ("turn 0.8 rad/s", Command(yaw_rate=0.8)),
        ("trot 0.15 + turn 0.5", Command(vx=0.15, yaw_rate=0.5)),
    ]:
        for seed in seeds:
            env = Cat01MujocoEnv(CONDITION[v["mode"]])
            env.use_spine_variant(v)
            env.model.geom_friction[:, 0] = float(np.random.default_rng(seed).uniform(0.6, 1.0))
            ctl = ScriptedController(env.spec, CONDITION[v["mode"]], loc)
            s, T = env.reset(), env.control_dt
            for _ in range(50):
                s = env.step(ctl.compute(s, Command(), T))
            reflex = env.spine_actuators[0] if env._sensing else None
            trig0, stiff0 = (reflex.triggers, reflex.stiff_time) if reflex else (0, 0.0)
            last, path, energy, spine_e, tilts, yaws = (
                env.com()[:2].copy(),
                0.0,
                0.0,
                0.0,
                [],
                [],
            )
            fell = False
            for _ in range(int(secs / T)):
                s = env.step(ctl.compute(s, cmd, T))
                energy += env.mechanical_power() * T
                spine_e += float(np.sum(np.abs(s.tau[:2] * s.qd[:2]))) * T
                now = env.com()[:2]
                path += float(np.linalg.norm(now - last))
                last = now.copy()
                tilts.append(math.degrees(s.tilt))
                w, x, y, z = s.base_quat
                yaws.append(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
                if env.fallen(s):
                    fell = True
                    break
            mass = float(env.model.body_mass.sum())
            rows.append(
                dict(
                    variant=name,
                    command=label,
                    seed=seed,
                    fell=fell,
                    path_speed=path / secs,
                    yaw_rate=(np.unwrap(yaws)[-1] - yaws[0]) / secs,
                    tilt_rms_deg=float(np.sqrt(np.mean(np.square(tilts)))),
                    cost_of_transport=energy / (mass * 9.81 * path)
                    if cmd.vx and path > 0.05
                    else float("nan"),
                    spine_energy_J=spine_e,
                    # reflex spine only: triggers with no push are false triggers
                    spine_triggers=(reflex.triggers - trig0) if reflex else 0,
                    spine_stiff_s=(reflex.stiff_time - stiff0) if reflex else 0.0,
                )
            )
    return rows


def write_csv(path: Path, rows: list[dict], append: bool = False) -> None:
    exists = path.exists() and append
    fields = list(rows[0])
    if exists:  # keep the columns the file already has (older runs have fewer)
        with open(path, newline="") as fh:
            fields = next(csv.reader(fh))
    with open(path, "a" if append else "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
        if not exists:
            w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """Rows of a CSV; falls back to ``<name>.gz`` (how large raw trial files are committed)."""
    gz = path.with_name(path.name + ".gz")
    if not path.exists() and gz.exists():
        with gzip.open(gz, "rt", newline="") as fh:
            return list(csv.DictReader(fh))
    with open(path) as fh:
        return list(csv.DictReader(fh))


def paired(rows: list[dict], a: str, b: str, **f) -> tuple[float, float, float, int]:
    """Survival of variant ``a`` minus ``b`` on matched pushes: (diff, lo, hi, n)."""
    sub = [  # copies: the pairing helper keys on 'condition', the caller's rows stay as read
        {**r, "condition": r["variant"]}
        for r in rows
        if r["variant"] in (a, b) and all(str(r[k]) == str(v) for k, v in f.items())
    ]
    return pa.paired_success_difference(sub, a, b, n_boot=1000)


def summarise(rows: list[dict], loco: list[dict], sweep: dict) -> list[dict]:
    """One row per variant present in ``rows``: survival, paired differences, locomotion."""
    names = [n for n in sweep if any(r["variant"] == n for r in rows)]
    by = {n: [r for r in rows if r["variant"] == n] for n in names}
    table = []
    for n in names:
        surv = [r["fell"] == "False" for r in by[n]]
        k = sum(surv)
        lo, hi = wilson_interval(k, len(surv))
        lat = [
            r["fell"] == "False"
            for r in by[n]
            if r["state"] == "stand" and r["direction"] in ("left", "right")
        ]
        fa = [
            r["fell"] == "False"
            for r in by[n]
            if r["state"] == "stand" and r["direction"] in ("forward", "backward")
        ]
        tr = [r["fell"] == "False" for r in by[n] if r["state"] == "trot"]
        vr = paired(rows, n, "rigid") if n != "rigid" else (0.0, 0.0, 0.0, 0)
        vs = paired(rows, n, "servo_locked") if n != "servo_locked" else (0.0, 0.0, 0.0, 0)
        lm = [r for r in loco if r["variant"] == n]

        def lmean(cmd, key, lm=lm):
            v = [float(r[key]) for r in lm if r["command"] == cmd and np.isfinite(float(r[key]))]
            return float(np.mean(v)) if v else float("nan")

        table.append(
            dict(
                variant=n,
                label=sweep[n]["label"],
                mode=sweep[n]["mode"],
                n=len(surv),
                survival=k / len(surv),
                ci=(lo, hi),
                stand_lateral=np.mean(lat),
                stand_foreaft=np.mean(fa),
                trot=np.mean(tr),
                vs_rigid=vr,
                vs_servo=vs,
                loco_falls=sum(r["fell"] == "True" for r in lm),
                trot_tilt=lmean("trot 0.25 m/s", "tilt_rms_deg"),
                trot_cot=lmean("trot 0.25 m/s", "cost_of_transport"),
                turn_rate=lmean("turn 0.8 rad/s", "yaw_rate"),
                turn_tilt=lmean("turn 0.8 rad/s", "tilt_rms_deg"),
                spine_energy=lmean("trot 0.25 m/s", "spine_energy_J"),
            )
        )
    return table


def pct(x: float) -> str:
    return f"{x * 100:.1f} %"


def pp(t: tuple) -> str:
    """Paired difference in percentage points with its CI."""
    return f"{t[0] * 100:+.1f} [{t[1] * 100:+.1f}, {t[2] * 100:+.1f}]"


def survival_table(table: list[dict]) -> list[str]:
    lines = [
        "| Spine hardware | Mode | Survival [95 % CI] | vs rigid (pp) | vs bus servo kp 8 (pp) "
        "| Stand sideways | Stand front/back | Trotting |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(table, key=lambda r: -r["survival"]):
        lines.append(
            f"| {r['label']} | {r['mode']} | {pct(r['survival'])} [{r['ci'][0] * 100:.1f}, "
            f"{r['ci'][1] * 100:.1f}] | {pp(r['vs_rigid']) if r['variant'] != 'rigid' else '—'} | "
            f"{pp(r['vs_servo']) if r['variant'] != 'servo_locked' else '—'} | "
            f"{pct(r['stand_lateral'])} | {pct(r['stand_foreaft'])} | {pct(r['trot'])} |"
        )
    return lines


def locomotion_table(table: list[dict]) -> list[str]:
    lines = [
        "| Spine hardware | Mode | Falls | Trot 0.25 m/s tilt RMS | Cost of transport "
        "| Turn rate (cmd 0.8) | Turning tilt RMS | Spine energy, trot (J) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in table:
        lines.append(
            f"| {r['label']} | {r['mode']} | {r['loco_falls']}/9 | {r['trot_tilt']:.2f}° | "
            f"{r['trot_cot']:.2f} | {r['turn_rate']:.2f} rad/s | {r['turn_tilt']:.2f}° | "
            f"{r['spine_energy']:.2f} |"
        )
    return lines


def run_variants(
    run: Path,
    sweep: dict,
    grid: dict,
    processes: int,
    mass_normalised: bool = False,
    append: bool = False,
    legacy_rigid_push: bool = False,
) -> None:
    """Push grid + locomotion check for each variant, appended to the run's CSVs."""
    for i, (name, v) in enumerate(sweep.items()):
        t0 = time.time()
        specs = push_specs(name, v, grid, mass_normalised, legacy_rigid_push)
        rows = [{"variant": name, **r} for r in run_trials(specs, processes)]
        write_csv(run / "trials.csv", rows, append=append or i > 0)
        write_csv(run / "locomotion.csv", locomotion_check(name, v), append=append or i > 0)
        surv = np.mean([not r["fell"] for r in rows])
        print(
            f"[{i + 1}/{len(sweep)}] {name:<20} survival {surv:.3f}  ({time.time() - t0:.0f} s)",
            flush=True,
        )


def analyze(run: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_yaml(SWEEP)
    sweep = {**cfg["variants"], **cfg.get("ablation_variants", {})}
    rows, loco = read_csv(run / "trials.csv"), read_csv(run / "locomotion.csv")
    table = summarise(rows, loco, sweep)
    names = [r["variant"] for r in table]
    summary = {r["variant"]: r for r in table}

    # ---- figure: survival difference vs rigid, paired 95 % CI -----------------
    fig, ax = plt.subplots(figsize=(10, 0.48 * len(names) + 1.4))
    order = sorted([r for r in table if r["variant"] != "rigid"], key=lambda r: r["vs_rigid"][0])
    for i, r in enumerate(order):
        d, lo, hi, _ = r["vs_rigid"]
        ax.errorbar(
            d * 100,
            i,
            xerr=[[(d - lo) * 100], [(hi - d) * 100]],
            fmt=MODE_MARK[r["mode"]],
            color=MODE_COLOR[r["mode"]],
            ms=8,
            capsize=3,
            lw=1.6,
            mew=2,
            mfc="white"
            if sweep[r["variant"]].get("extra_mass_per_motor")
            else MODE_COLOR[r["mode"]],
        )
    ax.axvline(0, color=MODE_COLOR["rigid"], lw=1.5)
    ax.text(
        0.15, len(order) - 0.4, "rigid body", color=MODE_COLOR["rigid"], fontsize=9, va="center"
    )
    ax.set_yticks(range(len(order)), [r["label"] for r in order], fontsize=9)
    ax.set_xlabel("survival vs rigid body on identical pushes (percentage points, 95 % paired CI)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D(
                [], [], color=MODE_COLOR[m], marker=MODE_MARK[m], ls="", ms=8, label=f"spine {m}"
            )
            for m in ("locked", "active")
        ]
        + [
            Line2D(
                [],
                [],
                color="#555",
                marker="o",
                mfc="white",
                mew=2,
                ls="",
                ms=8,
                label="hollow: carries +50 g of motor mass",
            )
        ],
        frameon=False,
        fontsize=9,
        loc="lower right",
    )
    ax.set_title(
        "Push survival by spine hardware, relative to a rigid body\n"
        f"MuJoCo, scripted control, {table[0]['n']} identical pushes per variant",
        fontsize=10,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "results" / "figures" / "actuator_sweep_survival.png", dpi=150)
    plt.close(fig)

    lines = [
        "# Spine actuator sweep (MuJoCo, scripted control)",
        "",
        f"*Generated by `scripts/run_actuator_sweep.py`; raw trials and manifest in "
        f"`results/actuator_sweep/{run.name}/`. Variants and every estimated parameter: "
        "`experiments/spine_actuators/config.yaml` (written before the run). Same "
        f"{table[0]['n']} pushes per variant as Milestone 7 (same seeds), so differences are "
        "paired. Legs are identical in every variant. Outcome: did not fall. Rows starting "
        "'Ablation' are post-hoc (added after seeing the sweep). Interpretation: "
        "`docs/experiments.md`, section 'Spine actuator sweep'.*",
        "",
        "**Read this first:** pushes are fixed impulses, so extra mass alone lowers the velocity "
        "a push causes. Variants that carry motor mass (XM430-class and the '+ 25 g' ablation) "
        "are not mass-matched with the rest: compare motors at equal mass.",
        "",
        "![actuator sweep](../figures/actuator_sweep_survival.png)",
        "",
        "## Push survival",
        "",
        *survival_table(table),
        "",
        "## Walking and turning (3 seeds × 8 s each; no pushes)",
        "",
        *locomotion_table(table),
    ]
    (REPO_ROOT / "results" / "reports" / "actuator_sweep.md").write_text("\n".join(lines) + "\n")
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument(
        "--ablation", type=Path, help="append the post-hoc ablation variants to this run"
    )
    ap.add_argument("--legacy-rigid-push", action="store_true", help=LEGACY_HELP)
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
        return 0
    grid = load_yaml(PUSH)
    if args.ablation:
        run = args.ablation
        with open(run / "trials.csv") as fh:
            done = {r["variant"] for r in csv.DictReader(fh)}
        sweep = {k: v for k, v in load_yaml(SWEEP)["ablation_variants"].items() if k not in done}
        start_run(
            "actuator_sweep_ablation", 0, {"sweep": SWEEP, "push_grid": PUSH}, run / "ablation"
        )
        run_variants(
            run, sweep, grid, args.processes, append=True, legacy_rigid_push=args.legacy_rigid_push
        )
        analyze(run)
        return 0
    sweep = load_yaml(SWEEP)["variants"]
    run = REPO_ROOT / "results" / "actuator_sweep" / time.strftime("%Y%m%d-%H%M%S")
    start_run(
        "actuator_sweep",
        0,
        {
            "sweep": SWEEP,
            "push_grid": PUSH,
            "locomotion": LOC,
            "simulation": REPO_ROOT / "configs" / "simulation.yaml",
        },
        run,
    )
    run_variants(run, sweep, grid, args.processes, legacy_rigid_push=args.legacy_rigid_push)
    analyze(run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
