"""Milestone 7: Experiments 1-2 — push recovery across spine conditions (MuJoCo).

Runs the pre-registered sweep in experiments/disturbance_recovery/config.yaml on
EVALUATION seeds (0..n_seeds-1), with the controller gains already fixed by
scripts/tune_controllers.py on separate tuning seeds. Then analyses it.

    python scripts/run_push_experiment.py --processes 2
    python scripts/run_push_experiment.py --analyze results/push/<run>   # re-analyse only
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np

from cat01.config import REPO_ROOT, load_yaml
from cat01.evaluation import push_analysis as pa
from cat01.mujoco_sim.push import TrialSpec, run_trials
from cat01.spine.controllers import ActiveSpineGains
from cat01.utils.reproducibility import start_run

CFG = REPO_ROOT / "experiments" / "disturbance_recovery" / "config.yaml"
COLORS = {"rigid": "#257de0", "locked": "#f47230", "active": "#00b894"}  # validated palette
MARKERS = {"rigid": "o", "locked": "s", "active": "^"}
LABELS = {"rigid": "A · rigid", "locked": "B · locked", "active": "C · active"}


def build_specs(cfg: dict, legacy_rigid_push: bool = False) -> list[TrialSpec]:
    loc = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
    g = ActiveSpineGains.from_config()
    return [
        TrialSpec(
            c,
            st,
            d,
            j,
            dur,
            seed,
            raibert_gain=loc["trot"]["raibert_gain"],
            k_lat=g.k_lat,
            k_pitch_rate=g.k_pitch_rate,
            k_turn=g.k_turn,
            observe=cfg["observe"],
            legacy_rigid_push=legacy_rigid_push,
        )
        for c, st, d, j, dur, seed in itertools.product(
            cfg["conditions"],
            cfg["states"],
            cfg["directions"],
            cfg["impulses"],
            cfg["durations"],
            range(cfg["n_seeds"]),
        )
    ]


def calibrate(run: Path, cfg: dict, processes: int) -> list[dict]:
    """Undisturbed control trials (impulse 0): every outcome measure must pass here.

    Added after the first M7 analysis showed the "recovered" criterion can never
    be met while trotting (see docs/experiments.md). A measure that fails on an
    undisturbed robot is not used for that state.
    """
    path = run / "calibration.csv"
    if not path.exists():
        base = build_specs({**cfg, "impulses": [0.0], "durations": [0.1], "directions": ["left"]})
        rows = run_trials(base, processes)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(path) as fh:
        return list(csv.DictReader(fh))


def analyze(run: Path, cfg: dict, processes: int = 2) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(run / "trials.csv") as fh:
        rows = list(csv.DictReader(fh))
    conds, states, dirs = cfg["conditions"], cfg["states"], cfg["directions"]

    calib = calibrate(run, cfg, processes)
    valid = {}
    calib_lines = [
        '| State | Undisturbed trials | Fell | Counted as "recovered" | "recovered" usable? |',
        "|---|---|---|---|---|",
    ]
    for st in states:
        sub = [r for r in calib if r["state"] == st]
        fell = sum(r["fell"] == "True" for r in sub)
        rec = sum(r["success"] == "True" for r in sub)
        valid[st] = rec >= 0.95 * len(sub)
        calib_lines.append(
            f"| {st} | {len(sub)} | {fell} | {rec} | "
            f"{'yes' if valid[st] else '**no** (criterion fails with no push)'} |"
        )

    table = pa.success_table(rows, kind="survived")
    crit = pa.critical_impulses(rows, kind="survived")

    # ---- figure 1: survival vs impulse, one panel per state x direction ---------
    fig, axes = plt.subplots(len(states), len(dirs), figsize=(13, 6.2), sharex=True, sharey=True)
    xs = sorted({float(r["impulse"]) for r in rows})
    for i, st in enumerate(states):
        for k, d in enumerate(dirs):
            ax = axes[i, k]
            for c in conds:
                p = [table[(c, st, d, x)][0] / table[(c, st, d, x)][1] for x in xs]
                ax.plot(xs, p, color=COLORS[c], marker=MARKERS[c], ms=6, lw=2, label=LABELS[c])
            ax.set_title(f"{st} · push {d}", fontsize=10, color="#333333")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(color="#e6e6e6", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if i == len(states) - 1:
                ax.set_xlabel("push impulse (N·s)")
            if k == 0:
                ax.set_ylabel("fraction that did not fall")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(
        "Push survival by spine condition: MuJoCo, scripted control, "
        f"{cfg['n_seeds'] * len(cfg['durations'])} trials per point",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "results" / "figures" / "m7_push_survival.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: critical impulse with bootstrap CIs ------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    groups = [(st, d) for st in states for d in dirs]
    width = 0.26
    for ci, c in enumerate(conds):
        px, ys, lo, hi = [], [], [], []
        for gi, (st, d) in enumerate(groups):
            j, a, b = crit[(c, st, d)]
            if np.isfinite(j):
                px.append(gi + (ci - 1) * width)
                ys.append(j)
                lo.append(max(j - a, 0) if np.isfinite(a) else 0)
                hi.append(max(b - j, 0) if np.isfinite(b) else 0)
        ax.errorbar(
            px,
            ys,
            yerr=[lo, hi],
            fmt=MARKERS[c],
            color=COLORS[c],
            ms=7,
            capsize=3,
            lw=1.5,
            label=LABELS[c],
        )
    ax.set_xticks(range(len(groups)), [f"{st}\n{d}" for st, d in groups], fontsize=9)
    ax.set_ylabel("critical impulse J50 (N·s)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Impulse at 50 % fall rate (logistic fit, 95 % bootstrap CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "results" / "figures" / "m7_critical_impulse.png", dpi=150)
    plt.close(fig)

    def fmt_j(t):
        j, a, b = t
        if j == float("inf"):
            return "> 4.0 (no falls)"
        return f"{j:.2f} [{a:.2f}, {b:.2f}]" if np.isfinite(j) else "n/a"

    lines = [
        "# Milestone 7: Push recovery across spine conditions (Experiments 1–2)",
        "",
        f"*Generated by `scripts/run_push_experiment.py`. Raw trials, calibration, manifest and "
        f"summary in `results/push/{run.name}/`. Backend: MuJoCo; **scripted control only** "
        f"(no learning). {len(rows)} trials: {len(conds)} conditions × {len(states)} states × "
        f"{len(dirs)} directions × {len(cfg['impulses'])} impulses × {len(cfg['durations'])} "
        f"durations × {cfg['n_seeds']} evaluation seeds. Gains fixed beforehand on separate "
        "tuning seeds.*",
        "",
        "**Primary outcome: survival (did not fall).** This is the pre-registered outcome "
        "(docs/research_questions.md: critical impulse at 50 % fall rate). The first version "
        'of this analysis used the stricter "recovered" outcome by mistake. The calibration '
        "below shows that outcome is invalid while trotting, so it is reported only for "
        "standing.",
        "",
        "## Calibration: undisturbed robots (impulse 0)",
        "",
        *calib_lines,
        "",
        "![survival](../figures/m7_push_survival.png)",
        "",
        "![critical impulse](../figures/m7_critical_impulse.png)",
        "",
        "## Critical impulse J50 (N·s) at 50 % fall rate, 95 % bootstrap CI",
        "",
        "| State | Direction | " + " | ".join(LABELS[c] for c in conds) + " |",
        "|---|---|" + "---|" * len(conds),
    ]
    for st, d in itertools.product(states, dirs):
        lines.append(f"| {st} | {d} | " + " | ".join(fmt_j(crit[(c, st, d)]) for c in conds) + " |")

    summary = {
        "critical_impulse_survival": {"|".join(k): v for k, v in crit.items()},
        "calibration_recovered_valid": valid,
        "paired": {},
    }
    comparisons = [
        ("active", "locked", "H1: using the spine"),
        ("locked", "rigid", "H2: having the joint"),
        ("active", "rigid", "active vs rigid"),
    ]
    subsets = [{}] + [{"state": s} for s in states] + [{"direction": d} for d in dirs]

    def paired_block(kind, filters_list):
        out = [
            "| Comparison | Subset | Difference | 95 % CI | Matched units |",
            "|---|---|---|---|---|",
        ]
        for a, b, label in comparisons:
            for subset in filters_list:
                diff, lo, hi, n = pa.paired_success_difference(rows, a, b, kind=kind, **subset)
                name = ", ".join(f"{k}={v}" for k, v in subset.items()) or "all"
                mark = " *" if (lo > 0 or hi < 0) else ""
                out.append(
                    f"| {label} ({a} − {b}) | {name} | {diff * 100:+.1f} pp{mark} | "
                    f"[{lo * 100:+.1f}, {hi * 100:+.1f}] | {n} |"
                )
                summary["paired"][f"{kind}|{a}-{b}|{name}"] = [diff, lo, hi, n]
        return out

    lines += [
        "",
        "## Paired differences in survival (primary)",
        "",
        "Positive = first condition falls less often on the same disturbances. "
        "95 % paired-bootstrap CI; * = CI excludes 0. Many subsets are shown with no "
        "multiple-comparison correction: trust the 'all' rows and consistent patterns, "
        "not a single starred subset.",
        "",
        *paired_block("survived", subsets),
    ]
    rec_states = [s for s in states if valid[s]]
    if rec_states:
        lines += [
            "",
            f'## Paired differences in "recovered" (secondary; valid for: {", ".join(rec_states)})',
            "",
            *paired_block(
                "recovered",
                [{"state": st} for st in rec_states]
                + [{"state": st, "direction": d} for st in rec_states for d in dirs],
            ),
        ]

    lines += [
        "",
        "## Response on trials that did not fall",
        "",
        "Recovery time uses the settling criterion, so it is shown only where that criterion "
        "is valid.",
        "",
        "| State | Condition | Recovery time (s) | Max body rate (rad/s) | Max CoM deviation (mm) "
        "| Energy (J) |",
        "|---|---|---|---|---|---|",
    ]
    for st, c in itertools.product(states, conds):
        ok = [r for r in rows if r["condition"] == c and r["state"] == st and r["fell"] == "False"]
        rt = pa.mean_ci([float(r["recovery_time"]) for r in ok if r["recovery_time"]])
        wr = pa.mean_ci([float(r["max_ang_vel"]) for r in ok])
        dp = pa.mean_ci([float(r["max_displacement"]) * 1000 for r in ok])
        en = pa.mean_ci([float(r["energy"]) for r in ok])
        rt_txt = f"{rt[0]:.2f} [{rt[1]:.2f}, {rt[2]:.2f}]" if valid[st] else "n/a (invalid)"
        lines.append(
            f"| {st} | {c} | {rt_txt} | {wr[0]:.2f} [{wr[1]:.2f}, {wr[2]:.2f}] | "
            f"{dp[0]:.0f} [{dp[1]:.0f}, {dp[2]:.0f}] | {en[0]:.2f} [{en[1]:.2f}, {en[2]:.2f}] |"
        )

    lines += [
        "",
        "## Survival by impulse (all durations pooled; Wilson 95 % CI)",
        "",
        "| State | Direction | Impulse | " + " | ".join(LABELS[c] for c in conds) + " |",
        "|---|---|---|" + "---|" * len(conds),
    ]
    for st, d, j in itertools.product(states, dirs, cfg["impulses"]):
        cells = []
        for c in conds:
            k, n, lo, hi = table[(c, st, d, float(j))]
            cells.append(f"{k}/{n} [{lo:.2f}, {hi:.2f}]")
        lines.append(f"| {st} | {d} | {j} | " + " | ".join(cells) + " |")
    (REPO_ROOT / "results" / "reports" / "m7_push_recovery.md").write_text("\n".join(lines) + "\n")
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(lines[:75]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--analyze", type=Path, help="re-analyse an existing run directory")
    ap.add_argument(
        "--legacy-rigid-push",
        action="store_true",
        help="push the rigid body as before the 2026-12-17 fix; reproduces the M7 report",
    )
    args = ap.parse_args()
    cfg = load_yaml(CFG)
    if args.analyze:
        analyze(args.analyze, cfg, args.processes)
        return 0
    run = REPO_ROOT / "results" / "push" / time.strftime("%Y%m%d-%H%M%S")
    start_run(
        "m7_push",
        0,
        {
            "experiment": CFG,
            "locomotion": REPO_ROOT / "configs" / "locomotion.yaml",
            "spine": REPO_ROOT / "configs" / "spine_conditions.yaml",
            "simulation": REPO_ROOT / "configs" / "simulation.yaml",
        },
        run,
    )
    specs = build_specs(cfg, args.legacy_rigid_push)
    print(f"running {len(specs)} trials on {args.processes} processes...", flush=True)
    t0 = time.time()
    rows = run_trials(specs, args.processes)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    with open(run / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    analyze(run, cfg, args.processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
