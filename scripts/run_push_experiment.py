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


def build_specs(cfg: dict) -> list[TrialSpec]:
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


def analyze(run: Path, cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(run / "trials.csv") as fh:
        rows = list(csv.DictReader(fh))
    conds, states, dirs = cfg["conditions"], cfg["states"], cfg["directions"]
    table = pa.success_table(rows)
    crit = pa.critical_impulses(rows)

    # ---- figure 1: success vs impulse, one panel per state x direction ----------
    fig, axes = plt.subplots(len(states), len(dirs), figsize=(13, 6.2), sharex=True, sharey=True)
    for i, st in enumerate(states):
        for k, d in enumerate(dirs):
            ax = axes[i, k]
            for c in conds:
                xs = sorted({float(r["impulse"]) for r in rows})
                p = [table[(c, st, d, x)][0] / table[(c, st, d, x)][1] for x in xs]
                ax.plot(xs, p, color=COLORS[c], marker=MARKERS[c], ms=6, lw=2, label=LABELS[c])
            ax.set_title(f"{st} · push {d}", fontsize=10, color="#333333")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(color="#e6e6e6", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if i == len(states) - 1:
                ax.set_xlabel("push impulse (N·s)")
            if k == 0:
                ax.set_ylabel("recovery success rate")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(
        "Push recovery by spine condition — MuJoCo, scripted control, "
        f"{cfg['n_seeds'] * len(cfg['durations'])} trials per point",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "results" / "figures" / "m7_push_success.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: critical impulse with bootstrap CIs ------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    groups = [(st, d) for st in states for d in dirs]
    width = 0.26
    for ci, c in enumerate(conds):
        xs, ys, lo, hi = [], [], [], []
        for gi, (st, d) in enumerate(groups):
            j, a, b = crit[(c, st, d)]
            if np.isfinite(j):
                xs.append(gi + (ci - 1) * width)
                ys.append(j)
                lo.append(j - a if np.isfinite(a) else 0)
                hi.append(b - j if np.isfinite(b) else 0)
        ax.errorbar(
            xs,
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
    ax.set_title(
        "Impulse at 50 % recovery (logistic fit, 95 % bootstrap CI). Missing marker = "
        "no failures up to 4 N·s",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "results" / "figures" / "m7_critical_impulse.png", dpi=150)
    plt.close(fig)

    # ---- report ---------------------------------------------------------------
    def fmt_j(t):
        j, a, b = t
        if j == float("inf"):
            return "> 4.0 (no failures)"
        return f"{j:.2f} [{a:.2f}, {b:.2f}]" if np.isfinite(j) else "n/a"

    lines = [
        "# Milestone 7 — Push recovery across spine conditions (Experiments 1–2)",
        "",
        f"*Generated by `scripts/run_push_experiment.py`. Raw trials, manifest and summary in "
        f"`results/push/{run.name}/`. Backend: MuJoCo; **scripted control only** (no learning). "
        f"{len(rows)} trials: {len(conds)} conditions × {len(states)} states × {len(dirs)} "
        f"directions × {len(cfg['impulses'])} impulses × {len(cfg['durations'])} durations × "
        f"{cfg['n_seeds']} evaluation seeds. Gains fixed beforehand on separate tuning seeds.*",
        "",
        "![success](../figures/m7_push_success.png)",
        "",
        "![critical impulse](../figures/m7_critical_impulse.png)",
        "",
        "## Critical impulse J50 (N·s), 95 % bootstrap CI",
        "",
        "| State | Direction | " + " | ".join(LABELS[c] for c in conds) + " |",
        "|---|---|" + "---|" * len(conds),
    ]
    for st, d in itertools.product(states, dirs):
        lines.append(f"| {st} | {d} | " + " | ".join(fmt_j(crit[(c, st, d)]) for c in conds) + " |")

    lines += [
        "",
        "## Paired differences in success rate (matched disturbances)",
        "",
        "Positive = first condition recovers more often. 95 % paired-bootstrap CI.",
        "",
        "| Comparison | Subset | Difference | 95 % CI | Matched units |",
        "|---|---|---|---|---|",
    ]
    comparisons = [
        ("active", "locked", "H1: using the spine"),
        ("locked", "rigid", "H2: having the joint"),
    ]
    summary = {"critical_impulse": {"|".join(k): v for k, v in crit.items()}, "paired": {}}
    for a, b, label in comparisons:
        for subset in (
            [{}] + [{"state": s} for s in states] + [{"direction": "left"}, {"direction": "right"}]
        ):
            diff, lo, hi, n = pa.paired_success_difference(rows, a, b, **subset)
            name = ", ".join(f"{k}={v}" for k, v in subset.items()) or "all"
            lines.append(
                f"| {label} ({a} − {b}) | {name} | {diff * 100:+.1f} pp | "
                f"[{lo * 100:+.1f}, {hi * 100:+.1f}] | {n} |"
            )
            summary["paired"][f"{a}-{b}|{name}"] = [diff, lo, hi, n]

    lines += [
        "",
        "## Recovery time and peak response on successful trials",
        "",
        "| State | Condition | Recovery time (s) | Max body rate (rad/s) | Max CoM deviation (mm) "
        "| Energy (J) |",
        "|---|---|---|---|---|---|",
    ]
    for st, c in itertools.product(states, conds):
        ok = [
            r for r in rows if r["condition"] == c and r["state"] == st and r["success"] == "True"
        ]
        rt = pa.mean_ci([float(r["recovery_time"]) for r in ok if r["recovery_time"]])
        wr = pa.mean_ci([float(r["max_ang_vel"]) for r in ok])
        dp = pa.mean_ci([float(r["max_displacement"]) * 1000 for r in ok])
        en = pa.mean_ci([float(r["energy"]) for r in ok])
        lines.append(
            f"| {st} | {c} | {rt[0]:.2f} [{rt[1]:.2f}, {rt[2]:.2f}] | "
            f"{wr[0]:.2f} [{wr[1]:.2f}, {wr[2]:.2f}] | {dp[0]:.0f} [{dp[1]:.0f}, {dp[2]:.0f}] | "
            f"{en[0]:.2f} [{en[1]:.2f}, {en[2]:.2f}] |"
        )

    lines += [
        "",
        "## Success rate by impulse (all durations pooled; Wilson 95 % CI)",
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
    print("\n".join(lines[:40]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--analyze", type=Path, help="re-analyse an existing run directory")
    args = ap.parse_args()
    cfg = load_yaml(CFG)
    if args.analyze:
        analyze(args.analyze, cfg)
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
    specs = build_specs(cfg)
    print(f"running {len(specs)} trials on {args.processes} processes...", flush=True)
    t0 = time.time()
    rows = run_trials(specs, args.processes)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    with open(run / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    analyze(run, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
