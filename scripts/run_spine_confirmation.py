"""Spine confirmation run: one pre-registered test, on fresh seeds, with the rigid push fixed.

Everything that decides the outcome is in experiments/spine_confirmation/config.yaml, which
was committed before any trial on these seeds was run.

    python scripts/verify_rigid_push_fix.py                 # gate (once)
    python scripts/run_spine_confirmation.py --processes 2  # ~60 min on 2 cores
    python scripts/run_spine_confirmation.py --analyze results/spine_confirmation/<run>
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from pathlib import Path

import numpy as np
import run_actuator_sweep as sweep_lib
from scipy.stats import binomtest

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.spine_variants import load_spine_variants
from cat01.evaluation.metrics import bootstrap_ci, wilson_interval
from cat01.mujoco_sim.push import run_trials
from cat01.utils.reproducibility import start_run

CONFIG = REPO_ROOT / "experiments" / "spine_confirmation" / "config.yaml"
GATE = REPO_ROOT / "results" / "rigid_push_fix" / "verification.json"
REPORT = REPO_ROOT / "results" / "reports" / "spine_confirmation.md"
FIGURE = REPO_ROOT / "results" / "figures" / "spine_confirmation.png"
# Earlier runs on seeds 0-9 (they chose the hypothesis; shown for comparison, never pooled
# into the test). The stored `rigid_trunk_push` is the fixed rigid body on those seeds.
PRIOR_FIXES = REPO_ROOT / "results" / "spine_fixes" / "20261217-020425"
PRIOR_SWEEP = REPO_ROOT / "results" / "actuator_sweep" / "20261216-201239"
UNIT = ("state", "direction", "impulse", "duration", "seed")
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e6e6e6"


def seed_range(cfg: dict) -> range:
    return range(cfg["seeds"]["start"], cfg["seeds"]["start"] + cfg["seeds"]["count"])


def survived(rows: list[dict], variant: str) -> dict[tuple, bool]:
    return {
        tuple(r[k] for k in UNIT): r["fell"] == "False" for r in rows if r["variant"] == variant
    }


def compare(sa: dict, sb: dict, n_boot: int) -> dict:
    """Paired survival difference a - b (fractions) with the pre-registered CI and the
    sensitivity checks."""
    keys = sorted(set(sa) & set(sb))
    a = np.array([sa[k] for k in keys], dtype=float)
    b = np.array([sb[k] for k in keys], dtype=float)
    d = a - b
    lo, hi = bootstrap_ci(d, np.mean, n_boot)
    seeds = np.array([k[-1] for k in keys])
    per_seed = np.array([d[seeds == s].mean() for s in sorted(set(seeds), key=int)])
    c_lo, c_hi = bootstrap_ci(per_seed, np.mean, n_boot)  # every seed has the same pushes
    a_only, b_only = int(np.sum(d > 0)), int(np.sum(d < 0))
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return dict(
        n=len(keys),
        diff=float(d.mean()),
        ci=[lo, hi],
        seed_cluster_ci=[c_lo, c_hi],
        a_survived_b_fell=a_only,
        b_survived_a_fell=b_only,
        mcnemar_p=float(p),
        seeds_a_ahead=int(np.sum(per_seed > 0)),
        seeds_b_ahead=int(np.sum(per_seed < 0)),
        seeds=len(per_seed),
    )


def verdict(kind: str, c: dict, margin: float) -> str:
    lo, hi = c["ci"]
    if kind == "primary":
        if lo > 0:
            robust = c["seed_cluster_ci"][0] > 0
            return "CONFIRMED" + ("" if robust else " (the seed-cluster CI includes 0)")
        return "CONTRADICTED" if hi < 0 else "NOT CONFIRMED"
    if kind == "greater":
        return "supported" if lo > 0 else "not supported"
    if kind == "less":
        return "supported" if hi < 0 else "not supported"
    if kind == "equivalence":
        return "supported" if lo > -margin and hi < margin else "not supported"
    return "reported"


def pp(c: dict, key: str = "ci") -> str:
    return f"{c['diff'] * 100:+.1f} [{c[key][0] * 100:+.1f}, {c[key][1] * 100:+.1f}]"


def prior_survival() -> dict[str, dict]:
    """Seeds 0-9 from the earlier runs, with the fixed rigid body as `rigid`."""
    fixes = sweep_lib.read_csv(PRIOR_FIXES / "trials.csv")
    sweep = sweep_lib.read_csv(PRIOR_SWEEP / "trials.csv")
    out = {"rigid": survived(fixes, "rigid_trunk_push")}
    for n in ("servo_locked", "servo_active", "servo_stiff", "servo_k320", "servo_k320_active"):
        out[n] = survived(fixes, n)
    # Not in the spine-fixes run. It carries no extra mass, so mass normalisation is a no-op
    # and the fixed-impulse sweep trials are the same trials.
    out["servo_stiff_active"] = survived(sweep, "servo_stiff_active")
    return out


def analyze(run: Path) -> None:
    cfg, known = load_yaml(CONFIG), load_spine_variants()
    rows = sweep_lib.read_csv(run / "trials.csv")
    names = cfg["run_order"]
    n_boot, margin = cfg["analysis"]["n_boot"], cfg["analysis"]["equivalence_margin_pp"] / 100
    surv = {n: survived(rows, n) for n in names}
    expected = len(
        sweep_lib.push_specs(
            "rigid", known["rigid"], load_yaml(sweep_lib.PUSH), seeds=seed_range(cfg)
        )
    )
    assert all(len(surv[n]) == expected for n in names), "incomplete run"
    assert {int(k[-1]) for k in surv["rigid"]} == set(seed_range(cfg))
    prior = prior_survival()

    table = []
    for n in names:
        k, m = sum(surv[n].values()), len(surv[n])
        table.append(
            dict(
                variant=n,
                label=known[n]["label"],
                mode=known[n]["mode"],
                n=m,
                survival=k / m,
                ci=list(wilson_interval(k, m)),
            )
        )

    tests = [dict(cfg["primary"], kind="primary"), *cfg["secondary"]]
    comparisons = []
    for t in tests:
        c = compare(surv[t["a"]], surv[t["b"]], n_boot)
        p = compare(prior[t["a"]], prior[t["b"]], n_boot)
        both = compare({**prior[t["a"]], **surv[t["a"]]}, {**prior[t["b"]], **surv[t["b"]]}, n_boot)
        comparisons.append(
            dict(
                **t,
                **c,
                verdict=verdict(t["kind"], c, margin),
                seeds_0_9=dict(diff=p["diff"], ci=p["ci"], n=p["n"]),
                pooled_0_29=dict(diff=both["diff"], ci=both["ci"], n=both["n"]),
            )
        )
    vs_rigid = {n: compare(surv[n], surv["rigid"], n_boot) for n in names if n != "rigid"}
    vs_rigid_prior = {n: compare(prior[n], prior["rigid"], n_boot) for n in vs_rigid}

    p1 = cfg["primary"]
    cells = []
    for st in sorted({k[0] for k in surv["rigid"]}):
        for dr in sorted({k[1] for k in surv["rigid"]}):
            sub = lambda s: {k: v for k, v in s.items() if k[0] == st and k[1] == dr}  # noqa: E731, B023
            c = compare(sub(surv[p1["a"]]), sub(surv[p1["b"]]), 2000)
            cells.append(
                dict(
                    state=st,
                    direction=dr,
                    n=c["n"],
                    diff=c["diff"],
                    ci=c["ci"],
                    rigid_survival=float(np.mean(list(sub(surv[p1["b"]]).values()))),
                )
            )

    summary = dict(
        run=run.name,
        seeds=[seed_range(cfg)[0], seed_range(cfg)[-1]],
        trials_per_variant=expected,
        table=table,
        comparisons=comparisons,
        vs_rigid={n: dict(diff=c["diff"], ci=c["ci"]) for n, c in vs_rigid.items()},
        vs_rigid_seeds_0_9={n: dict(diff=c["diff"], ci=c["ci"]) for n, c in vs_rigid_prior.items()},
        primary_by_cell=cells,
    )
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    figure(table, vs_rigid, vs_rigid_prior, expected, cfg)
    report(run, cfg, summary)


def figure(table, vs_rigid, vs_prior, n_each, cfg) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    order = [r for r in table if r["variant"] != "rigid"][::-1]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.axvspan(-1, 1, color="#f3f4f6", zorder=0)
    ax.axvline(0, color=sweep_lib.MODE_COLOR["rigid"], lw=1.6, zorder=1)
    for i, r in enumerate(order):
        c, p, col = vs_rigid[r["variant"]], vs_prior[r["variant"]], sweep_lib.MODE_COLOR[r["mode"]]
        ax.plot(
            p["diff"] * 100,
            i + 0.24,
            marker="D",
            ms=6,
            mfc="white",
            mec="#9aa0aa",
            mew=1.6,
            ls="",
            zorder=2,
        )
        ax.errorbar(
            c["diff"] * 100,
            i,
            fmt=sweep_lib.MODE_MARK[r["mode"]],
            color=col,
            ms=9,
            xerr=[[(c["diff"] - c["ci"][0]) * 100], [(c["ci"][1] - c["diff"]) * 100]],
            capsize=3,
            lw=2,
            mec="white",
            mew=1,
            zorder=3,
        )
        ax.text(
            1.02,
            i,
            pp(c),
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
            color=INK,
            family="monospace",
        )
    ax.text(
        1.02,
        len(order) - 0.25,
        "vs rigid, pp [95 % CI]",
        transform=ax.get_yaxis_transform(),
        va="center",
        fontsize=8.5,
        color=MUTED,
    )
    ax.text(0.04, len(order) - 0.3, "rigid body", color=INK, fontsize=9, va="center")
    ax.set_yticks(range(len(order)), [r["label"] for r in order], fontsize=10, color=INK)
    ax.set_ylim(-0.6, len(order) - 0.05)
    ax.set_xlabel(
        "push survival minus the rigid body's, on identical pushes (percentage points)",
        fontsize=9.5,
        color=INK,
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, colors=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color=sweep_lib.MODE_COLOR["locked"],
                marker="s",
                ls="",
                ms=8,
                label="spine locked",
            ),
            Line2D(
                [],
                [],
                color=sweep_lib.MODE_COLOR["active"],
                marker="^",
                ls="",
                ms=8,
                label="spine active",
            ),
            Line2D(
                [],
                [],
                marker="D",
                ms=6,
                mfc="white",
                mec="#9aa0aa",
                mew=1.6,
                ls="",
                label="earlier estimate, seeds 0-9 (chose the hypothesis)",
            ),
            Line2D([], [], color="#d9dce1", lw=8, label="within 1 pp of rigid"),
        ],
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=4,
        labelcolor=INK,
    )
    lo, hi = seed_range(cfg)[0], seed_range(cfg)[-1]
    fig.suptitle(
        "Spine confirmation run: push survival relative to a rigid body",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.012,
        0.9,
        f"MuJoCo, scripted control, {n_each:,} identical pushes per variant on "
        f"fresh seeds {lo}-{hi}, rigid push fixed.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def report(run: Path, cfg: dict, s: dict) -> None:
    cmp_ = s["comparisons"]
    prim = cmp_[0]
    gate = json.loads(GATE.read_text())
    lines = [
        "# Spine confirmation run (MuJoCo, scripted control)",
        "",
        f"*Generated by `scripts/run_spine_confirmation.py`. Raw trials, manifest and summary: "
        f"`results/spine_confirmation/{run.name}/`. Pre-registration: "
        "`experiments/spine_confirmation/config.yaml`, committed before any trial on these seeds. "
        f"Seeds {s['seeds'][0]}-{s['seeds'][1]} (never used before), {s['trials_per_variant']:,} "
        "pushes per variant, identical across variants. The rigid body is pushed on its trunk "
        "(the fix of 2026-12-17). Outcome: did not fall.*",
        "",
        "![confirmation](../figures/spine_confirmation.png)",
        "",
        "## The one confirmatory test",
        "",
        f"**{prim['id']}: {prim['claim']}.**",
        "",
        f"- Survival difference: **{pp(prim)} pp** (95 % paired bootstrap CI, "
        f"{prim['n']:,} paired pushes).",
        f"- Verdict by the pre-registered rule: **{prim['verdict']}**.",
        f"- Pushes where only the spine survived: {prim['a_survived_b_fell']}; only the rigid "
        f"body survived: {prim['b_survived_a_fell']}; exact McNemar p = {prim['mcnemar_p']:.2g}.",
        f"- Resampling seeds instead of pushes: {pp(prim, 'seed_cluster_ci')} pp. The spine was "
        f"ahead in {prim['seeds_a_ahead']} of {prim['seeds']} seeds, behind in "
        f"{prim['seeds_b_ahead']}.",
        f"- Earlier estimate on seeds 0-9 (post-hoc, it chose this hypothesis): "
        f"{pp(prim['seeds_0_9'])} pp.",
        "",
        "## Survival",
        "",
        "| Variant | Mode | Survival [95 % CI] |",
        "|---|---|---|",
    ]
    for r in s["table"]:
        lines.append(
            f"| {r['label']} | {r['mode']} | {r['survival'] * 100:.1f} % "
            f"[{r['ci'][0] * 100:.1f}, {r['ci'][1] * 100:.1f}] |"
        )
    lines += [
        "",
        "## All pre-registered comparisons",
        "",
        "Secondary comparisons are supporting evidence: no correction for multiple "
        "comparisons. Equivalence means the whole CI lies within ±1.0 pp.",
        "",
        "| | Claim | a − b (pp) [95 % CI] | Rule | Verdict | Seed-cluster CI | McNemar p "
        "| Seeds ahead / behind | Seeds 0-9 (earlier) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cmp_:
        lines.append(
            f"| {c['id']} | {c['claim']} | {pp(c)} | {c['kind']} | {c['verdict']} | "
            f"[{c['seed_cluster_ci'][0] * 100:+.1f}, {c['seed_cluster_ci'][1] * 100:+.1f}] | "
            f"{c['mcnemar_p']:.2g} | {c['seeds_a_ahead']} / {c['seeds_b_ahead']} | "
            f"{pp(c['seeds_0_9'])} |"
        )
    lines += [
        "",
        f"## {prim['id']} by standing/trotting and push direction (descriptive)",
        "",
        "| State | Direction | Rigid survival | Spine − rigid (pp) [95 % CI] |",
        "|---|---|---|---|",
    ]
    for c in s["primary_by_cell"]:
        lines.append(
            f"| {c['state']} | {c['direction']} | {c['rigid_survival'] * 100:.1f} % | {pp(c)} |"
        )
    lines += [
        "",
        "## Pooled with the earlier seeds (descriptive only)",
        "",
        "Seeds 0-9 chose the hypothesis, so pooling them is not a test. Shown for the size "
        "of the effect over all 30 seeds.",
        "",
        "| | a − b, seeds 0-29 (pp) [95 % CI] | Paired pushes |",
        "|---|---|---|",
    ]
    for c in cmp_:
        lines.append(f"| {c['id']} | {pp(c['pooled_0_29'])} | {c['pooled_0_29']['n']:,} |")
    lines += [
        "",
        "## Checks",
        "",
        f"- Gate (`scripts/verify_rigid_push_fix.py`): passed = {gate['passed']}. "
        + "; ".join(
            f"`{c['ran']}`{' (legacy switch)' if c['legacy_rigid_push'] else ''} equals "
            f"stored `{c['must_equal']}` in {c['identical_in_every_shared_column']:,} of "
            f"{c['trials']:,} trials"
            for c in gate["cases"]
        )
        + ".",
        "- Walking and turning were not re-run: they involve no pushes, so the fix does not "
        "change them (`results/reports/spine_fixes.md`).",
        "",
        "## Limits",
        "",
        cfg["limits"].strip(),
        "",
    ]
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path, help="continue an interrupted run (whole variants only)")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
        return 0
    cfg, known = load_yaml(CONFIG), load_spine_variants()
    if not (GATE.exists() and json.loads(GATE.read_text())["passed"]):
        raise SystemExit("gate not passed: run scripts/verify_rigid_push_fix.py first")
    assert cfg["reuse_push_grid_from"] == str(sweep_lib.PUSH.relative_to(REPO_ROOT))
    grid, seeds = load_yaml(sweep_lib.PUSH), seed_range(cfg)
    sweep = {n: known[n] for n in cfg["run_order"]}
    assert not any(v.get("extra_mass_per_motor") for v in sweep.values())
    configs = {
        "spine_confirmation": CONFIG,
        "sweep": sweep_lib.SWEEP,
        "push_grid": sweep_lib.PUSH,
        "locomotion": sweep_lib.LOC,
        "simulation": REPO_ROOT / "configs" / "simulation.yaml",
    }
    note = (
        f"seeds {seeds[0]}-{seeds[-1]}; rigid push on the trunk; "
        f"mass_normalised={cfg['mass_normalised']}"
    )
    if args.resume:
        run = args.resume
        per = len(sweep_lib.push_specs("rigid", sweep["rigid"], grid, seeds=seeds))
        counts: dict[str, int] = {}
        for r in sweep_lib.read_csv(run / "trials.csv"):
            counts[r["variant"]] = counts.get(r["variant"], 0) + 1
        if any(c != per for c in counts.values()):
            raise SystemExit(f"cannot resume: a variant is partly written in {run}")
        sweep = {n: v for n, v in sweep.items() if n not in counts}
        start_run(
            "spine_confirmation_resume", 0, configs, run / f"resume-{time.strftime('%H%M%S')}", note
        )
    else:
        run = REPO_ROOT / "results" / "spine_confirmation" / time.strftime("%Y%m%d-%H%M%S")
        start_run("spine_confirmation", 0, configs, run, note)
    for i, (name, v) in enumerate(sweep.items()):
        t0 = time.time()
        specs = sweep_lib.push_specs(name, v, grid, cfg["mass_normalised"], False, seeds)
        rows = [{"variant": name, **r} for r in run_trials(specs, args.processes)]
        sweep_lib.write_csv(run / "trials.csv", rows, append=(run / "trials.csv").exists())
        print(
            f"[{i + 1}/{len(sweep)}] {name:<20} survival "
            f"{np.mean([not r['fell'] for r in rows]):.3f}  ({time.time() - t0:.0f} s)",
            flush=True,
        )
    with open(run / "trials.csv", "rb") as src, gzip.open(run / "trials.csv.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    analyze(run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
