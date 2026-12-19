# ruff: noqa: E501  (long report-table strings)
"""Which spine motor works best? Real motors, active law v2, fair and as-built pushes,
walking, turning and motor load. Everything that decides the verdict is in
experiments/spine_motors/config.yaml, committed before any trial on these seeds.

    python scripts/run_spine_motors.py --processes 2        # ~65 min on 2 cores
    python scripts/run_spine_motors.py --analyze results/spine_motors/<run>
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import run_actuator_sweep as sweep_lib
import run_spine_confirmation as conf
import tune_turning

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.spine_variants import load_spine_variants
from cat01.evaluation.metrics import wilson_interval
from cat01.mujoco_sim.push import run_trials
from cat01.spine.controllers import ActiveSpineGains
from cat01.utils.reproducibility import start_run

CONFIG = REPO_ROOT / "experiments" / "spine_motors" / "config.yaml"
REPORT = REPO_ROOT / "results" / "reports" / "spine_motors.md"
FIGURE = REPO_ROOT / "results" / "figures" / "spine_motors.png"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e6e6e6"
GREEN, BLUE = sweep_lib.MODE_COLOR["active"], sweep_lib.MODE_COLOR["rigid"]
TURNS = ["turn left 0.8", "turn right 0.8", "trot 0.15 + turn 0.5", "trot 0.25 + turn 0.8"]


def seed_range(block: dict) -> range:
    return range(block["seeds"]["start"], block["seeds"]["start"] + block["seeds"]["count"])


def variant_of(name: str, known: dict) -> dict:
    return known[name]


def run_pushes(run: Path, kind: str, block: dict, known: dict, grid: dict, processes: int) -> None:
    path = run / f"trials_{kind}.csv"
    done: dict[str, int] = {}
    if path.exists():
        for r in sweep_lib.read_csv(path):
            done[r["variant"]] = done.get(r["variant"], 0) + 1
    seeds = seed_range(block)
    for i, name in enumerate(block["run"]):
        specs = sweep_lib.push_specs(
            name, known[name], grid, block["mass_normalised"], False, seeds
        )
        if done.get(name) == len(specs):
            continue
        if name in done:
            raise SystemExit(f"cannot resume: {name} is partly written in {path}")
        t0 = time.time()
        rows = [{"variant": name, **r} for r in run_trials(specs, processes)]
        sweep_lib.write_csv(path, rows, append=path.exists())
        print(
            f"[{kind} {i + 1}/{len(block['run'])}] {name:<12} survival "
            f"{np.mean([not r['fell'] for r in rows]):.3f}  ({time.time() - t0:.0f} s)",
            flush=True,
        )
    with open(path, "rb") as src, gzip.open(str(path) + ".gz", "wb") as dst:
        shutil.copyfileobj(src, dst)


def run_walking(run: Path, block: dict, known: dict, processes: int) -> None:
    g = ActiveSpineGains.from_config()
    jobs = []
    for name in block["run"]:
        mode = known[name]["mode"]
        law = dict(mode=mode, servo=name, k_turn=g.k_turn, k_lat=g.k_lat)
        jobs += [
            dict(name=name, law=law, command=c, seed=s, secs=block["seconds"])
            for c in block["commands"]
            for s in seed_range(block)
        ]
    with Pool(processes) as pool:
        rows = pool.map(tune_turning.run_one, jobs, chunksize=2)
    with open(run / "walking.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path: Path) -> list[dict]:
    return sweep_lib.read_csv(path)


def analyze(run: Path) -> None:
    cfg, known = load_yaml(CONFIG), load_spine_variants()
    motors = list(cfg["motors"])
    n_boot = cfg["analysis"]["n_boot"]
    fair, built = read(run / "trials_fair.csv"), read(run / "trials_as_built.csv")
    walk = read(run / "walking.csv")
    grid = load_yaml(sweep_lib.PUSH)
    per_seed = len(sweep_lib.push_specs("rigid", known["rigid"], grid, seeds=range(1)))
    sf = {n: conf.survived(fair, n) for n in cfg["pushes"]["fair"]["run"]}
    assert all(len(v) == per_seed * cfg["pushes"]["fair"]["seeds"]["count"] for v in sf.values())
    b_seeds = {str(s) for s in seed_range(cfg["pushes"]["as_built"])}
    sb = {n: conf.survived(built, n) for n in cfg["pushes"]["as_built"]["run"]}
    for n in ("rigid", "m_xl430"):  # no mass change: fair trials are the as-built trials
        assert {r["push_scale"] for r in fair if r["variant"] == n} == {"1.0"}
        sb[n] = {k: v for k, v in sf[n].items() if k[-1] in b_seeds}
    assert all(len(v) == per_seed * len(b_seeds) for v in sb.values())

    def wmean(name, command, key):
        v = [float(r[key]) for r in walk if r["law"] == name and r["command"] == command]
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")

    rows = {}
    for n in motors:
        d = cfg["motors"][n]["datasheet"]
        k, m = sum(sf[n].values()), len(sf[n])
        mine = [r for r in fair if r["variant"] == n]
        peak = np.array([float(r["max_spine_torque"]) for r in mine])
        stall = known[n]["actuator"]["stall"]
        rows[n] = dict(
            label=cfg["motors"][n]["label"],
            datasheet=d,
            mass_change_g=2000 * known[n].get("extra_mass_per_motor", 0.0),
            robot_mass_kg=wmean(n, "trot 0.25", "mass_kg"),
            fair_survival=k / m,
            fair_ci=list(wilson_interval(k, m)),
            fair_vs_rigid=conf.compare(sf[n], sf["rigid"], n_boot),
            built_survival=float(np.mean(list(sb[n].values()))),
            built_vs_rigid=conf.compare(sb[n], sb["rigid"], n_boot),
            walking_falls=sum(r["fell"] == "True" for r in walk if r["law"] == n),
            walking_runs=sum(r["law"] == n for r in walk),
            trot_tilt=wmean(n, "trot 0.25", "tilt_rms_deg"),
            trot_cot=wmean(n, "trot 0.25", "cost_of_transport"),
            trot_energy_per_m=wmean(n, "trot 0.25", "energy_per_m"),
            trot_spine_torque_rms=wmean(n, "trot 0.25", "spine_torque_rms"),
            turn_rate=(
                abs(wmean(n, "turn left 0.8", "yaw_rate"))
                + abs(wmean(n, "turn right 0.8", "yaw_rate"))
            )
            / 2,
            turn_tilt=(
                wmean(n, "turn left 0.8", "tilt_rms_deg")
                + wmean(n, "turn right 0.8", "tilt_rms_deg")
            )
            / 2,
            push_peak_torque_median=float(np.median(peak)),
            push_share_at_torque_limit=float(np.mean(peak >= 0.98 * stall)),
        )
        r = rows[n]
        r["load_vs_rated"] = r["trot_spine_torque_rms"] / d["rated_Nm"]

    # ---- pre-registered rules ------------------------------------------------
    for r in rows.values():
        why = []
        if r["walking_falls"]:
            why.append(f"{r['walking_falls']} fall(s) while walking or turning")
        if r["load_vs_rated"] > 1:
            why.append("trotting load above rated torque")
        if r["fair_vs_rigid"]["ci"][1] < 0:
            why.append("survives fewer fair pushes than the rigid body")
        r["disqualified"] = why
    ok = [n for n in motors if not rows[n]["disqualified"]]
    leader = max(ok, key=lambda n: rows[n]["fair_survival"])
    for n in motors:
        rows[n]["vs_leader"] = None if n == leader else conf.compare(sf[n], sf[leader], n_boot)
    top = [n for n in ok if n == leader or rows[n]["vs_leader"]["ci"][1] >= 0]
    by_energy = sorted(top, key=lambda n: rows[n]["trot_energy_per_m"])
    e0 = rows[by_energy[0]]["trot_energy_per_m"]
    tied = [n for n in by_energy if rows[n]["trot_energy_per_m"] <= 1.02 * e0]

    def price(n):  # lowest number in the price string
        import re

        return float(
            re.findall(r"\d+(?:\.\d+)?", str(cfg["motors"][n]["datasheet"]["price_usd"]))[0]
        )

    best = min(tied, key=price)

    # ---- T1: the turning fix on evaluation seeds -------------------------------
    t1 = {"falls": sum(r["fell"] == "True" for r in walk if r["law"] == "m_xl430"), "commands": {}}
    passed = t1["falls"] == 0
    for c in TURNS:
        a = dict(tilt=wmean("m_xl430", c, "tilt_rms_deg"), yaw=wmean("m_xl430", c, "yaw_rate"))
        b = dict(
            tilt=wmean("m_xl430_locked", c, "tilt_rms_deg"),
            yaw=wmean("m_xl430_locked", c, "yaw_rate"),
        )
        tilt_ok = a["tilt"] <= b["tilt"] + 0.3
        yaw_ok = abs(abs(a["yaw"]) / abs(b["yaw"]) - 1) <= 0.03 if c.startswith("turn") else True
        passed &= tilt_ok and yaw_ok
        t1["commands"][c] = dict(active=a, locked=b, tilt_ok=bool(tilt_ok), yaw_ok=bool(yaw_ok))
    t1["passed"] = bool(passed)

    rigid_k, rigid_m = sum(sf["rigid"].values()), len(sf["rigid"])
    summary = dict(
        run=run.name,
        motors=rows,
        order=motors,
        leader=leader,
        top_group=top,
        energy_tied=tied,
        best=best,
        t1=t1,
        rigid=dict(
            fair_survival=rigid_k / rigid_m,
            fair_ci=list(wilson_interval(rigid_k, rigid_m)),
            built_survival=float(np.mean(list(sb["rigid"].values()))),
            trot_energy_per_m=wmean("rigid", "trot 0.25", "energy_per_m"),
            trot_tilt=wmean("rigid", "trot 0.25", "tilt_rms_deg"),
            trot_cot=wmean("rigid", "trot 0.25", "cost_of_transport"),
            turn_rate=(
                abs(wmean("rigid", "turn left 0.8", "yaw_rate"))
                + abs(wmean("rigid", "turn right 0.8", "yaw_rate"))
            )
            / 2,
            turn_tilt=(
                wmean("rigid", "turn left 0.8", "tilt_rms_deg")
                + wmean("rigid", "turn right 0.8", "tilt_rms_deg")
            )
            / 2,
        ),
        n_fair=rigid_m,
        n_built=len(sb["rigid"]),
    )
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    figure(summary)
    report(run, cfg, summary)


def figure(s: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    order = sorted(s["order"], key=lambda n: s["motors"][n]["fair_vs_rigid"]["diff"])
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.axvline(0, color=BLUE, lw=1.6, zorder=1)
    for i, n in enumerate(order):
        m = s["motors"][n]
        c, b = m["fair_vs_rigid"], m["built_vs_rigid"]
        ax.errorbar(
            b["diff"] * 100,
            i - 0.2,
            fmt="o",
            ms=7,
            mfc="white",
            mec=GREEN,
            mew=1.8,
            color=GREEN,
            xerr=[[(b["diff"] - b["ci"][0]) * 100], [(b["ci"][1] - b["diff"]) * 100]],
            capsize=2,
            lw=1.1,
            zorder=2,
        )
        ax.errorbar(
            c["diff"] * 100,
            i + 0.14,
            fmt="o",
            ms=9,
            color=GREEN,
            mec="white",
            mew=1,
            xerr=[[(c["diff"] - c["ci"][0]) * 100], [(c["ci"][1] - c["diff"]) * 100]],
            capsize=3,
            lw=2,
            zorder=3,
        )
        price = str(m["datasheet"]["price_usd"])
        price = "$" + price if price[0].isdigit() else price.replace("about ", "about $")
        note = "disqualified" if m["disqualified"] else ("best" if n == s["best"] else "")
        ax.text(
            1.02,
            i + 0.14,
            f"{conf.pp(c)}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
            color=INK,
            family="monospace",
        )
        ax.text(
            1.02,
            i - 0.2,
            f"robot {m['mass_change_g']:+.0f} g · {price}" + (f" · {note}" if note else ""),
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=8.5,
            color=MUTED,
        )
    ax.set_yticks(
        range(len(order)), [s["motors"][n]["label"] for n in order], fontsize=10, color=INK
    )
    ax.set_ylim(-0.6, len(order) - 0.25)
    ax.text(0.08, len(order) - 0.45, "rigid body", color=INK, fontsize=9, va="center")
    ax.text(
        1.02,
        len(order) - 0.45,
        "fair pushes vs rigid, pp [95 % CI]",
        va="center",
        fontsize=8.5,
        transform=ax.get_yaxis_transform(),
        color=MUTED,
    )
    ax.set_xlabel(
        "push survival minus the rigid body's, on identical pushes (percentage points)",
        fontsize=9.5,
        color=INK,
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, colors=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=GREEN,
                marker="o",
                ls="",
                ms=9,
                label="fair pushes: every robot gets the same knock for its weight",
            ),
            Line2D(
                [],
                [],
                color=GREEN,
                marker="o",
                ls="",
                ms=7,
                mfc="white",
                mew=1.8,
                label="as built: same push for all, so a heavier robot is harder to topple",
            ),
        ],
        frameon=False,
        fontsize=9,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.0),
        ncol=1,
        labelcolor=INK,
    )
    fig.suptitle(
        "Which spine motor works best?",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.012,
        0.915,
        f"MuJoCo, scripted control, active spine at kp 40. {s['n_fair']:,} fair and "
        f"{s['n_built']:,} as-built pushes per motor on fresh seeds.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.27, right=0.74, top=0.87, bottom=0.25)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def report(run: Path, cfg: dict, s: dict) -> None:
    pp, M = conf.pp, s["motors"]
    by_surv = sorted(s["order"], key=lambda n: -M[n]["fair_survival"])
    L = [
        "# Which spine motor works best? (MuJoCo, scripted control)",
        "",
        f"*Generated by `scripts/run_spine_motors.py`. Raw trials, walking runs, manifest and summary: "
        f"`results/spine_motors/{run.name}/`. Pre-registration with motor parameters, sources and "
        "decision rules: `experiments/spine_motors/config.yaml`, committed before any trial on these "
        f"seeds. Every motor runs the active law v2 (turn assist off) at kp 40. {s['n_fair']:,} fair "
        f"(mass-normalised) pushes per motor on seeds 30-49, {s['n_built']:,} as-built (fixed-impulse) "
        "pushes on seeds 30-39, identical across motors. Outcome: did not fall.*",
        "",
        "![motors](../figures/spine_motors.png)",
        "",
        "## Verdict by the pre-registered rules",
        "",
        f"- Leader on fair pushes: **{M[s['leader']]['label']}**.",
        "- Top group (not shown to be worse than the leader): "
        + ", ".join(M[n]["label"] for n in s["top_group"])
        + ".",
        "- Disqualified: "
        + (
            "; ".join(
                f"{M[n]['label']} ({', '.join(M[n]['disqualified'])})"
                for n in s["order"]
                if M[n]["disqualified"]
            )
            or "none"
        )
        + ".",
        "- Within 2 % of the lowest trotting energy in the top group: "
        + ", ".join(M[n]["label"] for n in s["energy_tied"])
        + ".",
        f"- **Best motor: {M[s['best']]['label']}.**",
        "",
        "## Push survival",
        "",
        f"Rigid body: {s['rigid']['fair_survival'] * 100:.1f} % on fair pushes "
        f"[{s['rigid']['fair_ci'][0] * 100:.1f}, {s['rigid']['fair_ci'][1] * 100:.1f}], "
        f"{s['rigid']['built_survival'] * 100:.1f} % on the as-built subset.",
        "",
        "| Motor | Fair survival | vs rigid, fair (pp) | Seed-cluster CI | vs leader, fair (pp) "
        "| As-built survival | vs rigid, as built (pp) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in by_surv:
        m = M[n]
        c = m["fair_vs_rigid"]
        L.append(
            f"| {m['label']} | {m['fair_survival'] * 100:.1f} % | {pp(c)} | "
            f"[{c['seed_cluster_ci'][0] * 100:+.1f}, {c['seed_cluster_ci'][1] * 100:+.1f}] | "
            f"{'leader' if m['vs_leader'] is None else pp(m['vs_leader'])} | "
            f"{m['built_survival'] * 100:.1f} % | {pp(m['built_vs_rigid'])} |"
        )
    L += [
        "",
        "## Walking, turning, energy and motor load (no pushes; 5 seeds × 8 s per command)",
        "",
        "| Motor | Robot mass | Falls | Trot tilt RMS | Energy per metre | Cost of transport "
        "| Turn rate (cmd 0.8) | Turning tilt RMS | Spine torque RMS, trot | ÷ rated torque "
        "| Median peak torque in pushes | Pushes at the torque limit |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    r = s["rigid"]
    L.append(
        f"| Rigid body | {1.383:.3f} kg | 0 | {r['trot_tilt']:.2f}° | {r['trot_energy_per_m']:.2f} J/m | "
        f"{r['trot_cot']:.2f} | {r['turn_rate']:.2f} rad/s | {r['turn_tilt']:.2f}° | — | — | — | — |"
    )
    for n in s["order"]:
        m = M[n]
        L.append(
            f"| {m['label']} | {m['robot_mass_kg']:.3f} kg | {m['walking_falls']}/{m['walking_runs']} | "
            f"{m['trot_tilt']:.2f}° | {m['trot_energy_per_m']:.2f} J/m | {m['trot_cot']:.2f} | "
            f"{m['turn_rate']:.2f} rad/s | {m['turn_tilt']:.2f}° | {m['trot_spine_torque_rms']:.3f} N·m | "
            f"{m['load_vs_rated'] * 100:.0f} % | {m['push_peak_torque_median']:.2f} N·m | "
            f"{m['push_share_at_torque_limit'] * 100:.0f} % |"
        )
    L += [
        "",
        "## Motors as modelled",
        "",
        "| Motor | Stall torque | No-load speed | Mass | Rated torque | Price (USD) | Notes | Source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in s["order"]:
        d = M[n]["datasheet"]
        L.append(
            f"| {M[n]['label']} | {d['stall_Nm']} N·m | {d['no_load_rpm']} rpm | {d['mass_g']} g | "
            f"{d['rated_Nm']} N·m | {d['price_usd']} | {d['note']} | {d['source']} |"
        )
    t = s["t1"]
    L += [
        "",
        "## T1: the turning fix on evaluation seeds",
        "",
        f"Active law v2 on the XL430 against the same servo locked: **{'PASSED' if t['passed'] else 'FAILED'}** "
        f"({t['falls']} falls).",
        "",
        "| Command | Yaw rate, active | Yaw rate, locked | Tilt RMS, active | Tilt RMS, locked |",
        "|---|---|---|---|---|",
    ]
    for c, v in t["commands"].items():
        L.append(
            f"| {c} | {v['active']['yaw']:+.3f} | {v['locked']['yaw']:+.3f} | {v['active']['tilt']:.2f}° | {v['locked']['tilt']:.2f}° |"
        )
    L += ["", "## Limits", "", cfg["limits"].strip(), ""]
    REPORT.write_text("\n".join(L))
    print("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
        return 0
    cfg, known, grid = load_yaml(CONFIG), load_spine_variants(), load_yaml(sweep_lib.PUSH)
    configs = {
        "spine_motors": CONFIG,
        "push_grid": sweep_lib.PUSH,
        "locomotion": sweep_lib.LOC,
        "spine_conditions": REPO_ROOT / "configs" / "spine_conditions.yaml",
        "simulation": REPO_ROOT / "configs" / "simulation.yaml",
    }
    if args.resume:
        run = args.resume
        start_run("spine_motors_resume", 0, configs, run / f"resume-{time.strftime('%H%M%S')}")
    else:
        run = REPO_ROOT / "results" / "spine_motors" / time.strftime("%Y%m%d-%H%M%S")
        start_run("spine_motors", 0, configs, run, "active law v2; rigid push on the trunk")
    if not (run / "walking.csv").exists():
        t0 = time.time()
        run_walking(run, cfg["walking"], known, args.processes)
        print(f"walking done ({time.time() - t0:.0f} s)", flush=True)
    for kind in ("fair", "as_built"):
        run_pushes(run, kind, cfg["pushes"][kind], known, grid, args.processes)
    analyze(run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
