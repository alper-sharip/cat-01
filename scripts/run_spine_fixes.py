"""Spine fixes: mass-normalised pushes, a stiffness ladder and a reflex spine.

Pre-registered in experiments/spine_fixes/config.yaml (variants, comparisons, decision
rules). Reuses the trial runner, tables and paired statistics of run_actuator_sweep.py.

    python scripts/run_spine_fixes.py --stability          # numerical stability pre-check
    python scripts/calibrate_reflex.py                      # reflex trigger, tuning seeds
    python scripts/run_spine_fixes.py --processes 2         # ~50 min on 2 cores
    python scripts/run_spine_fixes.py --resume  results/spine_fixes/<run>
    python scripts/run_spine_fixes.py --analyze results/spine_fixes/<run>
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import run_actuator_sweep as sweep_lib
from run_actuator_sweep import CONDITION, LOC, MODE_COLOR, MODE_MARK, PUSH, paired, pct, pp

from cat01.config import REPO_ROOT, load_robot_spec, load_yaml
from cat01.control import actuator
from cat01.control.controller import ScriptedController
from cat01.control.spine_variants import (
    FIXES_CONFIG,
    REFLEX_CALIBRATION,
    REFLEX_CALIBRATION_AMENDED,
    SWEEP_CONFIG,
    load_reflex_calibration,
    load_spine_variants,
)
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import Cat01MujocoEnv
from cat01.utils.reproducibility import start_run

REPORT = REPO_ROOT / "results" / "reports" / "spine_fixes.md"
FIGURE = REPO_ROOT / "results" / "figures" / "spine_fixes_survival.png"
UNIT = ("state", "direction", "impulse", "duration", "seed")
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e6e6e6"


def run_sweep(cfg: dict) -> dict:
    """The variants of this experiment, in run order (names from both configs)."""
    known = load_spine_variants()
    return {n: known[n] for n in cfg["run_order"]}


# ------------------------------------------------------------------ stability pre-check
def _stability_case(name: str, v: dict, dt: float, sc: dict, toggle_every: float = 0.0) -> dict:
    """Stand, then trot, at physics step ``dt``. ``toggle_every`` > 0 forces a reflex
    trigger at that period so the soft <-> stiff switching itself is exercised."""
    mode = CONDITION[v["mode"]]
    env = Cat01MujocoEnv(mode, timestep=dt, legacy_spine_gains=True)
    env.use_spine_variant(v)
    env.model.geom_friction[:, 0] = float(np.random.default_rng(sc["seed"]).uniform(0.6, 1.0))
    ctl = ScriptedController(env.spec, mode, load_yaml(LOC))
    s, T = env.reset(), env.control_dt
    env.signal_log = []
    fell, finite, q_stand, q_trot, x0 = False, True, 0.0, 0.0, 0.0
    n_stand, n_trot = int(round(sc["stand_s"] / T)), int(round(sc["trot_s"] / T))
    for k in range(n_stand + n_trot):
        if toggle_every and k % int(round(toggle_every / T)) == 0:
            for a in env.spine_actuators:
                a.sense({a.signal: math.inf})
        if k == n_stand:
            q_stand, env.spine_peak_q, x0 = env.spine_peak_q, 0.0, env.com()[0]
        cmd = Command() if k < n_stand else Command(vx=sc["trot_vx"])
        s = env.step(ctl.compute(s, cmd, T))
        finite = finite and bool(np.isfinite(env.data.qpos).all())
        if not finite or env.fallen(s):
            fell = True
            break
    q_trot = env.spine_peak_q
    log = np.array(env.signal_log)
    last = log[(log[:, 0] > sc["stand_s"] - 1.0) & (log[:, 0] <= sc["stand_s"])]
    return dict(
        variant=name,
        dt=dt,
        forced_toggle_s=toggle_every,
        fell=fell,
        finite=finite,
        # a limit cycle or an unstable explicit PD shows up as spine motion while standing still
        stand_last_second_max_spine_speed=float(last[:, 1].max()) if len(last) else None,
        stand_max_spine_deg=math.degrees(q_stand),
        trot_max_spine_deg=math.degrees(q_trot),
        peak_spine_torque=float(env.spine_peak_tau),
        trot_speed=float((env.com()[0] - x0) / sc["trot_s"]) if not fell else None,
        reflex_triggers=env.spine_actuators[0].triggers if env._sensing else None,
    )


def stability(cfg: dict) -> int:
    sc = cfg["stability_check"]
    out = REPO_ROOT / "results" / "spine_fixes_stability" / time.strftime("%Y%m%d-%H%M%S")
    start_run(
        "spine_fixes_stability",
        sc["seed"],
        {"spine_fixes": FIXES_CONFIG, "locomotion": LOC},
        out,
        notes="stability pre-check on a tuning seed; no evaluation data",
    )
    link_inertia = actuator.link_inertia_about_joints(load_robot_spec())["spine"]
    raw = load_yaml(FIXES_CONFIG)["variants"]
    variants, rows, rho, skipped = load_spine_variants(), [], {}, []
    for name in raw:
        v = variants[name]
        if "actuator" not in v:
            continue
        a = v["actuator"]
        gains = a["stiff"] if a["type"] == "reflex" else a
        rho[name] = dict(
            kp=gains["kp"],
            kd=gains["kd"],
            # worst case: nothing but the reflected rotor inertia resists the PD
            rho_armature_only=actuator.spectral_radius(
                gains["kp"], gains["kd"], v["armature"], sc["timesteps"][0]
            ),
            rho_with_link_inertia=actuator.spectral_radius(
                gains["kp"], gains["kd"], v["armature"] + link_inertia, sc["timesteps"][0]
            ),
        )
        if a["type"] == "reflex":
            # switching stability does not depend on the calibrated threshold: force a
            # trigger every second (0.5 s stiff, 0.5 s soft) with the real trigger disabled
            forced = copy.deepcopy(v)
            forced["actuator"].update(signal="gyro_rp", threshold=1e30)  # only forced triggers
            rows += [
                _stability_case(name, forced, dt, sc, toggle_every=1.0) for dt in sc["timesteps"]
            ]
            if a.get("threshold") is None:
                skipped.append(f"{name}: not calibrated yet, only the forced-switching case ran")
                continue
        rows += [_stability_case(name, v, dt, sc) for dt in sc["timesteps"]]
    sweep_lib.write_csv(out / "stability.csv", rows)
    ok = all(not r["fell"] and r["finite"] for r in rows) and all(
        r["rho_armature_only"] < 1.0 for r in rho.values()
    )
    (out / "stability.json").write_text(
        json.dumps(dict(passed=ok, spectral_radius=rho, skipped=skipped, cases=rows), indent=2)
        + "\n"
    )
    for r in rows:
        print(
            f"{r['variant']:<18} dt {r['dt']:<6} toggle {r['forced_toggle_s']:<4} "
            f"fell {r['fell']!s:<5} stand spine speed {r['stand_last_second_max_spine_speed']:.2e}"
            f" rad/s  spine max {r['stand_max_spine_deg']:.3f}/{r['trot_max_spine_deg']:.3f} deg"
            f"  peak tau {r['peak_spine_torque']:.2f}  trot {r['trot_speed']}"
        )
    for n, r in rho.items():
        print(f"{n:<18} rho {r['rho_armature_only']:.3f} (armature only)")
    print("PASSED" if ok else "FAILED", "->", out)
    return 0 if ok else 1


# ------------------------------------------------------------------ analysis
def _key(r: dict) -> tuple:
    return tuple(str(r[k]) for k in UNIT)


def reproduction_check(rows: list[dict], reference: list[dict], names: list[str]) -> dict:
    """Fix 1 gate: no-mass variants must reproduce the fixed-impulse run exactly."""
    out = {"columns": ["fell", "max_displacement"], "variants": {}, "mismatches": []}
    total = same = 0
    for n in names:
        new = {_key(r): r for r in rows if r["variant"] == n}
        old = {_key(r): r for r in reference if r["variant"] == n}
        ident = sum(
            k in old
            and new[k]["fell"] == old[k]["fell"]
            and new[k]["max_displacement"] == old[k]["max_displacement"]
            for k in new
        )
        every = sum(
            k in old and all(new[k][c] == old[k][c] for c in old[k] if c in new[k]) for k in new
        )
        for k in new:
            if k not in old or any(new[k][c] != old[k][c] for c in out["columns"]):
                if len(out["mismatches"]) < 20:
                    out["mismatches"].append([n, *k])
        out["variants"][n] = dict(
            trials=len(new),
            reference_trials=len(old),
            identical=ident,
            identical_in_every_shared_column=every,
            scale_min=min(float(r["push_scale"]) for r in new.values()),
            scale_max=max(float(r["push_scale"]) for r in new.values()),
        )
        total += len(new)
        same += ident
    out.update(trials=total, identical=same, passed=bool(total and total == same))
    return out


def _fmt_cmp(c: dict) -> str:
    return pp((c["diff"], c["lo"], c["hi"]))


def _closed(c: dict) -> bool:
    """Pre-registered: the CI of (variant - reference) includes 0 or lies above it."""
    return c["hi"] >= 0.0


def analyze(run: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cfg = load_yaml(FIXES_CONFIG)
    sweep, groups = run_sweep(cfg), cfg["groups"]
    rows = sweep_lib.read_csv(run / "trials.csv")
    loco = sweep_lib.read_csv(run / "locomotion.csv")
    ref_run = REPO_ROOT / cfg["reference_run"]
    reference = sweep_lib.read_csv(ref_run / "trials.csv")
    table = sweep_lib.summarise(rows, loco, sweep)
    by = {r["variant"]: r for r in table}
    n_each = table[0]["n"]
    missing = [n for n in sweep if n not in by]
    if missing:
        raise SystemExit(f"run is incomplete, missing variants: {missing}")

    # ---- fix 1: reproduction gate, then old (fixed impulse) vs new (mass-normalised) ----
    repro = reproduction_check(rows, reference, groups["fix1_reproduce"])
    (run / "reproduction.json").write_text(json.dumps(repro, indent=2) + "\n")
    old_vs_rigid = {n: paired(reference, n, "rigid") for n in groups["fix1_mass"]}
    old_fell = {(r["variant"], *_key(r)): r["fell"] for r in reference}
    mass_rows = {}
    for n in groups["fix1_mass"]:
        mine = [r for r in rows if r["variant"] == n]
        mass_rows[n] = dict(
            push_scale=float(mine[0]["push_scale"]),
            outcome_changed=sum(old_fell[(n, *_key(r))] != r["fell"] for r in mine),
            survival_fixed_impulse=float(
                np.mean([old_fell[(n, *_key(r))] == "False" for r in mine])
            ),
        )

    # ---- pre-registered comparisons ---------------------------------------------------
    comparisons = {}
    for group, items in cfg["comparisons"].items():
        comparisons[group] = []
        for c in items:
            d, lo, hi, n = paired(rows, c["a"], c["b"])
            comparisons[group].append(dict(a=c["a"], b=c["b"], diff=d, lo=lo, hi=hi, n=n))

    def cmp(a: str, b: str) -> dict:
        return next(c for g in comparisons.values() for c in g if c["a"] == a and c["b"] == b)

    # ---- per-variant spine load, reflex behaviour, walking flags ------------------------
    def calibration(path: Path) -> tuple[dict, dict]:
        cal = load_reflex_calibration(path) or {}
        src = REPO_ROOT / cal.get("source_run", "missing") / "summary.json"
        return cal, (json.loads(src.read_text()) if src.exists() else {})

    cal, cal_summary = calibration(REFLEX_CALIBRATION)
    cal2, cal2_summary = calibration(REFLEX_CALIBRATION_AMENDED)
    after = cfg["reflex_calibration"]["pushes"]["window_after_push_end_s"]
    spine, reflex = {}, {}
    for n, v in sweep.items():
        mine = [r for r in rows if r["variant"] == n]
        if v["mode"] == "rigid":
            continue
        tau = np.array([float(r["max_spine_torque"]) for r in mine])
        stall = v["actuator"]["stall"]
        spine[n] = dict(
            median_peak_torque=float(np.median(tau)),
            max_peak_torque=float(tau.max()),
            torque_limit=stall,
            share_at_torque_limit=float(np.mean(tau >= stall - 1e-9)),
            median_peak_deflection_deg=float(
                np.median([float(r["max_spine_deflection_deg"]) for r in mine])
            ),
        )
        if v["actuator"]["type"] != "reflex":
            continue
        delay = v["actuator"]["delay"]

        def detected(r, delay=delay):
            if r["spine_stiff_at_push"] == "True":
                return True
            lat = r["spine_trigger_latency"]
            return lat != "" and float(lat) - delay <= float(r["duration"]) + after + 1e-9

        lats = [float(r["spine_trigger_latency"]) for r in mine if r["spine_trigger_latency"]]
        lm = [r for r in loco if r["variant"] == n]
        fell = [r for r in mine if r["fell"] == "True"]
        reflex[n] = dict(
            pushes=len(mine),
            detected_in_window=sum(detected(r) for r in mine),
            detected_ever=sum(
                r["spine_stiff_at_push"] == "True" or int(r["spine_triggers_post"]) > 0
                for r in mine
            ),
            detected_in_window_by_impulse={
                j: [
                    sum(detected(r) for r in mine if r["impulse"] == j),
                    sum(r["impulse"] == j for r in mine),
                ]
                for j in sorted({r["impulse"] for r in mine}, key=float)
            },
            falls=len(fell),
            falls_detected_in_window=sum(detected(r) for r in fell),
            median_time_to_stiff_s=float(np.median(lats)) if lats else None,
            pre_push_false_triggers=sum(int(r["spine_triggers_pre"]) for r in mine),
            stiff_at_push=sum(r["spine_stiff_at_push"] == "True" for r in mine),
            walking_false_triggers=sum(int(r["spine_triggers"]) for r in lm),
            walking_runs=len(lm),
            walking_stiff_s=sum(float(r["spine_stiff_s"]) for r in lm),
        )

    flags = {}
    for n, v in sweep.items():
        if v["mode"] == "rigid":
            continue
        base = by["servo_locked" if v["mode"] == "locked" else "servo_active"]
        r, why = by[n], []
        if r["loco_falls"]:
            why.append(f"{r['loco_falls']} fall(s)")
        if r["trot_tilt"] - base["trot_tilt"] > 0.5:
            why.append(f"trot tilt +{r['trot_tilt'] - base['trot_tilt']:.2f}°")
        if r["trot_cot"] / base["trot_cot"] - 1 > 0.05:
            why.append(f"cost of transport +{(r['trot_cot'] / base['trot_cot'] - 1) * 100:.0f} %")
        if abs(r["turn_rate"] - 0.8) - abs(base["turn_rate"] - 0.8) > 0.05:
            why.append(f"turn rate {r['turn_rate']:.2f} vs {base['turn_rate']:.2f} rad/s")
        flags[n] = why

    # ---- decisions, exactly as pre-registered -------------------------------------------
    ladder = [("servo_k80", 80), ("servo_k160", 160), ("servo_k320", 320)]
    closes_at = next((kp for n, kp in ladder if _closed(cmp(n, "rigid"))), None)
    weld_closes = _closed(cmp("near_weld", "rigid"))
    if closes_at:
        stiff_verdict = f"The gap to the rigid body closes at kp {closes_at} (pre-registered rule)."
    elif weld_closes:
        stiff_verdict = (
            "No hardware stiffness (kp 80, 160, 320 at 1.5 N·m) closes the gap; the near-weld "
            "diagnostic does. The answer is above kp 320 and/or above 1.5 N·m."
        )
    else:
        stiff_verdict = (
            "The gap does not close: neither kp 80, 160 or 320 nor the near-weld diagnostic "
            "reaches the rigid body. Stiffness alone does not close the gap in this model."
        )

    def reflex_criteria(locked: str, both: list[str]) -> dict[str, bool]:
        return {
            "(i) better than always-soft kp 8": cmp(locked, "servo_locked")["lo"] > 0,
            "(ii) not worse than always-stiff kp 320": _closed(cmp(locked, "servo_k320")),
            "(iii) no falls and no false triggers when walking/turning": all(
                by[n]["loco_falls"] == 0 and reflex[n]["walking_false_triggers"] == 0 for n in both
            ),
        }

    crit = reflex_criteria("reflex_locked", groups["fix3_reflex"])
    crit2 = reflex_criteria("reflex2_locked", groups["fix3_amended"])
    oracle_matches_stiff = _closed(cmp("reflex_oracle_locked", "servo_k320"))
    mass_gone = (
        cmp("xm430", "xm430_no_mass")["lo"] <= 0 <= cmp("xm430", "xm430_no_mass")["hi"]
        and cmp("servo_plus_mass", "servo_locked")["lo"]
        <= 0
        <= cmp("servo_plus_mass", "servo_locked")["hi"]
    )
    decisions = dict(
        fix1_reproduction_passed=repro["passed"],
        fix1_mass_no_longer_helps=bool(mass_gone),
        fix2_closes_at_kp=closes_at,
        fix2_near_weld_closes=bool(weld_closes),
        fix2_verdict=stiff_verdict,
        fix3_criteria={k: bool(v) for k, v in crit.items()},
        fix3_working_fix=bool(all(crit.values())),
        fix3_amended_criteria={k: bool(v) for k, v in crit2.items()},
        fix3_amended_working_fix=bool(all(crit2.values())),
        fix3_oracle_as_good_as_always_stiff=bool(oracle_matches_stiff),
    )

    # ---- POST-HOC (decided after seeing the evaluation data; not pre-registered) ---------
    # The rigid_trunk_push diagnostic was pre-registered, comparing everything else against
    # it was not. No extra simulation: the same trials, a different reference.
    fixed = "rigid_trunk_push"
    vs_fixed = {n: paired(rows, n, fixed) for n in sweep if n != fixed}
    bug_by_cell = {
        f"{st} {d}": paired(rows, fixed, "rigid", state=st, direction=d)
        for st in ("stand", "trot")
        for d in ("left", "right", "forward", "backward")
    }
    fell = {n: {_key(r): r["fell"] for r in rows if r["variant"] == n} for n in sweep}

    def agreement(a: str, b: str) -> int:
        return sum(fell[a][k] == fell[b][k] for k in fell[a])

    weld_agree = dict(
        near_weld_vs_rigid_trunk_push=agreement("near_weld", fixed),
        near_weld_vs_rigid=agreement("near_weld", "rigid"),
        k320_strong_vs_servo_k320=agreement("k320_strong", "servo_k320"),
    )
    ladder_fixed = [("servo_stiff", 40), *ladder]
    closes_fixed = next((kp for n, kp in ladder_fixed if vs_fixed[n][2] >= 0.0), None)

    # ---- figure: one axis, rows grouped by fix ------------------------------------------
    sections = [
        ("Reference · reproduced exactly from the earlier sweep", groups["fix1_reproduce"][1:]),
        ("Fix 1 · the +50 g variants under mass-normalised pushes", groups["fix1_mass"]),
        ("Fix 2 · stiffer spine", groups["fix2_stiffness"]),
        (
            "Fix 3 · reflex spine (soft, stiff when pushed)",
            groups["fix3_reflex"] + groups["fix3_amended"] + groups["fix3_oracle"],
        ),
        ("Diagnostic · rigid body with the push bug fixed", groups["diagnostics"]),
    ]
    n_rows = sum(len(names) + 1 for _, names in sections)
    fig, ax = plt.subplots(figsize=(11.5, 0.34 * n_rows + 2.2))
    y, ticks, labels = 0.0, [], []
    for title, names in sections:
        ax.text(  # group heading, in the label column
            -0.012,
            y,
            title,
            transform=ax.get_yaxis_transform(),
            fontsize=9.5,
            color=INK,
            fontweight="bold",
            va="center",
            ha="right",
        )
        y += 1
        for n in names:
            r, v = by[n], sweep[n]
            d, lo, hi, _ = r["vs_rigid"]
            color = MODE_COLOR[v["mode"]]
            if n in old_vs_rigid:  # where the same hardware sat with fixed impulses
                od = old_vs_rigid[n][0] * 100
                ax.plot([od, d * 100], [y, y], color="#b0b5bd", lw=1.2, zorder=1)
                ax.plot(od, y, marker="D", ms=6, color="#8b919b", mfc="white", mew=1.5, zorder=2)
            ax.errorbar(
                d * 100,
                y,
                xerr=[[(d - lo) * 100], [(hi - d) * 100]],
                fmt=MODE_MARK[v["mode"]],
                color=color,
                ms=8,
                capsize=3,
                lw=1.6,
                mew=2,
                mfc="white" if v.get("diagnostic") else color,
                zorder=3,
            )
            ax.text(
                1.01,
                y,
                pp(r["vs_rigid"]),
                transform=ax.get_yaxis_transform(),
                fontsize=8.5,
                color=MUTED,
                va="center",
                ha="left",
                family="monospace",
            )
            ticks.append(y)
            labels.append(r["label"].replace(" (not hardware)", ""))
            y += 1
        y += 0.35
    ax.axvline(0, color=MODE_COLOR["rigid"], lw=1.5, zorder=0)
    x_fixed = by[fixed]["vs_rigid"][0] * 100
    ax.axvline(x_fixed, color=MODE_COLOR["rigid"], lw=1.0, alpha=0.45, zorder=0)
    ax.set_ylim(y - 0.6, -2.0)
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)
    ax.set_xlabel(
        "push survival minus the rigid body's, on identical pushes (percentage points, "
        "95 % paired CI)",
        fontsize=9,
        color=INK,
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c9cdd3")
    xl = ax.get_xlim()
    ax.text(
        0,
        -1.35,
        "rigid body as pushed \nin all earlier runs ",
        fontsize=8.5,
        color=INK,
        va="center",
        ha="right",
        linespacing=1.15,
    )
    ax.text(
        x_fixed,
        -1.35,
        "rigid body, push bug \nfixed (post-hoc reference) ",
        fontsize=8.5,
        color=INK,
        va="center",
        ha="right",
        linespacing=1.15,
    )
    ax.text(
        1.01,
        -1.35,
        "vs rigid, pp\n[95 % CI]",
        transform=ax.get_yaxis_transform(),
        fontsize=8.5,
        color=MUTED,
        va="center",
        ha="left",
        linespacing=1.15,
    )
    ax.set_xlim(xl)
    ax.legend(
        handles=[
            Line2D(
                [], [], color=MODE_COLOR["locked"], marker="s", ls="", ms=8, label="spine locked"
            ),
            Line2D(
                [], [], color=MODE_COLOR["active"], marker="^", ls="", ms=8, label="spine active"
            ),
            Line2D(
                [],
                [],
                color=MODE_COLOR["rigid"],
                marker="o",
                ls="",
                ms=8,
                mfc="white",
                mew=2,
                label="no spine joint",
            ),
            Line2D(
                [],
                [],
                color="#555",
                marker="s",
                ls="",
                ms=8,
                mfc="white",
                mew=2,
                label="hollow: diagnostic, not hardware",
            ),
            Line2D(
                [],
                [],
                color="#8b919b",
                marker="D",
                ls="",
                ms=6,
                mfc="white",
                mew=1.5,
                label="same variant with fixed impulses (earlier sweep)",
            ),
        ],
        frameon=False,
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.36, -0.075),
        ncol=3,
        handletextpad=0.3,
        columnspacing=1.4,
    )
    fig.suptitle(
        "Spine fixes: push survival relative to a rigid body",
        x=0.012,
        y=0.99,
        ha="left",
        fontsize=12,
        color=INK,
        fontweight="bold",
    )
    fig.text(
        0.012,
        0.956,
        f"MuJoCo, scripted control, {n_each:,} identical mass-normalised pushes per variant. "
        "Left of a line = falls more often than that rigid body.",
        ha="left",
        fontsize=9.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 0.9, 0.96))
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)

    # ---- report -------------------------------------------------------------------------
    L = [
        "# Spine fixes: mass-normalised pushes, stiffness ladder, reflex spine "
        "(MuJoCo, scripted control)",
        "",
        f"*Generated by `scripts/run_spine_fixes.py`; raw trials, manifest and summary in "
        f"`results/spine_fixes/{run.name}/`. Variants, comparisons and decision rules were "
        "written and committed before the run: `experiments/spine_fixes/config.yaml`. "
        f"{n_each:,} pushes per variant on the Milestone 7 grid, evaluation seeds 0-9, paired "
        "across variants. Outcome: did not fall. All differences are percentage points of "
        "survival with a 95 % paired bootstrap CI. Interpretation and anything post-hoc: "
        "`docs/experiments.md`, section 'Spine fixes'.*",
        "",
        "**Limits.** MuJoCo only; scripted (not learned) control; idealised actuator models (no "
        "thermal limits, friction, backlash on the new variants, or sensor noise); parameters "
        "marked est. in the config are estimates. The walking/turning check is 9 short runs per "
        "variant: a screen for side effects, not a measurement. No correction for multiple "
        "comparisons.",
        "",
        "![spine fixes](../figures/spine_fixes_survival.png)",
        "",
        "## Fix 1. Mass-normalised pushes",
        "",
        "Every push is scaled by robot mass / mass of the unmodified model, so a heavier variant "
        "gets the same velocity change instead of the same impulse.",
        "",
        f"**Reproduction gate: {'PASSED' if repro['passed'] else 'FAILED'}.** "
        f"{repro['identical']:,} of {repro['trials']:,} trials of the five variants without added "
        f"mass are identical to `{cfg['reference_run']}` in `fell` and `max_displacement` "
        "(stored values compared as exact strings).",
        "",
        "| Variant (no added mass) | Trials | Identical | Identical in every shared column "
        "| Push scale |",
        "|---|---|---|---|---|",
    ]
    for n, r in repro["variants"].items():
        L.append(
            f"| {by[n]['label']} | {r['trials']} | {r['identical']} | "
            f"{r['identical_in_every_shared_column']} | {r['scale_min']:.6f} |"
        )
    L += [
        "",
        "Variants that carry +50 g of motor mass (push scale "
        f"{next(iter(mass_rows.values()))['push_scale']:.4f}):",
        "",
        "| Variant | Fixed impulses, vs rigid (earlier sweep) | Mass-normalised, vs rigid "
        "| Trials whose outcome changed |",
        "|---|---|---|---|",
    ]
    for n in groups["fix1_mass"]:
        L.append(
            f"| {by[n]['label']} | {pp(old_vs_rigid[n])} | {pp(by[n]['vs_rigid'])} | "
            f"{mass_rows[n]['outcome_changed']} / {by[n]['n']} |"
        )
    L += [
        "",
        "| Pre-registered comparison (a − b) | Difference (pp) |",
        "|---|---|",
        *[
            f"| {by[c['a']]['label']} − {by[c['b']]['label']} | {_fmt_cmp(c)} |"
            for c in comparisons["fix1_mass"]
        ],
        "",
        "Rule: mass no longer helps if both (XM430 − XM430 without mass) and (kp 8 + mass − "
        f"kp 8) have CIs that include 0. **Result: {'yes' if mass_gone else 'no'}.**",
        "",
        "## Fix 2. How stiff does the spine need to be?",
        "",
        "Locked spine, bus-servo torque limit 1.5 N·m unless marked diagnostic; "
        "kd = 0.45·√(kp/40).",
        "",
        "| Spine | Survival | vs rigid (pp) | Stand sideways | Stand front/back | Trotting "
        "| Median peak spine deflection | Pushes that reach the torque limit |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in ["servo_locked", "servo_stiff", *groups["fix2_stiffness"]]:
        r = by[n]
        L.append(
            f"| {r['label']} | {pct(r['survival'])} | {pp(r['vs_rigid'])} | "
            f"{pct(r['stand_lateral'])} | {pct(r['stand_foreaft'])} | {pct(r['trot'])} | "
            f"{spine[n]['median_peak_deflection_deg']:.2f}° | "
            f"{pct(spine[n]['share_at_torque_limit'])} of {spine[n]['torque_limit']} N·m |"
        )
    L += [
        "",
        f"For reference the rigid body survives {pct(by['rigid']['survival'])} "
        f"[{by['rigid']['ci'][0] * 100:.1f}, {by['rigid']['ci'][1] * 100:.1f}].",
        "",
        "| Pre-registered comparison (a − b) | Difference (pp) |",
        "|---|---|",
        *[
            f"| {by[c['a']]['label']} − {by[c['b']]['label']} | {_fmt_cmp(c)} |"
            for c in comparisons["fix2_stiffness"]
        ],
        "",
        f"**Verdict (pre-registered rule: closed = CI includes 0 or lies above it).** "
        f"{stiff_verdict}",
        "",
        "**Read with the diagnostic below.** The rigid baseline these numbers are measured "
        "against was pushed slightly differently from every other variant (a bug). The rigid "
        f"body with that fixed sits at {pp(by[fixed]['vs_rigid'])} on this scale, which is where "
        "the stiffness ladder levels off. See the post-hoc section at the end.",
        "",
        "Hardware note (est.): a hobby servo's position loop typically reaches stall torque "
        "within a few degrees of error, about 30 N·m/rad for a 1.5 N·m servo. kp 80-320 "
        "therefore needs a servo whose position gain can be set (a 'smart' bus servo), and kp "
        "320 reaches 1.5 N·m at 0.27° of error, so above that the joint is torque-limited "
        "rather than stiff.",
        "",
        "## Fix 3. Reflex spine: soft normally, stiff when pushed",
        "",
    ]

    def calibration_lines(cal: dict, summ: dict, intro: str) -> list[str]:
        if not summ:
            return []
        sig, ch, rc = summ["signals"], summ["chosen"], summ["reflex_check"]
        out = [
            f"{intro} (`{cal['source_run']}/`):",
            "",
            "| Signal | Largest undisturbed | Threshold | Push peak, 10th pct | Separation "
            "| Tuning pushes detected | All-impulse sample detected |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, v in sig.items():
            mark = " **(chosen)**" if name == ch["signal"] else ""
            out.append(
                f"| `{name}`{mark} | {v['largest_undisturbed']:.3f} | {v['threshold']} | "
                f"{v['push_peak_p10']:.3f} | {v['separation']:.2f} | "
                f"{v['tuning_detected']}/{v['tuning_n']} | "
                f"{v['extended_detected']}/{v['extended_n']} |"
            )
        return out + [
            "",
            f"Chosen: `{ch['signal']}` > {ch['threshold']}. Check of the real reflex actuator on "
            f"tuning seeds: {rc['false_triggers_total']} false triggers in "
            f"{rc['undisturbed_runs']} undisturbed runs ({rc['undisturbed_falls']} falls); "
            f"{rc['tuning_detected_in_window'][0]}/{rc['tuning_detected_in_window'][1]} tuning "
            f"pushes and {rc['extended_detected_in_window'][0]}/"
            f"{rc['extended_detected_in_window'][1]} pushes of the all-impulse sample detected "
            f"by push end + {after} s.",
            "",
        ]

    def cmp_lines(group: str, head: str) -> list[str]:
        return [
            f"| {head} (a − b) | Difference (pp) |",
            "|---|---|",
            *[
                f"| {by[c['a']]['label']} − {by[c['b']]['label']} | {_fmt_cmp(c)} |"
                for c in comparisons[group]
            ],
            "",
        ]

    def criteria_lines(c: dict, what: str) -> list[str]:
        return [
            f"Criteria for 'a working fix', {what}:",
            "",
            *[f"- {k}: **{'met' if v else 'not met'}**" for k, v in c.items()],
            "",
            f"**Verdict: {'' if all(c.values()) else 'not '}a working fix by the pre-registered "
            "rule.**",
            "",
        ]

    L += [
        "Signals are idealised (no noise). Calibration uses tuning seeds only, with the rule "
        "written first: threshold = 1.5 × the largest value seen in undisturbed standing, "
        "trotting and turning; choose the signal with the largest separation (10th percentile "
        "of the tuning-push peaks ÷ largest undisturbed value). A separation below 1.5 means "
        "the threshold sits above a tenth of the pushes.",
        "",
        *calibration_lines(cal, cal_summary, "Pre-registered calibration, three candidates"),
        *calibration_lines(
            cal2,
            cal2_summary,
            "Amendment 1 (made after the calibration above and before any evaluation run): "
            "same rule, two more candidates, horizontal acceleration averaged over 50 and "
            "100 ms",
        ),
        "### Evaluation (seeds 0-9)",
        "",
        "| Reflex variant | Survival | Pushes detected by push end + "
        f"{after} s | Detected at any time | Falls detected in time | Median time to stiff "
        "| False triggers before the push | False triggers, walking/turning check |",
        "|---|---|---|---|---|---|---|---|",
    ]
    reflex_names = groups["fix3_reflex"] + groups["fix3_amended"] + groups["fix3_oracle"]
    for n in reflex_names:
        r = reflex[n]
        lat = r["median_time_to_stiff_s"]
        L.append(
            f"| {by[n]['label']} | {pct(by[n]['survival'])} | "
            f"{r['detected_in_window']}/{r['pushes']} "
            f"({pct(r['detected_in_window'] / r['pushes'])}) | "
            f"{r['detected_ever']}/{r['pushes']} | "
            f"{r['falls_detected_in_window']}/{r['falls']} | "
            f"{'—' if lat is None else f'{lat * 1000:.0f} ms'} | {r['pre_push_false_triggers']} "
            f"({r['stiff_at_push']} pushes began stiff) | "
            f"{r['walking_false_triggers']} in {r['walking_runs']} runs |"
        )
    L.append("")
    for n in (groups["fix3_reflex"][0], groups["fix3_amended"][0]):
        L += [
            f"Detected by push end + {after} s, by impulse ({by[n]['label']}): "
            + ", ".join(
                f"{j} N·s {a}/{b}"
                for j, (a, b) in reflex[n]["detected_in_window_by_impulse"].items()
            )
            + ".",
            "",
        ]
    L += [
        *cmp_lines("fix3_reflex", "Pre-registered comparison"),
        *criteria_lines(crit, "pre-registered reflex (three-candidate trigger)"),
        *cmp_lines("fix3_amended", "Amendment 1 comparison, re-calibrated trigger"),
        *criteria_lines(crit2, "amendment 1 reflex (re-calibrated trigger)"),
        *cmp_lines("fix3_oracle", "Amendment 1 comparison, perfect-detector diagnostic"),
        "Reading the oracle (rule written before the run): the perfect-detector reflex is "
        + (
            "as good as the always-stiff kp 320 spine (CI includes 0 or lies above it), so "
            "stiffening only during and 0.5 s after a push loses nothing, and any shortfall of "
            "the real triggers is a detection problem."
            if oracle_matches_stiff
            else "below the always-stiff kp 320 spine, so being soft until the push arrives "
            "loses something that no trigger can recover."
        ),
        "",
        "## All variants: push survival",
        "",
        *sweep_lib.survival_table(table),
        "",
        "## Walking and turning (3 seeds × 8 s each; no pushes)",
        "",
        *sweep_lib.locomotion_table(table),
        "",
        "Flags by the pre-registered rule (vs the kp 8 bus servo in the same mode: any fall, "
        "trot tilt +0.5°, cost of transport +5 %, turn rate 0.05 rad/s further from the "
        "command): "
        + ("; ".join(f"{by[n]['label']}: {', '.join(w)}" for n, w in flags.items() if w) or "none")
        + ".",
        "",
        "## Diagnostic: push-application bug in the rigid baseline",
        "",
        "Found while writing this experiment, before any evaluation run: the rigid model has no "
        "front segment, so the push split in `push.py` applies 1.8 % of the force to the last "
        "body in the model (the rear-right shank) instead of the trunk. Total force is "
        "unchanged. `rigid` keeps that behaviour so earlier results reproduce exactly; the "
        "pre-registered diagnostic row applies the whole push to the trunk. Models with a "
        "spine joint never had the bug.",
        "",
        "| Pre-registered comparison (a − b) | Difference (pp) |",
        "|---|---|",
        *[
            f"| {by[c['a']]['label']} − {by[c['b']]['label']} | {_fmt_cmp(c)} |"
            for c in comparisons["diagnostics"]
        ],
        "",
        "By state and push direction (a − b, pp): "
        + "; ".join(f"{k} {pp(v)}" for k, v in bug_by_cell.items())
        + ".",
        "",
        "## POST-HOC: every variant against the rigid body with the push bug fixed",
        "",
        "**Not pre-registered.** Decided after seeing the evaluation data, because the bug turned "
        "out to be worth about as much as the whole remaining gap. No new simulation: the same "
        "trials, with the diagnostic row as the reference instead of `rigid`. Treat as "
        "exploratory until the baseline is fixed and the comparison is pre-registered and rerun.",
        "",
        "| Variant | Survival | vs rigid as pushed in earlier runs (pre-registered) "
        "| vs rigid with the push bug fixed (post-hoc) |",
        "|---|---|---|---|",
        *[
            f"| {by[n]['label']} | {pct(by[n]['survival'])} | "
            f"{pp(by[n]['vs_rigid']) if n != 'rigid' else '—'} | {pp(vs_fixed[n])} |"
            for n in sweep
            if n != fixed
        ],
        "",
        f"The fixed rigid body survives {pct(by[fixed]['survival'])}. Read this way, the "
        "smallest locked stiffness whose CI includes 0 or lies above it is "
        + (f"kp {closes_fixed}" if closes_fixed else "none of those tested")
        + " (kp 40 was already in the earlier sweep; on the bus-servo ladder only kp 8 is clearly "
        "below). Consistency check: the near-weld joint, which should behave like a rigid body, "
        f"has the same fall/no-fall outcome as the fixed rigid body in "
        f"{weld_agree['near_weld_vs_rigid_trunk_push']:,} of {n_each:,} pushes, against "
        f"{weld_agree['near_weld_vs_rigid']:,} for the rigid body as pushed in earlier runs. "
        f"kp 320 with a 20 N·m limit has the same outcome as kp 320 at 1.5 N·m in "
        f"{weld_agree['k320_strong_vs_servo_k320']:,} of {n_each:,} pushes, so the 1.5 N·m limit "
        "decides no fall.",
    ]
    REPORT.write_text("\n".join(L) + "\n")
    summary = dict(
        run=run.name,
        table={r["variant"]: r for r in table},
        reproduction=repro,
        fix1_mass=dict(
            fixed_impulse_vs_rigid={n: list(v) for n, v in old_vs_rigid.items()}, **mass_rows
        ),
        comparisons=comparisons,
        spine_load=spine,
        reflex=reflex,
        reflex_calibration=cal,
        reflex_calibration_amended=cal2,
        walking_flags=flags,
        decisions=decisions,
        post_hoc=dict(
            note="not pre-registered: reference changed to rigid_trunk_push after seeing the data",
            vs_rigid_trunk_push={n: list(v) for n, v in vs_fixed.items()},
            rigid_trunk_push_minus_rigid_by_cell={k: list(v) for k, v in bug_by_cell.items()},
            outcome_agreement=weld_agree,
            closes_at_kp_vs_fixed_rigid=closes_fixed,
        ),
    )
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path, help="continue an interrupted run")
    ap.add_argument("--stability", action="store_true", help="numerical stability pre-check")
    ap.add_argument("--legacy-rigid-push", action="store_true", help=sweep_lib.LEGACY_HELP)
    args = ap.parse_args()
    cfg = load_yaml(FIXES_CONFIG)
    if args.stability:
        return stability(cfg)
    if args.analyze:
        analyze(args.analyze)
        return 0
    if not (REFLEX_CALIBRATION.exists() and REFLEX_CALIBRATION_AMENDED.exists()):
        raise SystemExit("run scripts/calibrate_reflex.py (and --amended) first")
    assert cfg["reuse_push_grid_from"] == str(PUSH.relative_to(REPO_ROOT))
    grid, sweep = load_yaml(PUSH), run_sweep(cfg)
    configs = {
        "spine_fixes": FIXES_CONFIG,
        "reflex_calibration": REFLEX_CALIBRATION,
        "reflex_calibration_amended": REFLEX_CALIBRATION_AMENDED,
        "sweep": SWEEP_CONFIG,
        "push_grid": PUSH,
        "locomotion": LOC,
        "simulation": REPO_ROOT / "configs" / "simulation.yaml",
    }
    if args.resume:
        run = args.resume
        counts: dict[str, int] = {}
        for r in sweep_lib.read_csv(run / "trials.csv"):
            counts[r["variant"]] = counts.get(r["variant"], 0) + 1
        loco_done = {r["variant"] for r in sweep_lib.read_csv(run / "locomotion.csv")}
        per_variant = len(sweep_lib.push_specs("rigid", sweep["rigid"], grid))
        if any(c != per_variant for c in counts.values()) or set(counts) != loco_done:
            raise SystemExit(f"cannot resume: a variant is partly written in {run}")
        sweep = {n: v for n, v in sweep.items() if n not in counts}
        start_run("spine_fixes_resume", 0, configs, run / f"resume-{time.strftime('%H%M%S')}")
    else:
        run = REPO_ROOT / "results" / "spine_fixes" / time.strftime("%Y%m%d-%H%M%S")
        start_run(
            "spine_fixes",
            0,
            configs,
            run,
            notes=f"mass_normalised={cfg['mass_normalised']}; evaluation seeds 0-9",
        )
    sweep_lib.run_variants(
        run,
        sweep,
        grid,
        args.processes,
        mass_normalised=cfg["mass_normalised"],
        append=bool(args.resume),
        legacy_rigid_push=args.legacy_rigid_push,
    )
    analyze(run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
