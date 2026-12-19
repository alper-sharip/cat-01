"""Milestones 5-6: measure every scripted behaviour under each spine condition.

For each (condition, command, seed): settle 1 s, run the command for 10 s on
ground with randomised friction (0.6-1.0), and measure speed and turn-rate
tracking, body tilt, falls and cost of transport. Also: recovery from a
collapsed posture (limp legs -> scripted stand-up).

    python scripts/evaluate_locomotion.py   # -> results/reports/m5_m6_locomotion.md
"""

from __future__ import annotations

import csv
import math
import time

import numpy as np

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.description import joints
from cat01.kinematics import leg as legk
from cat01.locomotion.behaviors import JointTrajectory
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import SIM_CONFIG, Cat01MujocoEnv
from cat01.spine.controllers import ActiveSpineGains
from cat01.utils.reproducibility import start_run

LOC = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
CONDITIONS = ("rigid", "locked", "active")
SEEDS = range(5)
COMMANDS = {
    "trot 0.10 m/s": Command(vx=0.10),
    "trot 0.15 m/s": Command(vx=0.15),
    "trot 0.25 m/s": Command(vx=0.25),
    "reverse 0.15 m/s": Command(vx=-0.15),
    "turn left 0.8 rad/s": Command(yaw_rate=0.8),
    "turn right 0.8 rad/s": Command(yaw_rate=-0.8),
    "trot 0.15 + turn 0.5": Command(vx=0.15, yaw_rate=0.5),
    "walk 0.06 m/s": Command(vx=0.06, gait="walk"),
    "crouched trot 0.10 (h=0.09)": Command(vx=0.10, height=0.09),
}


# The M5/M6 report was made with the first active law (turn assist on) and the kp 8 spine.
# Pinned here so the report reproduces; the current defaults are law v2 and kp 40.
M5_M6_GAINS = ActiveSpineGains(k_turn=0.3, k_lat=-0.3, k_pitch_rate=0.0)


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def make_env(condition, seed):
    env = Cat01MujocoEnv(condition, legacy_spine_gains=True)  # M5/M6 ran the kp 8 spine
    mu = float(np.random.default_rng(seed).uniform(0.6, 1.0))
    env.model.geom_friction[:, 0] = mu
    return env, mu


def run_command(condition, name, cmd, seed, secs=10.0):
    env, mu = make_env(condition, seed)
    ctl = ScriptedController(env.spec, condition, LOC, spine_gains=M5_M6_GAINS)
    T = env.control_dt
    s = env.reset()
    for _ in range(int(1.0 / T)):
        s = env.step(ctl.compute(s, Command(height=cmd.height), T))
    p0, t0 = env.com()[:2].copy(), s.t
    yaws, tilts, energy, fell = [yaw_of(s.base_quat)], [], 0.0, False
    path, last = 0.0, p0.copy()
    for _ in range(int(secs / T)):
        s = env.step(ctl.compute(s, cmd, T))
        energy += env.mechanical_power() * T
        now = env.com()[:2]
        path += float(np.linalg.norm(now - last))
        last = now.copy()
        yaws.append(yaw_of(s.base_quat))
        tilts.append(math.degrees(s.tilt))
        if env.fallen(s):
            fell = True
            break
    dur = s.t - t0
    d = env.com()[:2] - p0
    h0 = yaws[0]
    forward = d @ np.array([math.cos(h0), math.sin(h0)]) / dur
    yaw_rate = (np.unwrap(yaws)[-1] - yaws[0]) / dur
    # CoT only means something for travelling commands (not turning in place)
    travelling = abs(cmd.vx) > 0 and path > 0.05
    cot = energy / (env.model.body_mass.sum() * 9.81 * path) if travelling else float("nan")
    speed = forward if cmd.yaw_rate == 0 else path / dur  # path speed when turning
    return dict(
        condition=condition,
        command=name,
        seed=seed,
        friction=mu,
        fell=fell,
        cmd_vx=cmd.vx,
        vx=speed,
        cmd_yaw_rate=cmd.yaw_rate,
        yaw_rate=yaw_rate,
        tilt_rms_deg=float(np.sqrt(np.mean(np.square(tilts)))),
        tilt_max_deg=float(max(tilts)),
        power_W=energy / dur,
        cost_of_transport=cot,
    )


def stand_up(condition, seed):
    env, mu = make_env(condition, seed)
    s = env.reset(height=0.16)
    limp = env.kp.copy()
    limp[2:] = 0.0
    kd = env.kd.copy()
    env.kd[2:] = 0.02
    for _ in range(int(2 / env.control_dt)):
        s = env.step(env.default_pose(), kp=limp)
    env.kd = kd
    crouch = env.default_pose()
    for i, name in enumerate(env.spec.legs.names):
        g = legk.LegGeometry.from_spec(env.spec, name)
        crouch[2 + 3 * i : 5 + 3 * i] = legk.inverse(
            g, np.array([0, g.side * g.hip_offset, -0.055]), clamp=True
        )
    traj = JointTrajectory(s.q, [crouch, env.default_pose()], [1.0, 1.5])
    while not traj.done:
        s = env.step(traj.step(env.control_dt))
    for _ in range(50):
        s = env.step(env.default_pose())
    err = abs(s.base_pos[2] - joints.standing_root_height(env.spec))
    return dict(
        condition=condition,
        seed=seed,
        success=bool(err < 0.015 and not env.fallen(s)),
        height_error_m=float(err),
    )


def main() -> int:
    run = REPO_ROOT / "results" / "m5_m6_locomotion" / time.strftime("%Y%m%d-%H%M%S")
    start_run(
        "m5_m6_locomotion",
        0,
        {
            "locomotion": REPO_ROOT / "configs/locomotion.yaml",
            "simulation": SIM_CONFIG,
            "spine": REPO_ROOT / "configs/spine_conditions.yaml",
        },
        run,
    )
    rows = [
        run_command(c, n, cmd, seed)
        for n, cmd in COMMANDS.items()
        for c in CONDITIONS
        for seed in SEEDS
    ]
    ups = [stand_up(c, seed) for c in CONDITIONS for seed in SEEDS]
    for name, data in (("locomotion.csv", rows), ("stand_up.csv", ups)):
        with open(run / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    def agg(cmd, cond, key):
        v = [r[key] for r in rows if r["command"] == cmd and r["condition"] == cond]
        v = [x for x in v if np.isfinite(x)]
        return (np.mean(v), np.std(v)) if v else (float("nan"), 0.0)

    lines = [
        "# Milestones 5–6 — Scripted locomotion across spine conditions (MuJoCo)",
        "",
        f"*Generated by `scripts/evaluate_locomotion.py`; raw rows and manifest in "
        f"`results/m5_m6_locomotion/{run.name}/`. {len(SEEDS)} seeds per cell (ground "
        "friction 0.6–1.0), 10 s per run. Mean ± SD across seeds. Scripted control; "
        "the active spine here uses only its turn-assist term (no disturbance).*",
        "",
        "Speed is along the heading for straight commands and along the path for turning ones. "
        "Cost of transport = mechanical energy / (m·g·distance), travelling commands only.",
        "",
        "| Command | Condition | Falls | Speed (m/s) | Turn rate (rad/s) | Tilt RMS (°) "
        "| Power (W) | Cost of transport |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in COMMANDS:
        for c in CONDITIONS:
            falls = sum(r["fell"] for r in rows if r["command"] == name and r["condition"] == c)
            vx, yr, tr, pw, cot = (
                agg(name, c, k)
                for k in ("vx", "yaw_rate", "tilt_rms_deg", "power_W", "cost_of_transport")
            )
            cot_txt = f"{cot[0]:.2f} ± {cot[1]:.2f}" if np.isfinite(cot[0]) else "–"
            lines.append(
                f"| {name} | {c} | {falls}/{len(SEEDS)} | {vx[0]:+.3f} ± {vx[1]:.3f} | "
                f"{yr[0]:+.3f} ± {yr[1]:.3f} | {tr[0]:.2f} ± {tr[1]:.2f} | "
                f"{pw[0]:.2f} ± {pw[1]:.2f} | {cot_txt} |"
            )
    lines += [
        "",
        "## Recovery from a collapsed posture (limp legs → scripted stand-up)",
        "",
        "| Condition | Success | Mean final height error |",
        "|---|---|---|",
    ]
    for c in CONDITIONS:
        u = [x for x in ups if x["condition"] == c]
        lines.append(
            f"| {c} | {sum(x['success'] for x in u)}/{len(u)} | "
            f"{np.mean([x['height_error_m'] for x in u]) * 1000:.1f} mm |"
        )
    (REPO_ROOT / "results" / "reports" / "m5_m6_locomotion.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
