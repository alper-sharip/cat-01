"""Milestone 4: validate the MuJoCo model's physics and write a report.

Every number in the report is measured by this script; nothing is typed in.

    python scripts/validate_physics.py      # -> results/reports/m4_validation.md
"""

from __future__ import annotations

import json
import math
import time

import mujoco
import numpy as np

from cat01.config import REPO_ROOT, load_robot_spec, load_yaml
from cat01.control.controller import ScriptedController
from cat01.description import budget, joints
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import SIM_CONFIG, Cat01MujocoEnv
from cat01.utils.reproducibility import start_run

LOC = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")


def check_mass(spec) -> dict:
    env = Cat01MujocoEnv("active", legacy_spine_gains=True)
    m = env.model
    out = {"total_model": float(m.body_mass.sum()), "total_spec": spec.total_mass}
    for link in ("rear_segment", "front_segment", "front_left_thigh", "front_left_shank"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, link)
        key = link.split("_", 2)[-1] if link.startswith("front_left") else link
        expect = spec.link_mass(key)
        if link == "front_segment":
            expect += spec.link_mass("head")  # head is merged into the front segment
        out[link] = {"model": float(m.body_mass[bid]), "spec": expect}
    return out


def free_fall() -> dict:
    """No torques, dropped from 0.5 m.

    Compared with (a) the exact parabola z0 - g t^2/2 and (b) the discrete
    solution of MuJoCo's semi-implicit Euler, z0 - g dt^2 n(n+1)/2. (a) differs
    by the integrator's known first-order error g t dt / 2; (b) must match to
    round-off — that is the real test of the gravity/mass implementation.
    """
    env = Cat01MujocoEnv("active", legacy_spine_gains=True)
    env.reset(height=0.5)
    z0, dt = env.com()[2], env.dt
    err_cont = err_disc = 0.0
    n = 0
    while env.data.ncon == 0 and n < 125:
        env.data.ctrl[:] = 0.0
        mujoco.mj_step(env.model, env.data)
        mujoco.mj_forward(env.model, env.data)
        n += 1
        t = n * dt
        err_cont = max(err_cont, abs(env.com()[2] - (z0 - 0.5 * 9.81 * t * t)))
        err_disc = max(err_disc, abs(env.com()[2] - (z0 - 9.81 * dt * dt * n * (n + 1) / 2)))
    return {
        "duration_s": n * dt,
        "max_error_m": err_cont,
        "max_error_discrete_m": err_disc,
        "expected_first_order_m": 0.5 * 9.81 * n * dt * dt,
    }


def stand(condition: str, timestep: float | None = None, armature: float | None = None) -> dict:
    cfg = load_yaml(SIM_CONFIG)
    if armature is not None:
        cfg["actuators"]["armature"] = armature
    env = Cat01MujocoEnv(condition, sim_cfg=cfg, timestep=timestep, legacy_spine_gains=True)
    s = env.reset()
    tgt = env.default_pose()
    h, tilt, tau = [], [], []
    for _ in range(int(10 / env.control_dt)):
        s = env.step(tgt)
        if not np.all(np.isfinite(s.q)):
            return {"stable": False}
        if s.t > 2.0:
            h.append(s.base_pos[2])
            tilt.append(math.degrees(s.tilt))
            tau.append(np.abs(s.tau[2:]).max())
    exp = joints.standing_root_height(env.spec)
    return {
        "stable": True,
        "height_error_m": float(max(abs(np.array(h) - exp))),
        "max_tilt_deg": float(max(tilt)),
        "max_leg_torque_Nm": float(max(tau)),
        "fallen": env.fallen(s),
    }


def trot(condition="locked", vx=0.15, timestep=None, armature=None, secs=8.0) -> dict:
    cfg = load_yaml(SIM_CONFIG)
    if armature is not None:
        cfg["actuators"]["armature"] = armature
    env = Cat01MujocoEnv(condition, sim_cfg=cfg, timestep=timestep, legacy_spine_gains=True)
    ctl = ScriptedController(env.spec, condition, LOC)
    s = env.reset()
    T = env.control_dt
    for _ in range(int(1.0 / T)):
        s = env.step(ctl.compute(s, Command(), T))
    p0, t0, energy, tilts = env.com()[:2].copy(), s.t, 0.0, []
    for _ in range(int(secs / T)):
        s = env.step(ctl.compute(s, Command(vx=vx), T))
        if not np.all(np.isfinite(s.q)) or env.fallen(s):
            return {"ok": False}
        energy += env.mechanical_power() * T
        tilts.append(math.degrees(s.tilt))
    dist = float(np.linalg.norm(env.com()[:2] - p0))
    mass = float(env.model.body_mass.sum())
    return {
        "ok": True,
        "speed_mps": dist / (s.t - t0),
        "tilt_rms_deg": float(np.sqrt(np.mean(np.square(tilts)))),
        "cost_of_transport": energy / (mass * 9.81 * dist),
    }


def segment_clearance() -> dict:
    """Exact (MuJoCo) box-box distance at every combination of spine limits."""
    env = Cat01MujocoEnv("active", legacy_spine_gains=True)
    yaw_j, pitch_j = env.spec.spine_joints
    boxes = env.geoms["boxes"]
    worst = math.inf
    for yaw in (yaw_j.lower, 0.0, yaw_j.upper):
        for pitch in (pitch_j.lower, 0.0, pitch_j.upper):
            env.reset(height=0.5)
            q = env.default_pose()
            q[0], q[1] = yaw, pitch
            env.data.qpos[env._qadr[0]] = yaw
            env.data.qpos[env._qadr[1]] = pitch
            mujoco.mj_forward(env.model, env.data)
            fromto = np.zeros(6)
            d = mujoco.mj_geomDistance(
                env.model, env.data, int(boxes[0]), int(boxes[1]), 0.1, fromto
            )
            worst = min(worst, d)
    return {"min_box_distance_m": float(worst)}


def main() -> int:
    spec = load_robot_spec()
    out = REPO_ROOT / "results" / "reports"
    run = REPO_ROOT / "results" / "m4_validation" / time.strftime("%Y%m%d-%H%M%S")
    start_run(
        "m4_validation",
        0,
        {"robot": REPO_ROOT / "configs/robot.yaml", "simulation": SIM_CONFIG},
        run,
    )
    r = {
        "mass": check_mass(spec),
        "free_fall": free_fall(),
        "segment_clearance": segment_clearance(),
        "stand": {c: stand(c) for c in ("rigid", "locked", "active")},
        "dt_sensitivity": {
            dt: {"stand": stand("locked", timestep=dt), "trot": trot(timestep=dt)}
            for dt in (0.001, 0.002, 0.004)
        },
        "armature_sensitivity": {
            a: {"stand": stand("locked", armature=a), "trot": trot(armature=a)}
            for a in (0.0, 0.0025, 0.005, 0.01)
        },
        "budget_stand_knee_torque_Nm": next(
            x.knee_torque for x in budget.torque_table(spec) if x.case.name == "stand"
        ),
    }
    (run / "validation.json").write_text(json.dumps(r, indent=2, default=float) + "\n")

    st = r["stand"]
    lines = [
        "# Milestone 4 — Physics validation (MuJoCo)",
        "",
        f"*Generated by `scripts/validate_physics.py`; raw data and manifest in "
        f"`results/m4_validation/{run.name}/`. Backend: MuJoCo {mujoco.__version__}, "
        "scripted control.*",
        "",
        "## Model matches the spec",
        f"- Total mass: model {r['mass']['total_model']:.4f} kg vs spec "
        f"{r['mass']['total_spec']:.4f} kg",
        *[
            f"- {k}: model {v['model']:.4f} kg vs spec {v['spec']:.4f} kg"
            for k, v in r["mass"].items()
            if isinstance(v, dict)
        ],
        f"- Passive free fall ({r['free_fall']['duration_s']:.3f} s): CoM vs the "
        f"integrator's discrete solution: max error "
        f"{r['free_fall']['max_error_discrete_m'] * 1e9:.3f} nm. Vs the continuous parabola: "
        f"{r['free_fall']['max_error_m'] * 1000:.2f} mm, equal to Euler's expected "
        f"first-order error ½·g·t·Δt = {r['free_fall']['expected_first_order_m'] * 1000:.2f} mm",
        f"- Body segments at all 9 spine-limit corners: minimum box distance "
        f"{r['segment_clearance']['min_box_distance_m'] * 1000:.2f} mm (> 0 = no collision)",
        "",
        "## Standing (10 s, last 8 s measured)",
        "| Condition | Height error | Max tilt | Max leg torque | Fallen |",
        "|---|---|---|---|---|",
        *[
            f"| {c} | {v['height_error_m'] * 1000:.1f} mm | {v['max_tilt_deg']:.2f}° | "
            f"{v['max_leg_torque_Nm']:.3f} N·m | {v['fallen']} |"
            for c, v in st.items()
        ],
        "",
        f"Milestone-1 hand budget for standing knee torque: "
        f"{r['budget_stand_knee_torque_Nm']:.3f} N·m.",
        "",
        "## Time-step sensitivity (locked spine)",
        "| dt | Stand height err | Trot speed (cmd 0.15) | Trot tilt RMS | Cost of transport |",
        "|---|---|---|---|---|",
    ]
    for dt, v in r["dt_sensitivity"].items():
        t = v["trot"]
        lines.append(
            f"| {dt} s | {v['stand']['height_error_m'] * 1000:.1f} mm | "
            + (
                f"{t['speed_mps']:.3f} m/s | {t['tilt_rms_deg']:.2f}° | "
                f"{t['cost_of_transport']:.2f} |"
                if t["ok"]
                else "fell | – | – |"
            )
        )
    lines += [
        "",
        "## Armature sensitivity (locked spine, dt = 0.002 s)",
        "| Armature (kg·m²) | Stand | Trot speed | Trot tilt RMS | Cost of transport |",
        "|---|---|---|---|---|",
    ]
    for a, v in r["armature_sensitivity"].items():
        sd, t = v["stand"], v["trot"]
        stand_txt = (
            f"stable, err {sd['height_error_m'] * 1000:.1f} mm"
            if sd["stable"]
            else "**unstable (NaN)**"
        )
        trot_txt = (
            f"{t['speed_mps']:.3f} m/s | {t['tilt_rms_deg']:.2f}° | {t['cost_of_transport']:.2f} |"
            if t.get("ok")
            else "failed | – | – |"
        )
        lines.append(f"| {a} | {stand_txt} | {trot_txt}")
    (out / "m4_validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
