"""Milestone 3: spawn CAT-01 on flat ground and hold the standing pose.

STATUS: written against Isaac Lab v3.0.0 but NOT yet run (no GPU host yet).

Run on the GPU host, from the repo root, inside the Isaac Lab environment:

    python scripts/launch_sim.py --headless --check           # pass/fail acceptance test
    python scripts/launch_sim.py --physics newton_mjwarp ...  # try the Newton backend
    python scripts/launch_sim.py --livestream 2               # view from the Mac (WebRTC)

What it does: drops the robot from just above standing height, commands the
nominal standing pose with the PD actuators, and measures whether it stays
up. With ``--check`` it writes results/m3_stand/<run>/ (manifest.json +
summary.json) and exits non-zero if the acceptance criteria in
configs/simulation.yaml fail. Every printed number comes from the simulator.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.version import standalone_importers_available

parser = argparse.ArgumentParser(description="Spawn CAT-01 and hold the standing pose.")
parser.add_argument("--physics", default=None, help="isaacsim_physx (default) or newton_mjwarp")
parser.add_argument("--check", action="store_true", help="run the M3 acceptance test and exit")
parser.add_argument("--seed", type=int, default=0)
add_launcher_args(parser)
args_cli = parser.parse_args()

# --- everything below needs the simulator runtime -------------------------
import isaaclab.sim as sim_utils  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.physics import PhysicsCfg  # noqa: E402

from cat01.config import REPO_ROOT, load_robot_spec, load_yaml  # noqa: E402
from cat01.description import joints  # noqa: E402
from cat01.sim.robot_cfg import SIM_CONFIG, make_cat01_cfg  # noqa: E402
from cat01.utils.reproducibility import start_run  # noqa: E402


def tilt_deg(projected_gravity: torch.Tensor) -> float:
    """Angle between body z and world up, from gravity seen in the body frame."""
    gz = float(-projected_gravity[0, 2].clamp(-1.0, 1.0))
    return math.degrees(math.acos(gz))


def main() -> int:
    spec = load_robot_spec()
    sim_yaml = load_yaml(SIM_CONFIG)
    phys = sim_yaml["physics"]
    acc = sim_yaml["acceptance"]
    args_cli.physics = args_cli.physics or phys["backend"]
    # The URDF importer needs Kit unless the standalone importer wheel is present.
    args_cli.require_kit = not standalone_importers_available()

    out = REPO_ROOT / "results" / "m3_stand" / time.strftime("%Y%m%d-%H%M%S")
    if args_cli.check:  # seed + manifest BEFORE simulating, so the run is traceable
        start_run(
            "m3_stand",
            args_cli.seed,
            {"robot": REPO_ROOT / "configs" / "robot.yaml", "simulation": SIM_CONFIG},
            out,
        )

    with launch_simulation(PhysicsCfg(), args_cli) as physics_cfg:
        sim_cfg = sim_utils.SimulationCfg(
            device=args_cli.device,
            dt=phys["dt"],
            gravity=tuple(phys["gravity"]),
            physics=physics_cfg,
        )
        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view((0.6, -0.6, 0.35), (0.0, 0.0, 0.1))

        g = sim_yaml["ground"]
        ground = sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(
                static_friction=g["static_friction"],
                dynamic_friction=g["dynamic_friction"],
                restitution=g["restitution"],
            )
        )
        ground.func("/World/defaultGroundPlane", ground)
        light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8))
        light.func("/World/Light", light)

        robot_cfg = make_cat01_cfg(spec, sim_yaml)
        robot_cfg.prim_path = "/World/CAT01"
        robot = Articulation(cfg=robot_cfg)
        sim.reset()

        # Sanity: the simulator must see exactly our 14 joints.
        expected = set(joints.joint_names(spec))
        missing, extra = expected - set(robot.joint_names), set(robot.joint_names) - expected
        if missing or extra:
            print(f"[CAT-01] joint mismatch. missing={sorted(missing)} extra={sorted(extra)}")
            return 1
        print(f"[CAT-01] spawned with {robot.num_joints} joints, {robot.num_bodies} bodies")

        target = robot.data.default_joint_pos.torch.clone()
        dt = sim.get_physics_dt()
        settle_steps = int(acc["settle_time"] / dt)
        total_steps = settle_steps + int(acc["hold_time"] / dt)
        expected_h = joints.standing_root_height(spec)
        worst_h, worst_tilt, max_tau = 0.0, 0.0, 0.0
        step = 0
        t0 = time.time()
        while sim.is_running():
            robot.actuators.target_command.set_position_index(value=target)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
            step += 1
            if step > settle_steps:
                h = float(robot.data.root_pos_w.torch[0, 2])
                worst_h = max(worst_h, abs(h - expected_h))
                worst_tilt = max(worst_tilt, tilt_deg(robot.data.projected_gravity_b.torch))
                max_tau = max(max_tau, float(robot.data.applied_torque.torch.abs().max()))
            if step % int(1.0 / dt) == 0:
                h = float(robot.data.root_pos_w.torch[0, 2])
                print(
                    f"[CAT-01] t={step * dt:5.1f}s  root z={h:.4f} m (expect {expected_h:.4f})  "
                    f"tilt={tilt_deg(robot.data.projected_gravity_b.torch):4.1f} deg"
                )
            if args_cli.check and step >= total_steps:
                break

        if not args_cli.check:
            return 0

        passed = worst_h <= acc["max_height_error"] and worst_tilt <= acc["max_tilt_deg"]
        summary = {
            "passed": passed,
            "physics_backend": args_cli.physics,
            "expected_root_height_m": expected_h,
            "worst_height_error_m": worst_h,
            "worst_tilt_deg": worst_tilt,
            "max_applied_torque_Nm": max_tau,
            "sim_seconds": step * dt,
            "wall_seconds": time.time() - t0,
            "criteria": acc,
        }
        Path(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[CAT-01] {'PASS' if passed else 'FAIL'}: {json.dumps(summary)}")
        print(f"[CAT-01] results written to {out}")
        return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
