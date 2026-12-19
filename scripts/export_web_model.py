"""Export the MuJoCo models and controller parameters used by the browser simulator (web/).

python scripts/export_web_model.py      # writes web/cat01_*.xml and web/params.json
"""

from __future__ import annotations

import json

import mujoco

from cat01.config import REPO_ROOT, load_robot_spec, load_yaml
from cat01.description import joints
from cat01.kinematics.body import hip_in_segment
from cat01.mujoco_sim.env import Cat01MujocoEnv
from cat01.mujoco_sim.model import build_spec
from cat01.spine.controllers import ActiveSpineGains

WEB = REPO_ROOT / "web"


def main() -> int:
    spec = load_robot_spec()
    sim = load_yaml(REPO_ROOT / "configs" / "simulation.yaml")
    loc = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
    models = {}
    for cond in ("active", "rigid"):
        xml = build_spec(spec, sim, cond).to_xml()
        (WEB / f"cat01_{cond}.xml").write_text(xml)
        m = mujoco.MjModel.from_xml_string(xml)
        env = Cat01MujocoEnv(cond)
        assert m.nq == env.model.nq and abs(m.body_mass.sum() - env.model.body_mass.sum()) < 1e-9
        models[cond] = dict(
            qadr=env._qadr.tolist(),
            dadr=env._dadr.tolist(),
            act=env._act.tolist(),
            feet=env.geoms["feet"].tolist(),
            boxes=env.geoms["boxes"].tolist(),
            floor=int(env.geoms["floor"]),
            front=int(env._front),
            root=int(env._root),
            nq=m.nq,
            nv=m.nv,
            ngeom=m.ngeom,
            xml_bytes=len(xml),
        )
    env = Cat01MujocoEnv("active")
    g = ActiveSpineGains.from_config()
    params = dict(
        joint_names=joints.joint_names(spec),
        default_pose=env.default_pose().tolist(),
        standing_height=joints.standing_root_height(spec),
        drop_margin=sim["spawn"]["drop_margin"],
        timestep=sim["mujoco"]["timestep"],
        control_hz=sim["mujoco"]["control_hz"],
        fall_tilt_deg=sim["mujoco"]["fall_tilt_deg"],
        kp=sim["actuators"]["kp"],
        kd=sim["actuators"]["kd"],
        spine_kp=float(env.kp[0]),
        spine_kd=float(env.kd[0]),
        stall=env.stall.tolist(),
        vmax=env.vmax.tolist(),
        legs=dict(
            names=list(spec.legs.names),
            thigh=spec.legs.thigh_length,
            shank=spec.legs.shank_length,
            hip_offset=spec.legs.hip_offset_y,
            nominal_height=spec.legs.nominal_stance_height,
            knee_dir=spec.legs.knee_direction,
            hips=[hip_in_segment(spec, n).tolist() for n in spec.legs.names],
        ),
        spine_limits=[[j.lower, j.upper] for j in spec.spine_joints],
        gait=dict(trot=loc["trot"], walk=loc["walk"]),
        active_gains=dict(
            k_turn=g.k_turn, k_lat=g.k_lat, k_pitch_rate=g.k_pitch_rate, tau_filter=g.tau_filter
        ),
        models=models,
        mass=float(env.model.body_mass.sum()),
    )
    (WEB / "params.json").write_text(json.dumps(params, indent=1) + "\n")
    print(f"wrote {WEB}/cat01_active.xml, cat01_rigid.xml, params.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
