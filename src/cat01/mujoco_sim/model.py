"""Build the CAT-01 MuJoCo model from the generated URDF.

The URDF (assets/robot/cat01.urdf) stays the single robot description. Here
we only add what URDF can't express, using MuJoCo's ``MjSpec`` editing API:

* a free joint on the root, so the robot can fall and walk (MuJoCo otherwise
  welds a URDF's root link to the world);
* a floor, friction, colours, armature, and one torque motor per joint;
* for the *rigid* spine condition, the two spine joints are deleted, which
  welds the segments together with identical mass and inertia.
"""

from __future__ import annotations

import mujoco
import numpy as np

from cat01.config import RobotSpec
from cat01.description import joints
from cat01.description.urdf import DEFAULT_URDF

CONDITIONS = ("rigid", "locked", "active")
BODY_RGBA = [0.85, 0.55, 0.25, 1.0]
LEG_RGBA = [0.25, 0.25, 0.28, 1.0]
FOOT_RGBA = [0.9, 0.9, 0.9, 1.0]


def build_spec(spec: RobotSpec, sim_cfg: dict, condition: str = "active") -> mujoco.MjSpec:
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    mj = sim_cfg["mujoco"]
    s = mujoco.MjSpec.from_file(str(DEFAULT_URDF))
    s.modelname = f"cat01_{condition}"
    s.option.timestep = mj["timestep"]
    s.option.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{mj['integrator'].upper()}")
    s.option.gravity = sim_cfg["physics"]["gravity"]

    # The URDF parser turns on discardvisual, which would also drop the floor's
    # material. URDF visuals are already gone at this point, so turning it off
    # changes no geometry (checked: same 16 collision geoms).
    s.compiler.discardvisual = False
    s.body("rear_segment").add_freejoint(name="root")
    if condition == "rigid":
        for name in joints.spine_joint_names(spec):
            s.delete(s.joint(name))

    s.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    # Checkerboard floor (20 cm squares) so motion is visible in the viewer/videos.
    s.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=256,
        height=256,
        rgb1=[0.82, 0.84, 0.86],
        rgb2=[0.68, 0.71, 0.74],
    )
    mat = s.add_material(name="grid", texrepeat=[5, 5], texuniform=True, reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    s.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[20, 20, 0.1],
        material="grid",
    )
    for g in s.geoms:
        g.friction = [mj["friction"], 0.005, 0.0001]
        if g.type == mujoco.mjtGeom.mjGEOM_BOX:
            g.rgba = BODY_RGBA
        elif g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            g.rgba = LEG_RGBA
        elif g.type == mujoco.mjtGeom.mjGEOM_SPHERE:
            g.rgba = FOOT_RGBA

    armature = float(sim_cfg["actuators"]["armature"])
    for name in joints.joint_names(spec):
        if condition == "rigid" and name in joints.spine_joint_names(spec):
            continue
        j = s.joint(name)
        j.armature = armature
        j.damping = [0.0, 0.0, 0.0]  # MuJoCo 4: damping polynomial; passive damping off
        stall = _stall_for(spec, name)
        s.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gainprm=[1.0] + [0.0] * 9,
            ctrlrange=[-2 * stall, 2 * stall],  # we clip ourselves (DC-motor curve)
            ctrllimited=True,
        )
    return s


def _stall_for(spec: RobotSpec, joint_name: str) -> float:
    for j in spec.spine_joints:
        if j.name == joint_name:
            return spec.actuators[j.actuator].stall_torque
    for j in spec.legs.joints:
        if joint_name.endswith("_" + j.name):
            return spec.actuators[j.actuator].stall_torque
    raise KeyError(joint_name)


def build_model(spec: RobotSpec, sim_cfg: dict, condition: str = "active") -> mujoco.MjModel:
    return build_spec(spec, sim_cfg, condition).compile()


def geom_ids(model: mujoco.MjModel) -> dict[str, np.ndarray | int]:
    """Classify geoms: floor, the 4 foot spheres (leg order), body boxes."""
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    feet, boxes = [], []
    for leg in ("front_left", "front_right", "rear_left", "rear_right"):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_shank")
        sph = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
        ]
        feet.append(sph[0])
    boxes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    return {"floor": floor, "feet": np.array(feet), "boxes": np.array(boxes)}
