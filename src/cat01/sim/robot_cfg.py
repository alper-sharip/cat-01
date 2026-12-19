"""Isaac Lab ``ArticulationCfg`` for CAT-01, built from our configs.

STATUS: written against the Isaac Lab v3.0.0 source (Milestone 3) but NOT yet
run — there is no GPU host yet. Expect small fixes on first launch.

Every number comes from configs/robot.yaml (geometry, limits, stall torque,
speed) or configs/simulation.yaml (gains, armature, solver), via the
pure-Python helpers in ``cat01.description.joints`` and
``cat01.control.actuator``. Nothing is typed twice.

The URDF is spawned directly (``UrdfFileCfg``): Isaac Lab converts it to USD
on first use and caches it, so there is no separate conversion step to forget.

Both physics backends are configured (PhysX through Isaac Sim, and Newton),
following the pattern of Isaac Lab's own quadruped configs, so the backend
can be switched from the command line.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from cat01.config import REPO_ROOT, RobotSpec, load_robot_spec, load_yaml
from cat01.control.actuator import gains_from_config, spine_gains_from_config
from cat01.description import joints
from cat01.description.urdf import DEFAULT_URDF

SIM_CONFIG = REPO_ROOT / "configs" / "simulation.yaml"


def make_cat01_cfg(spec: RobotSpec | None = None, sim_cfg: dict | None = None) -> ArticulationCfg:
    spec = spec or load_robot_spec()
    sim_cfg = sim_cfg or load_yaml(SIM_CONFIG)
    gains = gains_from_config(sim_cfg)
    spine_gains = spine_gains_from_config(sim_cfg)
    spine_groups = {j.actuator for j in spec.spine_joints}
    physics = sim_cfg["physics"]

    actuators = {
        name: DCMotorCfg(
            joint_names_expr=group.joint_names_expr,
            saturation_effort=group.stall_torque,  # torque at zero speed
            actuator_velocity_limit=group.max_velocity,  # no-load speed
            actuator_effort_limit=group.stall_torque,  # clip = stall (see simulation.yaml)
            stiffness=(spine_gains if name in spine_groups else gains).kp,
            damping=(spine_gains if name in spine_groups else gains).kd,
            armature=gains.armature,
            friction=0.0,
        )
        for name, group in joints.actuator_groups(spec).items()
    }

    spawn_height = joints.standing_root_height(spec) + sim_cfg["spawn"]["drop_margin"]

    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(DEFAULT_URDF),
            fix_base=False,
            merge_fixed_joints=True,  # folds the head into the front segment
            make_instanceable=True,
            activate_contact_sensors=True,
            # Explicit actuators compute torques themselves, so the solver-side
            # joint drives must be passive.
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                target_type="none",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0, damping=0.0
                ),
            ),
            rigid_props=PhysxRigidBodyCfg(
                disable_gravity=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=[
                PhysxArticulationCfg(
                    enabled_self_collisions=physics["self_collisions"],
                    solver_position_iteration_count=physics["solver_position_iterations"],
                    solver_velocity_iteration_count=physics["solver_velocity_iterations"],
                ),
                NewtonArticulationCfg(self_collision_enabled=physics["self_collisions"]),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, spawn_height),
            joint_pos=joints.default_joint_positions(spec),
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.95,
        actuators=actuators,
    )
