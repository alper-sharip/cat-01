"""A thin, explicit MuJoCo environment for CAT-01.

No RL framework here: ``reset``, ``step(targets)``, ``state()``, ``push()``.
Each control step holds the joint targets for ``1 / control_hz`` seconds while
the DC-motor PD torque is recomputed every physics step — the same structure
Isaac Lab uses (decimation), so behaviour carries over.
"""

from __future__ import annotations

import math
from collections import deque

import mujoco
import numpy as np

from cat01.config import REPO_ROOT, RobotSpec, load_robot_spec, load_yaml
from cat01.control.actuator import dc_motor_torque, gains_from_config, spine_gains_from_config
from cat01.description import joints
from cat01.mujoco_sim.model import build_model, geom_ids
from cat01.sensors.state import RobotState

SIM_CONFIG = REPO_ROOT / "configs" / "simulation.yaml"
# Disturbance signals a reflex spine can trigger on (see ``Cat01MujocoEnv._update_signals``).
SIGNALS = ("spine_speed", "gyro_rp", "accel_h", "accel_h_50ms", "accel_h_100ms")
# s, averaging windows of the horizontal-acceleration signals. The 50 and 100 ms windows
# were added after the first reflex calibration (see experiments/spine_fixes/config.yaml).
ACCEL_WINDOWS = {"accel_h": 0.010, "accel_h_50ms": 0.050, "accel_h_100ms": 0.100}


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


class Cat01MujocoEnv:
    def __init__(
        self,
        condition: str = "active",
        spec: RobotSpec | None = None,
        sim_cfg: dict | None = None,
        timestep: float | None = None,
        legacy_spine_gains: bool = False,
    ):
        """``legacy_spine_gains``: hold the spine with the leg gains (kp 8), as every
        experiment up to Milestone 7 did, instead of ``actuators.spine`` (kp 40)."""
        self.spec = spec or load_robot_spec()
        self.cfg = sim_cfg or load_yaml(SIM_CONFIG)
        if timestep is not None:
            self.cfg = {**self.cfg, "mujoco": {**self.cfg["mujoco"], "timestep": timestep}}
        self.condition = condition
        self.model = build_model(self.spec, self.cfg, condition)
        self.data = mujoco.MjData(self.model)
        self.names = joints.joint_names(self.spec)
        self.n = len(self.names)

        # canonical index -> qpos/qvel address and actuator id (or -1 if removed)
        self._qadr = np.full(self.n, -1)
        self._dadr = np.full(self.n, -1)
        self._act = np.full(self.n, -1)
        for i, name in enumerate(self.names):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self._qadr[i] = self.model.jnt_qposadr[jid]
                self._dadr[i] = self.model.jnt_dofadr[jid]
                self._act[i] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        self.active_mask = self._act >= 0

        gains = gains_from_config(self.cfg)
        self.kp = np.full(self.n, gains.kp)
        self.kd = np.full(self.n, gains.kd)
        if not legacy_spine_gains:
            spine = spine_gains_from_config(self.cfg)
            self.kp[:2], self.kd[:2] = spine.kp, spine.kd  # spine yaw, spine pitch
        self.stall = np.zeros(self.n)
        self.vmax = np.zeros(self.n)
        for i, name in enumerate(self.names):
            act = self._actuator_spec(name)
            self.stall[i], self.vmax[i] = act.stall_torque, act.max_velocity

        self.geoms = geom_ids(self.model)
        self.dt = self.model.opt.timestep
        self.substeps = max(1, round(1.0 / (self.cfg["mujoco"]["control_hz"] * self.dt)))
        self.control_dt = self.substeps * self.dt
        self.fall_tilt = np.radians(self.cfg["mujoco"]["fall_tilt_deg"])
        self._tau = np.zeros(self.n)
        self._front = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "front_segment")
        self._root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rear_segment")
        self.spine_actuators = None  # None = the default DC-motor PD on the spine (as in M7)
        # Body signals: computed every physics step only if a spine actuator senses them
        # (ReflexServo) or a log is requested by setting ``signal_log = []``.
        self._sensing = False
        self.signal_log: list | None = None  # rows of (time, *SIGNALS)
        self.signals = dict.fromkeys(SIGNALS, 0.0)
        self._accel_steps = {k: max(1, round(w / self.dt)) for k, w in ACCEL_WINDOWS.items()}
        self._vel_hist: deque = deque(maxlen=max(self._accel_steps.values()) + 1)
        self.oracle = 0.0  # diagnostic "a push is happening" flag, set by the trial runner
        self.spine_peak_tau = 0.0  # N·m, largest |spine torque| since last zeroed by the caller
        self.spine_peak_q = 0.0  # rad, largest |spine angle| likewise

    def use_spine_variant(self, variant: dict) -> None:
        """Swap the spine hardware (experiments/spine_actuators/config.yaml entry).

        Changes only the two spine joints: their torque law, reflected armature,
        actuator range and, if the motors weigh more, the segment masses.
        """
        from cat01.control.spine_actuators import make_actuator

        if "actuator" not in variant or self.condition == "rigid":
            return
        self.spine_actuators = [make_actuator(variant["actuator"]) for _ in range(2)]
        self._sensing = any(hasattr(a, "sense") for a in self.spine_actuators)
        for i in (0, 1):
            self.model.dof_armature[self._dadr[i]] = variant["armature"]
            self.model.actuator_ctrlrange[self._act[i]] = (-20.0, 20.0)  # the model clips
        extra = variant.get("extra_mass_per_motor", 0.0)
        if extra and self._front < 0:
            raise ValueError("extra_mass_per_motor needs a two-segment trunk (not the rigid model)")
        if extra:
            # spine yaw motor sits in the front segment, pitch motor in the rear (mass budget)
            for body in (self._front, self._root):
                m = self.model.body_mass[body]
                self.model.body_inertia[body] *= (m + extra) / m
                self.model.body_mass[body] = m + extra
            mujoco.mj_setConst(self.model, self.data)

    def _actuator_spec(self, joint_name: str):
        for j in self.spec.spine_joints:
            if j.name == joint_name:
                return self.spec.actuators[j.actuator]
        for j in self.spec.legs.joints:
            if joint_name.endswith("_" + j.name):
                return self.spec.actuators[j.actuator]
        raise KeyError(joint_name)

    # ------------------------------------------------------------------ reset
    def default_pose(self) -> np.ndarray:
        pose = joints.default_joint_positions(self.spec)
        return np.array([pose[n] for n in self.names])

    def reset(
        self,
        q: np.ndarray | None = None,
        height: float | None = None,
        rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        drop: float | None = None,
    ) -> RobotState:
        """Place the robot. ``height`` defaults to standing height + drop margin."""
        mujoco.mj_resetData(self.model, self.data)
        q = self.default_pose() if q is None else np.asarray(q, dtype=float)
        if height is None:
            margin = self.cfg["spawn"]["drop_margin"] if drop is None else drop
            height = joints.standing_root_height(self.spec) + margin
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.asarray(rpy, dtype=float), "xyz")
        self.data.qpos[0:3] = [0.0, 0.0, height]
        self.data.qpos[3:7] = quat
        for i in range(self.n):
            if self._qadr[i] >= 0:
                self.data.qpos[self._qadr[i]] = q[i]
        self.data.xfrc_applied[:] = 0.0
        self._tau[:] = 0.0
        for a in self.spine_actuators or []:
            a.reset()
        self._vel_hist.clear()
        self.signals = dict.fromkeys(SIGNALS, 0.0)
        self.oracle = 0.0
        self.spine_peak_tau = self.spine_peak_q = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    # ------------------------------------------------------------------ step
    def _joint_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        q = np.zeros(self.n)
        qd = np.zeros(self.n)
        m = self.active_mask
        q[m] = self.data.qpos[self._qadr[m]]
        qd[m] = self.data.qvel[self._dadr[m]]
        return q, qd

    def _update_signals(self, qd: np.ndarray) -> dict[str, float]:
        """Idealised (noise-free) disturbance signals. Call exactly once per physics step.

        * ``spine_speed``  largest spine joint speed, rad/s (servo encoder).
        * ``gyro_rp``      roll/pitch rate of the root body, rad/s (IMU gyro, body frame).
        * ``accel_h``      horizontal acceleration of the root, m/s², averaged over 10 ms
                           (velocity change over the window / window; world frame, so
                           gravity never leaks in as it would on a real IMU).
        * ``accel_h_50ms``, ``accel_h_100ms``  the same over 50 and 100 ms: foot-strike
                           spikes average out, a sustained push does not.

        Also carries ``oracle`` (not a sensor): 1.0 while the trial runner says a push is
        being applied. Used only by the perfect-detector diagnostic.
        """
        v = self.data.qvel
        hist = self._vel_hist
        hist.append((float(v[0]), float(v[1])))
        self.signals = {
            "spine_speed": max(abs(float(qd[0])), abs(float(qd[1]))),
            "gyro_rp": math.hypot(float(v[3]), float(v[4])),
            "oracle": self.oracle,
        }
        x1, y1 = hist[-1]
        for key, steps in self._accel_steps.items():
            back = min(steps, len(hist) - 1)  # shorter window until the history fills
            x0, y0 = hist[-1 - back]
            self.signals[key] = math.hypot(x1 - x0, y1 - y0) / (back * self.dt) if back else 0.0
        if self.signal_log is not None:
            self.signal_log.append((float(self.data.time), *(self.signals[k] for k in SIGNALS)))
        return self.signals

    def step(self, targets: np.ndarray, kp: np.ndarray | None = None) -> RobotState:
        """Hold ``targets`` (14,) for one control period."""
        targets = np.asarray(targets, dtype=float)
        kp = self.kp if kp is None else kp
        m = self.active_mask
        for _ in range(self.substeps):
            q, qd = self._joint_arrays()
            tau = dc_motor_torque(q, qd, targets, kp, self.kd, self.stall, self.vmax)
            if self._sensing or self.signal_log is not None:
                self._update_signals(qd)
            if self.spine_actuators:
                for i, a in enumerate(self.spine_actuators):
                    if hasattr(a, "sense"):
                        a.sense(self.signals)
                    tau[i] = a.torque(q[i], qd[i], targets[i], self.dt)
            tau[~m] = 0.0
            self.spine_peak_tau = max(self.spine_peak_tau, abs(tau[0]), abs(tau[1]))
            self.spine_peak_q = max(self.spine_peak_q, abs(q[0]), abs(q[1]))
            self._tau = tau
            self.data.ctrl[self._act[m]] = tau[m]
            mujoco.mj_step(self.model, self.data)
        # mj_step leaves derived quantities (CoM, contacts) at the pre-step pose;
        # recompute them so state(), com() and contacts describe the current pose.
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def push(self, force_world: np.ndarray, body: str = "rear_segment") -> None:
        """Apply (or clear, with zeros) a constant external force at a body's CoM."""
        bid = self._root if body == "rear_segment" else self._front
        if bid < 0:
            raise ValueError(f"this model has no body {body!r} to push")
        self.data.xfrc_applied[:] = 0.0
        self.data.xfrc_applied[bid, :3] = force_world

    # ------------------------------------------------------------------ state
    def state(self) -> RobotState:
        d = self.data
        q, qd = self._joint_arrays()
        quat = d.qpos[3:7].copy()
        R = _quat_to_mat(quat)
        return RobotState(
            t=float(d.time),
            q=q,
            qd=qd,
            tau=self._tau.copy(),
            base_pos=d.qpos[0:3].copy(),
            base_quat=quat,
            base_lin_vel_b=R.T @ d.qvel[0:3],
            base_ang_vel_b=d.qvel[3:6].copy(),  # free-joint angular velocity is body-frame
            projected_gravity_b=R.T @ np.array([0.0, 0.0, -1.0]),
            foot_contact=self.foot_contacts(),
        )

    def _contact_pairs(self):
        for c in self.data.contact[: self.data.ncon]:
            yield c.geom1, c.geom2

    def foot_contacts(self) -> np.ndarray:
        floor, feet = self.geoms["floor"], self.geoms["feet"]
        on = np.zeros(4, dtype=bool)
        for g1, g2 in self._contact_pairs():
            other = g2 if g1 == floor else (g1 if g2 == floor else None)
            if other is not None:
                on |= feet == other
        return on

    def body_touches_ground(self) -> bool:
        floor, boxes = self.geoms["floor"], set(self.geoms["boxes"].tolist())
        for g1, g2 in self._contact_pairs():
            if (g1 == floor and g2 in boxes) or (g2 == floor and g1 in boxes):
                return True
        return False

    def fallen(self, state: RobotState | None = None) -> bool:
        s = state or self.state()
        return self.body_touches_ground() or s.tilt > self.fall_tilt

    def com(self) -> np.ndarray:
        """Whole-robot centre of mass in the world frame."""
        return self.data.subtree_com[self._root].copy()

    def mechanical_power(self) -> float:
        """Sum over joints of |tau * qd| (W) — used for energy estimates."""
        _, qd = self._joint_arrays()
        return float(np.sum(np.abs(self._tau * qd)))
