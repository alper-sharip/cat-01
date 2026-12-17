"""Spine actuator models for the actuator sweep (pure NumPy).

Each model turns (joint angle q, joint velocity qd, target angle) into the
torque applied at the spine joint, once per physics step. Some keep internal
state (the series-elastic actuator's motor), so call ``reset()`` per trial.

All parameters live in ``experiments/spine_actuators/config.yaml``; values not
taken from a datasheet are marked as estimates there.

* ``PDServo``   geared servo under position control: PD + DC-motor torque-speed
                curve (as in Isaac Lab's DCMotor), optional gear backlash.
                Also used for a backdrivable (QDD) motor: same law, but low
                reflected inertia, higher speed and a different torque limit.
* ``SeriesElastic``  a geared servo driving the joint through a torsion spring.
                The motor is its own small dynamic system (inertia J), so
                the joint only ever feels the spring.
* ``PassiveSpring``  no motor: a spring and damper pulling the spine straight.
* ``ReflexServo``    a servo that is soft in normal use and switches to stiff gains
                for a fixed hold time when a disturbance signal (joint speed, gyro
                rate or body acceleration, supplied by the simulator) crosses a
                threshold. Parameters: ``experiments/spine_fixes/config.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cat01.control.actuator import dc_motor_torque


@dataclass
class PDServo:
    kp: float
    kd: float
    stall: float
    vmax: float
    backlash_rad: float = 0.0  # total free play; the motor engages outside +/- half of it

    def reset(self) -> None:
        pass

    def torque(self, q: float, qd: float, target: float, dt: float) -> float:
        err = target - q
        half = self.backlash_rad / 2
        if abs(err) <= half:  # inside the gear play: the motor drives nothing
            return 0.0
        err -= np.sign(err) * half
        # PD on the engaged error; the torque-speed curve is applied by dc_motor_torque
        return float(
            dc_motor_torque(target - err, qd, target, self.kp, self.kd, self.stall, self.vmax)
        )


@dataclass
class SeriesElastic:
    spring_k: float  # N·m/rad
    spring_d: float  # N·m·s/rad, damping across the spring
    motor_kp: float
    motor_kd: float
    motor_inertia: float  # kg·m², reflected to the output
    stall: float
    vmax: float
    theta: float = field(default=0.0, init=False)  # motor output angle
    omega: float = field(default=0.0, init=False)
    last_deflection: float = field(default=0.0, init=False)

    def reset(self, q0: float = 0.0) -> None:
        self.theta, self.omega, self.last_deflection = q0, 0.0, 0.0

    def torque(self, q: float, qd: float, target: float, dt: float) -> float:
        spring = self.spring_k * (self.theta - q) + self.spring_d * (self.omega - qd)
        motor = float(
            dc_motor_torque(
                self.theta, self.omega, target, self.motor_kp, self.motor_kd, self.stall, self.vmax
            )
        )
        # semi-implicit Euler for the motor side (stable for these parameters; see tests)
        self.omega += dt * (motor - spring) / self.motor_inertia
        self.theta += dt * self.omega
        self.last_deflection = self.theta - q
        return float(spring)


@dataclass
class PassiveSpring:
    k: float
    d: float

    def reset(self) -> None:
        pass

    def torque(self, q: float, qd: float, target: float, dt: float) -> float:
        return float(-self.k * q - self.d * qd)  # ignores the target: there is no motor


_EPS = 1e-9  # s; the reflex clock is a sum of float time steps


@dataclass
class ReflexServo:
    """Soft PD servo that stiffens for ``hold`` seconds when it senses a disturbance.

    Call ``sense(signals)`` once per physics step *before* ``torque``. When the chosen
    signal exceeds ``threshold`` while the servo is idle, that is one **trigger**:
    stiff gains engage ``delay`` seconds later (detection + communication latency)
    and stay on for ``hold`` seconds. Every further above-threshold sample while
    armed or stiff is a re-trigger: it only pushes the release time back to
    ``now + delay + hold``. The torque limit is the same motor curve in both states.
    """

    soft_kp: float
    soft_kd: float
    stiff_kp: float
    stiff_kd: float
    stall: float
    vmax: float
    signal: str  # key of the body-signal dict supplied by the simulator
    threshold: float
    delay: float = 0.01  # s
    hold: float = 0.5  # s
    t: float = field(default=0.0, init=False)  # own clock, advanced by torque()
    triggers: int = field(default=0, init=False)  # idle -> armed transitions
    retrigger_samples: int = field(default=0, init=False)  # above-threshold samples while on
    stiff_time: float = field(default=0.0, init=False)  # s spent on stiff gains
    last_trigger_t: float | None = field(default=None, init=False)
    _on_at: float = field(default=float("inf"), init=False)
    _off_at: float = field(default=float("-inf"), init=False)

    def reset(self) -> None:
        self.t, self.triggers, self.retrigger_samples, self.stiff_time = 0.0, 0, 0, 0.0
        self.last_trigger_t = None
        self._on_at, self._off_at = float("inf"), float("-inf")

    @property
    def idle(self) -> bool:
        """Neither waiting out the detection delay nor holding stiff gains."""
        return self.t >= self._off_at - _EPS

    @property
    def stiff(self) -> bool:
        return self._on_at - _EPS <= self.t < self._off_at - _EPS

    def sense(self, signals: dict[str, float]) -> None:
        if signals[self.signal] <= self.threshold:
            return
        if self.idle:
            self.triggers += 1
            self.last_trigger_t = self.t
            self._on_at = self.t + self.delay
        else:
            self.retrigger_samples += 1
        self._off_at = self.t + self.delay + self.hold

    def torque(self, q: float, qd: float, target: float, dt: float) -> float:
        stiff = self.stiff
        kp, kd = (self.stiff_kp, self.stiff_kd) if stiff else (self.soft_kp, self.soft_kd)
        tau = float(dc_motor_torque(q, qd, target, kp, kd, self.stall, self.vmax))
        if stiff:
            self.stiff_time += dt
        self.t += dt
        return tau


def make_actuator(spec: dict):
    kind = spec["type"]
    if kind in ("servo", "qdd"):
        return PDServo(
            spec["kp"],
            spec["kd"],
            spec["stall"],
            spec["vmax"],
            np.radians(spec.get("backlash_deg", 0.0)),
        )
    if kind == "sea":
        return SeriesElastic(
            spec["spring_k"],
            spec["spring_d"],
            spec["motor_kp"],
            spec["motor_kd"],
            spec["motor_inertia"],
            spec["stall"],
            spec["vmax"],
        )
    if kind == "passive":
        return PassiveSpring(spec["k"], spec["d"])
    if kind == "reflex":
        if spec.get("threshold") is None or spec.get("signal") is None:
            raise ValueError(
                "reflex actuator has no calibrated signal/threshold: run "
                "scripts/calibrate_reflex.py (writes experiments/spine_fixes/"
                "reflex_calibration.yaml) first"
            )
        return ReflexServo(
            spec["soft"]["kp"],
            spec["soft"]["kd"],
            spec["stiff"]["kp"],
            spec["stiff"]["kd"],
            spec["stall"],
            spec["vmax"],
            spec["signal"],
            float(spec["threshold"]),
            spec.get("delay", 0.01),
            spec.get("hold", 0.5),
        )
    raise ValueError(f"unknown spine actuator type {kind!r}")
