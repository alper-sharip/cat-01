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
    raise ValueError(f"unknown spine actuator type {kind!r}")
