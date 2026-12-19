"""The full scripted controller: gait generator (legs) + spine controller.

Pure Python; consumes a ``RobotState`` and returns 14 joint targets in
canonical order. The same object runs in MuJoCo now and Isaac Lab later.
"""

from __future__ import annotations

import numpy as np

from cat01.config import RobotSpec
from cat01.locomotion.gait import Command, GaitGenerator, GaitParams
from cat01.sensors.state import RobotState
from cat01.spine.controllers import ActiveSpineGains, SpineController


class ScriptedController:
    def __init__(
        self,
        spec: RobotSpec,
        condition: str = "locked",
        locomotion_cfg: dict | None = None,
        spine_gains: ActiveSpineGains | None = None,
        foot_placement: bool = True,
        spine_aware_gait: bool = False,
    ):
        params = {}
        if locomotion_cfg:
            for gait in ("trot", "walk"):
                params[gait] = GaitParams.from_config(locomotion_cfg, gait)
                if not foot_placement:
                    params[gait].raibert_gain = 0.0
        self.gait = GaitGenerator(spec, params=params, spine_aware=spine_aware_gait)
        self._spine_jointed = condition != "rigid"
        self.spine = SpineController(spec, condition, spine_gains)

    def reset(self) -> None:
        self.gait.reset()
        self.spine.reset()

    def compute(self, state: RobotState, cmd: Command, dt: float) -> np.ndarray:
        yaw = float(state.q[0]) if self._spine_jointed else 0.0
        legs = self.gait.joint_targets(cmd, dt, v_measured=state.base_lin_vel_b, spine_yaw=yaw)
        return np.concatenate([self.spine.targets(state, cmd, dt), legs])
