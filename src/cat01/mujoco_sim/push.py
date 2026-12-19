"""Push-recovery trials (Experiment 1 / 2) in MuJoCo.

One trial: settle -> random delay (so the push lands at a random gait
phase) -> push for ``duration`` -> observe for ``observe`` seconds.

The push is a constant force split between the two body segments in
proportion to their subtree masses, so it acts approximately at the
whole-robot centre of mass and does not favour either spine condition.

Randomised per seed (identically across conditions, so conditions are
compared on the *same* disturbances): ground friction, push delay, and a
small jitter on push direction.

``TrialSpec.mass_normalised`` scales the force by (robot mass / mass of the
unmodified model), so a variant that carries extra motor mass receives the same
*velocity change* as every other variant instead of the same impulse. The scale
is exactly 1.0 for variants without added mass.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from multiprocessing import Pool

import numpy as np

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.controller import ScriptedController
from cat01.control.spine_variants import load_spine_variants
from cat01.locomotion.gait import Command
from cat01.mujoco_sim.env import Cat01MujocoEnv
from cat01.spine.controllers import ActiveSpineGains

DIRECTIONS_DEG = {"forward": 0.0, "left": 90.0, "backward": 180.0, "right": 270.0}
STATES = {"stand": Command(), "trot": Command(vx=0.15)}


@dataclass(frozen=True)
class TrialSpec:
    condition: str
    state: str
    direction: str
    impulse: float  # N·s
    duration: float  # s
    seed: int
    raibert_gain: float = 0.0
    k_lat: float = 0.0
    k_pitch_rate: float = 0.0
    k_turn: float = 0.0  # no effect in push trials (they command no turn); 0.3 until 2026-12-18
    spine_kp: float | None = None  # override spine PD gains (exploratory stiffness study)
    spine_kd: float | None = None
    spine_variant: str | None = None  # name known to cat01.control.spine_variants
    settle: float = 1.5
    observe: float = 3.0
    mass_normalised: bool = False  # scale the push by m_total / m_ref (same velocity change)
    # Rigid model only. The rigid model has no front segment; until 2026-12-17 the push split
    # indexed the last body instead, so 1.8 % of the force landed on a rear shank. The whole
    # push now goes to the trunk. True restores the old split, ONLY to reproduce runs made
    # before the fix (M7, actuator sweep, spine fixes). See docs/experiments.md.
    legacy_rigid_push: bool = False


@dataclass
class TrialResult:
    success: bool
    fell: bool
    fall_time: float | None  # s after push start
    recovery_time: float | None  # s after push end
    max_displacement: float  # m, horizontal CoM deviation from undisturbed path
    max_ang_vel: float  # rad/s, base roll/pitch rate magnitude
    max_tilt_deg: float
    energy: float  # J, mechanical energy sum |tau*qd| dt over the trial window
    friction: float
    delay: float
    push_scale: float = 1.0  # force multiplier applied by mass normalisation
    max_spine_torque: float = 0.0  # N·m, from push start
    max_spine_deflection_deg: float = 0.0  # largest |spine angle| from push start
    # Reflex spine only (zero / None otherwise). "pre" = between 1.0 s and the push,
    # i.e. false triggers during undisturbed standing or trotting.
    spine_triggers_pre: int = 0
    spine_triggers_post: int = 0
    spine_stiff_at_push: bool = False  # already armed or stiff when the push began
    spine_trigger_latency: float | None = None  # s, push start -> stiff gains engaged
    spine_stiff_time: float = 0.0  # s on stiff gains from push start


RECOVERY_TILT = math.radians(8.0)
RECOVERY_RATE = 1.0  # rad/s
RECOVERY_HOLD = 0.3  # s


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


_VARIANTS: dict | None = None


def _variants() -> dict:
    global _VARIANTS
    if _VARIANTS is None:
        _VARIANTS = load_spine_variants()
    return _VARIANTS


def push_split(env, force: np.ndarray, legacy_rigid_push: bool = False) -> dict[int, np.ndarray]:
    """Body id -> force for one push: shared between the two trunk segments by mass, or all
    of it on the trunk when the model has a single trunk body (rigid)."""
    m_total = env.model.body_subtreemass[env._root]
    if env._front < 0 and not legacy_rigid_push:
        return {env._root: force}
    front = env._front  # -1 in the rigid model: numpy then indexes the LAST body (the old bug)
    m_front = env.model.body_subtreemass[front]
    last = front % env.model.nbody
    return {last: force * m_front / m_total, env._root: force * (1 - m_front / m_total)}


def push_force_scale(m_total: float, m_ref: float, mass_normalised: bool) -> float:
    """Multiplier on the push force. ``m_ref`` is the mass of the unmodified model."""
    return m_total / m_ref if mass_normalised else 1.0


PRE_PUSH_MARK = 1.0  # s; reflex triggers before this are the spawn drop, not false triggers


def run_trial(
    t: TrialSpec, locomotion_cfg: dict | None = None, trace: dict | None = None
) -> TrialResult:
    """Run one push trial. Pass ``trace={}`` to also get the body-signal log back
    (``trace["log"]``: rows of time + ``env.SIGNALS``; ``trace["t_push"]``, ``trace["t_end"]``)."""
    rng = np.random.default_rng(t.seed)
    friction = float(rng.uniform(0.6, 1.0))
    delay_steps = int(rng.integers(0, 21))  # 0-0.4 s = one trot cycle at 50 Hz
    jitter = math.radians(float(rng.uniform(-10.0, 10.0)))

    # No spine_variant = the Milestone 7 model (spine at the leg gains, kp 8). Named variants
    # install their own spine actuators below, so this choice does not touch them.
    env = Cat01MujocoEnv(t.condition, legacy_spine_gains=True)
    m_ref = float(env.model.body_subtreemass[env._root])  # before any variant adds mass
    variant = _variants()[t.spine_variant] if t.spine_variant is not None else {}
    if t.spine_variant is not None:
        env.use_spine_variant(variant)
    oracle = bool(variant.get("oracle_trigger"))  # diagnostic: told when the push happens
    if trace is not None:
        env.signal_log = []
    if t.spine_kp is not None:
        env.kp[:2] = t.spine_kp
    if t.spine_kd is not None:
        env.kd[:2] = t.spine_kd
    floor = env.geoms["floor"]
    env.model.geom_friction[:, 0] = friction
    env.model.geom_friction[floor, 0] = friction
    loc = (
        load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
        if locomotion_cfg is None
        else locomotion_cfg
    )
    loc = {k: dict(v) for k, v in loc.items()}
    for gait in ("trot", "walk"):
        loc[gait]["raibert_gain"] = t.raibert_gain
    gains = ActiveSpineGains(k_turn=t.k_turn, k_lat=t.k_lat, k_pitch_rate=t.k_pitch_rate)
    ctl = ScriptedController(env.spec, t.condition, loc, gains)
    cmd = STATES[t.state]
    T = env.control_dt
    s = env.reset()

    reflex = env.spine_actuators[0] if env._sensing else None
    mark_step, triggers_at_mark = int(round(PRE_PUSH_MARK / T)), 0
    for k in range(int(round(t.settle / T)) + delay_steps):
        if k == mark_step and reflex is not None:
            triggers_at_mark = reflex.triggers
        s = env.step(ctl.compute(s, cmd, T))
    if env.fallen(s):  # should never happen: falling before the push is a setup bug
        raise RuntimeError(f"robot fell before the push: {t}")

    com0 = env.com()[:2]
    t0 = s.t
    heading = _yaw(s.base_quat)
    a = heading + math.radians(DIRECTIONS_DEG[t.direction]) + jitter
    force = t.impulse / t.duration * np.array([math.cos(a), math.sin(a), 0.0])
    m_total = env.model.body_subtreemass[env._root]
    scale = push_force_scale(float(m_total), m_ref, t.mass_normalised)
    if t.mass_normalised:
        force = force * scale
    split = push_split(env, force, t.legacy_rigid_push)
    triggers_at_push = reflex.triggers if reflex is not None else 0
    stiff_at_push = (not reflex.idle) if reflex is not None else False
    stiff_time_at_push = reflex.stiff_time if reflex is not None else 0.0
    latency = None
    env.spine_peak_tau = env.spine_peak_q = 0.0
    v_cmd_world = np.array([math.cos(heading), math.sin(heading)]) * cmd.vx

    def deviation() -> float:
        expected = com0 + v_cmd_world * (env.data.time - t0)
        return float(np.linalg.norm(env.com()[:2] - expected))

    max_disp = max_rate = max_tilt = energy = 0.0
    fell, fall_time, rec_time, calm_since = False, None, None, None
    push_steps = max(1, int(round(t.duration / T)))
    total_steps = push_steps + int(round(t.observe / T))
    for k in range(total_steps):
        if k < push_steps:
            env.oracle = 1.0 if oracle else 0.0
            env.data.xfrc_applied[:] = 0.0
            for body, f in split.items():
                env.data.xfrc_applied[body, :3] = f
        elif k == push_steps:
            env.oracle = 0.0
            env.data.xfrc_applied[:] = 0.0
        s = env.step(ctl.compute(s, cmd, T))
        energy += env.mechanical_power() * T
        rate = float(np.linalg.norm(s.base_ang_vel_b[:2]))
        max_disp = max(max_disp, deviation())
        max_rate = max(max_rate, rate)
        max_tilt = max(max_tilt, s.tilt)
        if latency is None and reflex is not None and reflex.triggers > triggers_at_push:
            latency = reflex.last_trigger_t + reflex.delay - t0
        if env.fallen(s):
            fell, fall_time = True, s.t - t0
            break
        if k >= push_steps:
            calm = s.tilt < RECOVERY_TILT and rate < RECOVERY_RATE
            if calm and calm_since is None:
                calm_since = s.t
            elif not calm:
                calm_since = None
            if rec_time is None and calm_since is not None and s.t - calm_since >= RECOVERY_HOLD:
                rec_time = calm_since - (t0 + push_steps * T)
    success = (not fell) and rec_time is not None
    if trace is not None:
        trace.update(log=np.array(env.signal_log), t_push=t0, t_end=t0 + push_steps * T)
    return TrialResult(
        success,
        fell,
        fall_time,
        rec_time,
        max_disp,
        max_rate,
        math.degrees(max_tilt),
        energy,
        friction,
        delay_steps * T,
        push_scale=scale,
        max_spine_torque=float(env.spine_peak_tau),
        max_spine_deflection_deg=math.degrees(float(env.spine_peak_q)),
        spine_triggers_pre=(triggers_at_push - triggers_at_mark) if reflex is not None else 0,
        spine_triggers_post=(reflex.triggers - triggers_at_push) if reflex is not None else 0,
        spine_stiff_at_push=stiff_at_push,
        spine_trigger_latency=latency,
        spine_stiff_time=(reflex.stiff_time - stiff_time_at_push) if reflex is not None else 0.0,
    )


def _run(args):
    spec, loc = args
    return {**asdict(spec), **asdict(run_trial(spec, loc))}


def run_trials(specs: list[TrialSpec], processes: int = 1, locomotion_cfg: dict | None = None):
    """Run many trials (optionally in parallel); returns a list of flat dict rows."""
    jobs = [(s, locomotion_cfg) for s in specs]
    if processes <= 1:
        return [_run(j) for j in jobs]
    with Pool(processes) as pool:
        return pool.map(_run, jobs, chunksize=8)
