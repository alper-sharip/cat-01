// CAT-01 simulation core for the browser: a JavaScript port of
// cat01.mujoco_sim.env, cat01.locomotion.gait, cat01.kinematics.leg,
// cat01.spine.controllers and cat01.control.actuator (see the GitHub repo).
// Physics is the official MuJoCo WebAssembly build, same version as the Python runs.

const MIN_KNEE_BEND = 0.3;
const OFFSETS = { trot: [0, 0.5, 0.5, 0], walk: [0, 0.5, 0.75, 0.25] };

// ---------------------------------------------------------------- kinematics
function legGeometry(P, i) {
  const name = P.legs.names[i];
  const [end, side] = name.split('_');
  return {
    l1: P.legs.thigh, l2: P.legs.shank, d: P.legs.hip_offset,
    side: side === 'left' ? 1 : -1,
    knee: P.legs.knee_dir[end] === 'backward' ? -1 : 1,
    hip: P.legs.hips[i],
  };
}

// Analytic IK (clamped): foot position in the hip frame -> [abad, flex, knee]
function inverseLeg(g, x, y, z) {
  const r2 = y * y + z * z;
  const zLeg = -Math.sqrt(Math.max(r2 - g.d * g.d, 1e-12));
  let q1 = Math.atan2(z, y) - Math.atan2(zLeg, g.side * g.d);
  q1 = ((q1 + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  let c3 = (x * x + zLeg * zLeg - g.l1 * g.l1 - g.l2 * g.l2) / (2 * g.l1 * g.l2);
  c3 = Math.min(c3, Math.cos(MIN_KNEE_BEND));
  const q3 = g.knee * Math.acos(Math.max(-1, Math.min(1, c3)));
  const beta = Math.atan2(-x, -zLeg);
  const q2 = beta - Math.atan2(g.l2 * Math.sin(q3), g.l1 + g.l2 * Math.cos(q3));
  return [q1, q2, q3];
}

// Linear DC-motor torque-speed curve around a PD law (mirrors Isaac Lab DCMotor)
function dcTorque(q, qd, target, kp, kd, stall, vmax) {
  const tau = kp * (target - q) - kd * qd;
  const ratio = qd / vmax;
  const hi = Math.min(stall * (1 - ratio), stall);
  const lo = Math.max(stall * (-1 - ratio), -stall);
  return Math.max(lo, Math.min(hi, tau));
}

// ---------------------------------------------------------------- gait
class Gait {
  constructor(P) {
    this.P = P;
    this.geo = P.legs.names.map((_, i) => legGeometry(P, i));
    this.phase = 0;
  }
  // cmd: {vx, vy, yawRate, height, gait}; p: gait params; vMeas: [vx, vy] base frame
  targets(cmd, p, dt, vMeas) {
    const h = cmd.height;
    const moving = Math.abs(cmd.vx) > 1e-4 || Math.abs(cmd.vy) > 1e-4 || Math.abs(cmd.yawRate) > 1e-4;
    const pushed = p.raibert_gain > 0 && vMeas && Math.hypot(vMeas[0], vMeas[1]) > 0.08;
    const gait = moving || pushed ? cmd.gait : 'stand';  // zero speed = stand (still steps if pushed)
    const q = new Array(12);
    if (gait === 'stand') {
      this.phase = 0;
      this.geo.forEach((g, i) => q.splice(3 * i, 3, ...inverseLeg(g, 0, g.side * g.d, -h)));
      this.stance = [true, true, true, true];
      return q;
    }
    this.phase = (this.phase + p.frequency_hz * dt) % 1;
    const tStance = p.duty_factor / p.frequency_hz;
    let cx = 0, cy = 0;
    if (vMeas && p.raibert_gain > 0) {
      cx = Math.max(-p.max_stride, Math.min(p.max_stride, p.raibert_gain * (vMeas[0] - cmd.vx)));
      cy = Math.max(-p.max_stride, Math.min(p.max_stride, p.raibert_gain * (vMeas[1] - cmd.vy)));
    }
    this.stance = [];
    this.geo.forEach((g, i) => {
      let sx = (cmd.vx - cmd.yawRate * g.hip[1]) * tStance;
      let sy = (cmd.vy + cmd.yawRate * g.hip[0]) * tStance;
      const n = Math.hypot(sx, sy);
      if (n > p.max_stride) { sx *= p.max_stride / n; sy *= p.max_stride / n; }
      const local = (this.phase + OFFSETS[gait][i]) % 1;
      let x, y, z;
      if (local < p.duty_factor) {
        const s = local / p.duty_factor;
        x = sx * (0.5 - s); y = g.side * g.d + sy * (0.5 - s); z = -h;
        this.stance.push(true);
      } else {
        const s = (local - p.duty_factor) / (1 - p.duty_factor);
        const sm = 0.5 * (1 - Math.cos(Math.PI * s));
        x = sx * (sm - 0.5) + cx * sm; y = g.side * g.d + sy * (sm - 0.5) + cy * sm;
        z = -h + p.step_height * Math.sin(Math.PI * s);
        this.stance.push(false);
      }
      q.splice(3 * i, 3, ...inverseLeg(g, x, y, z));
    });
    return q;
  }
}

// ---------------------------------------------------------------- spine
class Spine {
  constructor(P) { this.P = P; this.y = [0, 0]; }
  reset() { this.y = [0, 0]; }
  // mode: rigid | locked | active | manual
  targets(mode, st, cmd, dt, manual) {
    if (mode === 'manual') return manual.slice();
    if (mode !== 'active') return [0, 0];
    const G = this.P.active_gains, L = this.P.spine_limits;
    const raw = [G.k_turn * cmd.yawRate + G.k_lat * (st.vb[1] - cmd.vy), -G.k_pitch_rate * st.wb[1]];
    for (let k = 0; k < 2; k++) raw[k] = Math.max(0.9 * L[k][0], Math.min(0.9 * L[k][1], raw[k]));
    const a = dt / (G.tau_filter + dt);
    for (let k = 0; k < 2; k++) this.y[k] += a * (raw[k] - this.y[k]);
    return this.y.slice();
  }
}

// ---------------------------------------------------------------- environment
export class Cat01Sim {
  constructor(mujoco, P, xmls) {
    this.mj = mujoco; this.P = P;
    this.models = {};
    for (const [k, xml] of Object.entries(xmls)) this.models[k] = mujoco.MjModel.from_xml_string(xml);
    this.gait = new Gait(P); this.spine = new Spine(P);
    this.kp = new Array(14).fill(P.kp); this.kd = new Array(14).fill(P.kd);
    this.tau = new Array(14).fill(0);
    this.useModel('active');
  }

  useModel(kind) {  // 'active' (articulated spine) or 'rigid'
    if (this.data) this.data.delete();
    this.kind = kind;
    this.model = this.models[kind];
    this.data = new this.mj.MjData(this.model);
    this.map = this.P.models[kind];
    this.substeps = Math.max(1, Math.round(1 / (this.P.control_hz * this.model.opt.timestep)));
    this.controlDt = this.substeps * this.model.opt.timestep;
    this.reset();
  }

  setFriction(mu) {
    const f = this.model.geom_friction;
    for (let g = 0; g < this.model.ngeom; g++) f[3 * g] = mu;
  }

  reset(height) {
    this.mj.mj_resetData(this.model, this.data);
    const qpos = this.data.qpos;
    qpos[2] = height ?? this.P.standing_height + this.P.drop_margin;
    qpos[3] = 1; qpos[4] = qpos[5] = qpos[6] = 0;
    this.P.default_pose.forEach((v, i) => { const a = this.map.qadr[i]; if (a >= 0) qpos[a] = v; });
    this.data.xfrc_applied.fill(0);
    this.tau.fill(0);
    this.gait.phase = 0; this.spine.reset();
    this.pushSteps = 0; this.pushForce = null;
    this.fallen = false; this.fallTime = null;
    this.mj.mj_forward(this.model, this.data);
    return this.state();
  }

  joints() {
    const q = new Array(14).fill(0), qd = new Array(14).fill(0);
    const qpos = this.data.qpos, qvel = this.data.qvel;
    for (let i = 0; i < 14; i++) if (this.map.qadr[i] >= 0) { q[i] = qpos[this.map.qadr[i]]; qd[i] = qvel[this.map.dadr[i]]; }
    return [q, qd];
  }

  // One control period: hold `targets` while PD torque is recomputed every physics step.
  step(targets) {
    const ctrl = this.data.ctrl, P = this.P;
    for (let k = 0; k < this.substeps; k++) {
      const [q, qd] = this.joints();
      for (let i = 0; i < 14; i++) {
        const a = this.map.act[i];
        if (a < 0) { this.tau[i] = 0; continue; }
        this.tau[i] = dcTorque(q[i], qd[i], targets[i], this.kp[i], this.kd[i], P.stall[i], P.vmax[i]);
        ctrl[a] = this.tau[i];
      }
      if (this.pushSteps > 0) {
        this.applyPush(); this.pushSteps--;
        if (this.pushSteps === 0) this.data.xfrc_applied.fill(0);
      }
      this.mj.mj_step(this.model, this.data);
    }
    this.mj.mj_forward(this.model, this.data);
    return this.state();
  }

  // Push: force through ~ the whole-robot CoM, split by segment subtree mass (as in push.py)
  push(direction, impulse, duration = 0.1) {
    const st = this.state();
    const heading = Math.atan2(2 * (st.quat[0] * st.quat[3] + st.quat[1] * st.quat[2]),
                               1 - 2 * (st.quat[2] ** 2 + st.quat[3] ** 2));
    const ang = heading + { forward: 0, left: Math.PI / 2, backward: Math.PI, right: -Math.PI / 2 }[direction];
    const F = impulse / duration;
    this.pushForce = [F * Math.cos(ang), F * Math.sin(ang)];
    this.pushSteps = Math.max(1, Math.round(duration / this.model.opt.timestep));
  }

  applyPush() {
    const m = this.model.body_subtreemass, x = this.data.xfrc_applied;
    const fr = m[this.map.front] / m[this.map.root];
    x.fill(0);
    x[6 * this.map.front] = this.pushForce[0] * fr; x[6 * this.map.front + 1] = this.pushForce[1] * fr;
    x[6 * this.map.root] = this.pushForce[0] * (1 - fr); x[6 * this.map.root + 1] = this.pushForce[1] * (1 - fr);
  }

  state() {
    const qpos = this.data.qpos, qvel = this.data.qvel;
    const quat = [qpos[3], qpos[4], qpos[5], qpos[6]];
    const [w, x, y, z] = quat;
    // rotation matrix rows (world <- body); body-frame vector = R^T v
    const R = [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ];
    const v = [qvel[0], qvel[1], qvel[2]];
    const vb = [0, 1, 2].map((c) => R[0][c] * v[0] + R[1][c] * v[1] + R[2][c] * v[2]);
    const gb = [-R[2][0], -R[2][1], -R[2][2]];
    const [q, qd] = this.joints();
    const tilt = Math.acos(Math.max(-1, Math.min(1, -gb[2])));
    return { t: this.data.time, q, qd, tau: this.tau.slice(), pos: [qpos[0], qpos[1], qpos[2]], quat,
      vb, wb: [qvel[3], qvel[4], qvel[5]], tilt, heading: Math.atan2(R[1][0], R[0][0]) };
  }

  contacts() {  // foot contacts (FL FR RL RR) and whether a body box touches the floor
    const feet = [false, false, false, false];
    let body = false;
    const n = this.data.ncon, list = this.data.contact;
    const fl = this.map.floor;
    for (let i = 0; i < n; i++) {
      const c = list.get(i);
      const other = c.geom1 === fl ? c.geom2 : c.geom2 === fl ? c.geom1 : -1;
      if (other >= 0) {
        const k = this.map.feet.indexOf(other);
        if (k >= 0) feet[k] = true;
        if (this.map.boxes.includes(other)) body = true;
      }
      c.delete?.();
    }
    list.delete?.();
    return { feet, body };
  }

  // Full controller + physics for one control period.
  // ui: {gait, vx, yawRate, height, stepHeight, frequency, raibert, spineMode, manual:[yaw,pitch], spineKp}
  control(ui) {
    const st = this.state();
    const p = { ...this.P.gait[ui.gait] };
    if (ui.gait === 'trot') { p.step_height = ui.stepHeight; p.frequency_hz = ui.frequency; }
    p.raibert_gain = ui.raibert ? this.P.gait[ui.gait].raibert_gain : 0;  // walk: 0, as in Python
    const cmd = { vx: ui.vx, vy: 0, yawRate: ui.yawRate, height: ui.height, gait: ui.gait };
    const legs = this.gait.targets(cmd, p, this.controlDt, st.vb);
    const spine = this.spine.targets(ui.spineMode, st, cmd, this.controlDt, ui.manual);
    this.kp[0] = this.kp[1] = ui.spineKp;
    this.kd[0] = this.kd[1] = ui.spineKp === this.P.spine_kp ? this.P.spine_kd
      : ui.spineKp > this.P.kp ? this.P.kd * Math.sqrt(ui.spineKp / this.P.kp) : this.P.kd;
    const s = this.step([...spine, ...legs]);
    const c = this.contacts();
    if (!this.fallen && (c.body || s.tilt > this.P.fall_tilt_deg * Math.PI / 180)) {
      this.fallen = true; this.fallTime = s.t;
    }
    return { ...s, feet: c.feet, spineTarget: spine };
  }
}

export { inverseLeg, dcTorque, legGeometry };
