// Runs the browser controller in Node and prints the robot state, for comparison with Python:
//   node web/parity_check.mjs > /tmp/js.json && python scripts/check_web_parity.py /tmp/js.json
import fs from 'node:fs';
import loadMujoco from './mujoco.js';
import { Cat01Sim } from './sim.js';
const here = (f) => new URL('./' + f, import.meta.url);
const mujoco = await loadMujoco({ wasmBinary: fs.readFileSync(here('mujoco.wasm')) });
const P = JSON.parse(fs.readFileSync(here('params.json')));
const sim = new Cat01Sim(mujoco, P, { active: fs.readFileSync(here('cat01_active.xml'), 'utf8'),
                                     rigid: fs.readFileSync(here('cat01_rigid.xml'), 'utf8') });
const ui = { gait: 'trot', vx: 0, yawRate: 0, height: P.legs.nominal_height, stepHeight: P.gait.trot.step_height,
  frequency: P.gait.trot.frequency_hz, raibert: true, spineMode: 'active', manual: [0, 0], spineKp: P.spine_kp };
for (let k = 0; k < 50; k++) sim.control(ui);
const stand = Array.from(sim.data.qpos);
ui.vx = 0.15;
for (let k = 0; k < 150; k++) sim.control(ui);
console.log(JSON.stringify({ stand_qpos: stand, trot_qpos: Array.from(sim.data.qpos) }));
