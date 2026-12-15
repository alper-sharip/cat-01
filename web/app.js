import loadMujoco from './mujoco.js';
import { Cat01Sim } from './sim.js';

{
  const $ = (id) => document.getElementById(id);
  const loadText = $('load-text'), loadBar = $('load-bar');

  // ------------------------------------------------------------ loading with real progress
  async function fetchWithProgress(url, label) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: ${res.status}`);
    const total = +res.headers.get('Content-Length') || 0;
    const reader = res.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      const mb = (got / 1048576).toFixed(1);
      loadText.textContent = total ? `${label}: ${mb} of ${(total / 1048576).toFixed(1)} MB` : `${label}: ${mb} MB`;
      if (total) loadBar.style.width = `${(100 * got) / total}%`;
    }
    const out = new Uint8Array(got);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  let sim, P;
  try {
    const [wasm, params, xa, xr] = await Promise.all([
      fetchWithProgress('./mujoco.wasm', 'Loading the MuJoCo physics engine'),
      fetch('./params.json').then((r) => r.json()),
      fetch('./cat01_active.xml').then((r) => r.text()),
      fetch('./cat01_rigid.xml').then((r) => r.text()),
    ]);
    loadText.textContent = 'Starting physics…';
    const mujoco = await loadMujoco({ wasmBinary: wasm });
    P = params;
    sim = new Cat01Sim(mujoco, P, { active: xa, rigid: xr });
  } catch (err) {
    loadText.textContent = `The physics engine could not start in this browser (${err.message}).`;
    loadBar.parentElement.hidden = true;
    throw err;
  }

  // ------------------------------------------------------------ 3D scene (optional: physics runs without it)
  const stage = $('stage');
  let view = null;
  try {
    if (typeof THREE === 'undefined') throw new Error('3D library missing');
    view = make3D();
  } catch (err) {
    $('no3d').hidden = false;
  }

  function make3D() {
    const canvas = $('view');
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });  // throws without WebGL
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 4 / 3, 0.01, 50);
    camera.position.set(0.55, 0.32, 0.55);
    const orbit = new THREE.OrbitControls(camera, canvas);
    orbit.target.set(0, 0.08, 0);
    orbit.enableDamping = true;
    orbit.minDistance = 0.25; orbit.maxDistance = 3;
    orbit.maxPolarAngle = Math.PI * 0.49;

    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f96, 0.75));
    const sun = new THREE.DirectionalLight(0xffffff, 0.85);
    sun.position.set(1.2, 2.2, 0.8);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -0.6, right: 0.6, top: 0.6, bottom: -0.6, near: 0.1, far: 6 });
    scene.add(sun, sun.target);

    const world = new THREE.Group();           // MuJoCo is z-up; three.js is y-up
    world.rotation.x = -Math.PI / 2;
    scene.add(world);

    function checkerTexture(dark) {
      const c = document.createElement('canvas');
      c.width = c.height = 256;
      const g = c.getContext('2d');
      const [a, b] = dark ? ['#2b2e33', '#25282c'] : ['#d2d5da', '#c3c7cd'];
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) { g.fillStyle = (i + j) % 2 ? a : b; g.fillRect(i * 128, j * 128, 128, 128); }
      const t = new THREE.CanvasTexture(c);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.repeat.set(30, 30);   // 6 m floor / 30 = 20 cm squares, as in the Python renders
      return t;
    }

    let meshes = [], floorMat;
    function buildMeshes() {
      meshes.forEach((m) => { world.remove(m); m.geometry.dispose(); });
      meshes = [];
      const m = sim.model, type = m.geom_type, size = m.geom_size, rgba = m.geom_rgba;
      for (let g = 0; g < m.ngeom; g++) {
        const s = [size[3 * g], size[3 * g + 1], size[3 * g + 2]];
        let geo, mat;
        if (type[g] === 0) {                    // plane
          geo = new THREE.PlaneGeometry(6, 6);
          floorMat = mat = new THREE.MeshStandardMaterial({ map: checkerTexture(isDark()), roughness: 0.95 });
        } else {
          if (type[g] === 6) geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
          else if (type[g] === 5) { geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24); geo.rotateX(Math.PI / 2); }
          else geo = new THREE.SphereGeometry(s[0], 20, 14);
          const col = new THREE.Color(rgba[4 * g], rgba[4 * g + 1], rgba[4 * g + 2]);
          mat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.55, metalness: type[g] === 6 ? 0 : 0.25 });
        }
        const mesh = new THREE.Mesh(geo, mat);
        mesh.matrixAutoUpdate = false;
        mesh.castShadow = type[g] !== 0;
        mesh.receiveShadow = type[g] === 0;
        world.add(mesh);
        meshes.push(mesh);
      }
    }

    const tmp = new THREE.Matrix4();
    function syncMeshes() {
      const xp = sim.data.geom_xpos, xm = sim.data.geom_xmat;
      for (let g = 0; g < meshes.length; g++) {
        const r = 9 * g, p = 3 * g;
        tmp.set(xm[r], xm[r + 1], xm[r + 2], xp[p], xm[r + 3], xm[r + 4], xm[r + 5], xp[p + 1],
                xm[r + 6], xm[r + 7], xm[r + 8], xp[p + 2], 0, 0, 0, 1);
        meshes[g].matrix.copy(tmp);
      }
    }

    // push arrow
    const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.18, 0xff4f00, 0.05, 0.035);
    arrow.visible = false;
    world.add(arrow);
    let arrowUntil = 0;

    function isDark() {
      const t = document.documentElement.dataset.theme;
      return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    }
    function applyTheme() {
      const dark = isDark();
      scene.background = new THREE.Color(dark ? 0x1b1d20 : 0xd7dade);
      scene.fog = new THREE.Fog(dark ? 0x1b1d20 : 0xd7dade, 2.2, 5);
      if (floorMat) { floorMat.map = checkerTexture(dark); floorMat.needsUpdate = true; }
    }
    new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyTheme);

    const resizer = new ResizeObserver(() => {
      const w = stage.clientWidth, h = stage.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    });
    resizer.observe(stage);
    function showArrow(f) {
      const n = Math.hypot(f[0], f[1]);
      arrow.setDirection(new THREE.Vector3(f[0] / n, f[1] / n, 0));
      arrow.position.set(sim.data.qpos[0] - 0.22 * f[0] / n, sim.data.qpos[1] - 0.22 * f[1] / n, sim.data.qpos[2] + 0.02);
      arrow.visible = true; arrowUntil = performance.now() + 600;
    }
    function draw(now) {
      syncMeshes();
      const qp = sim.data.qpos;
      const target = new THREE.Vector3(qp[0], qp[2] * 0.6, -qp[1]);
      const delta = target.clone().sub(orbit.target).multiplyScalar(0.08);
      orbit.target.add(delta); camera.position.add(delta);
      sun.position.set(target.x + 1.2, 2.2, target.z + 0.8); sun.target.position.copy(target);
      if (arrow.visible && now > arrowUntil) arrow.visible = false;
      orbit.update();
      renderer.render(scene, camera);
    }
    return { buildMeshes, applyTheme, showArrow, draw };
  }

  // ------------------------------------------------------------ controls
  const ui = { gait: 'trot', vx: 0, yawRate: 0, height: 0.11, stepHeight: 0.025, frequency: 2.5,
    raibert: true, spineMode: 'active', manual: [0, 0], spineKp: 8 };
  const fmt = {
    vx: (v) => `${(+v).toFixed(2)} m/s`, yaw: (v) => `${(+v).toFixed(2)} rad/s`, height: (v) => `${Math.round(v * 1000)} mm`,
    steph: (v) => `${Math.round(v * 1000)} mm`, freq: (v) => `${(+v).toFixed(1)} Hz`, myaw: (v) => `${v}°`,
    mpitch: (v) => `${v}°`, skp: (v) => `${v} N·m/rad${+v === 8 ? ' (default)' : ''}`, imp: (v) => `${(+v).toFixed(1)} N·s`,
    ground: (v) => `${(+v).toFixed(2)}`,
  };
  const notes = {
    rigid: 'No spine joints: front and rear are one solid body.',
    locked: 'Joints present, held straight by the motors (a soft spring).',
    active: 'Scripted reaction: bends into turns and against sideways motion.',
    manual: 'You set the spine angles directly.',
  };
  let speed = 1, paused = false, simClock = 0;

  function readUI() {
    const val = (id) => +$(id).value;
    ui.gait = document.querySelector('input[name=gait]:checked').value;
    ui.vx = val('vx'); ui.yawRate = val('yaw'); ui.height = val('height');
    ui.stepHeight = val('steph'); ui.frequency = val('freq'); ui.raibert = $('raibert').checked;
    ui.manual = [val('myaw') * Math.PI / 180, val('mpitch') * Math.PI / 180];
    ui.spineKp = val('skp');
    const mode = document.querySelector('input[name=spine]:checked').value;
    if ((mode === 'rigid') !== (sim.kind === 'rigid')) { sim.useModel(mode === 'rigid' ? 'rigid' : 'active'); sim.setFriction(val('ground')); view?.buildMeshes(); resetRobot(); }
    ui.spineMode = mode;
    $('manual').disabled = mode !== 'manual';
    $('spine-note').textContent = notes[mode];
    $('skp').disabled = mode === 'rigid';
    sim.setFriction(val('ground'));
    speed = +document.querySelector('input[name=speed]:checked').value;
    for (const id of Object.keys(fmt)) $('o-' + id).textContent = fmt[id]($(id).value);
  }

  const presets = {
    stand: { vx: 0, yaw: 0 }, trot: { vx: 0.15, yaw: 0 }, turn: { vx: 0, yaw: 0.8 }, reverse: { vx: -0.12, yaw: 0 },
  };
  $('panel').addEventListener('input', readUI);
  $('panel').addEventListener('submit', (e) => e.preventDefault());
  $('panel').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.preset) {
      const p = presets[b.dataset.preset];
      $('vx').value = p.vx; $('yaw').value = p.yaw;
      if (p.vx !== 0 || p.yaw !== 0) document.getElementById('g-trot').checked = true;
      readUI();
    } else if (b.dataset.push) {
      if (sim.fallen) return;
      sim.push(b.dataset.push, +$('imp').value, 0.1);
      view?.showArrow(sim.pushForce);
    }
  });
  function resetRobot() { sim.reset(); simClock = 0; peak.length = 0; $('fell').hidden = true; }
  $('reset').addEventListener('click', resetRobot);
  $('fell-reset').addEventListener('click', resetRobot);
  $('pause').addEventListener('click', () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; });

  // ------------------------------------------------------------ loop
  const peak = [];   // [time, |tau|max] over the last second
  let last = performance.now(), lastDom = 0, lastHeading = null, turnRate = 0, state = null;
  const deg = (r) => (r * 180) / Math.PI;

  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (!paused) {
      simClock += dt * speed;
      let n = 0;
      while (sim.data.time < simClock && n++ < 12) {
        state = sim.control(ui);
        const tmax = Math.max(...state.tau.map(Math.abs));
        peak.push([state.t, tmax]);
        while (peak.length && peak[0][0] < state.t - 1) peak.shift();
        if (lastHeading !== null) {
          let d = state.heading - lastHeading;
          d = Math.atan2(Math.sin(d), Math.cos(d));
          turnRate += 0.05 * (d / sim.controlDt - turnRate);
        }
        lastHeading = state.heading;
      }
      if (sim.data.time < simClock - 0.5) simClock = sim.data.time;   // slow device: don't spiral
    }
    view?.draw(now);   // camera follows the robot, keeping the user's orbit offset

    if (state && now - lastDom > 100) {
      lastDom = now;
      $('r-speed').textContent = `${state.vb[0].toFixed(2)} m/s`;
      $('r-turn').textContent = `${turnRate.toFixed(2)} rad/s`;
      $('r-tilt').textContent = `${deg(state.tilt).toFixed(1)}°`;
      $('r-spine').textContent = sim.kind === 'rigid' ? 'fixed' : `${deg(state.q[0]).toFixed(0)}° / ${deg(state.q[1]).toFixed(0)}°`;
      const pk = Math.max(0, ...peak.map((p) => p[1]));
      $('r-tau').textContent = `${pk.toFixed(2)} N·m`;
      $('r-time').textContent = `${state.t.toFixed(1)} s`;
      [...$('r-feet').children].forEach((el, i) => el.classList.toggle('on', state.feet[i]));
      if (sim.fallen) $('fell').hidden = false;
    }
    requestAnimationFrame(frame);
  }

  view?.buildMeshes();
  view?.applyTheme();
  readUI();
  $('loading').hidden = true;
  requestAnimationFrame(frame);
}
