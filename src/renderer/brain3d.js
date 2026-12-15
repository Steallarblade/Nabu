// 3D brain view (second pass): one horizontal slice per layer, slices stacked
// vertically (embedding at the bottom, LM head at the top), one small cube per
// expert that glows with its estimated activation magnitude. Orbit camera: drag
// to spin, wheel to zoom. three.js is loaded lazily so a 2D-only session never
// pays for it. Relative import paths resolve identically under Electron (file://)
// and under tools/serve.js (which serves /src and /node_modules).
import { clamp, hash01 } from '../core/util.js';

const SPREAD = 1.4;         // vertical distance between slices
const COL_PITCH = 1.05;     // x distance between experts on a slice
const MAX_CELLS = 8192;

export async function mountBrain3d(canvas, opts = {}) {
  const THREE = await import('../../node_modules/three/build/three.module.js');
  const { OrbitControls } = await import('../../node_modules/three/examples/jsm/controls/OrbitControls.js');
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#0d1113');
  const camera = new THREE.PerspectiveCamera(46, 1, 0.2, 400);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(2, Number(window.devicePixelRatio) || 1));
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.enableRotate = false;                    // drag drives the scene, not the camera
  const state = { arch: null, grid: [], hot: null, attention: [], showLayer: null, overlay: true, spin: 0, target: 0 };
  const palette = { norm: new THREE.Color('#4fb0e8'), hot: new THREE.Color('#b9d3e8'), cold: new THREE.Color('#1a232a'), gt: new THREE.Color('#6fa37f') };

  let group = null, mesh = null, colorBuf = null, scaleBuf = null;
  const gridOf = (l) => state.grid[l] || new Float64Array(1);

  function rebuild() {
    const arch = state.arch || { rows: 12, nExperts: 1, moeRows: 0 };
    const rows = Math.max(4, Math.min(48, Number(arch.rows)));
    const cols = Math.max(1, Math.min(160, Number(arch.nExperts) || 1));
    state.grid = Array.from({ length: rows }, () => new Float64Array(cols));
    state.rows = rows; state.cols = cols;
    if (group) { scene.remove(group); group = null; }
    group = new THREE.Group();
    const count = rows * cols;
    const geo = new THREE.BoxGeometry(0.62, 0.62, 0.62);
    const mat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.92 });
    mesh = new THREE.InstancedMesh(geo, mat, Math.min(count, MAX_CELLS));
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(Math.min(count, MAX_CELLS) * 3), 3);
    colorBuf = mesh.instanceColor.array;
    scaleBuf = new Float32Array(Math.min(count, MAX_CELLS));
    // slice outlines: one thin plate per layer, brightest at the ends
    const plate = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(cols * COL_PITCH, 0.02, 4.2)),
      new THREE.LineBasicMaterial({ color: '#212a30' }));
    for (let l = 0; l < rows; l++) { const p = plate.clone(); p.position.set(0, l * SPREAD, 0); group.add(p); }
    group.add(mesh);
    scene.add(group);
    camera.position.set(cols * COL_PITCH * 0.9, rows * SPREAD * 0.55, cols * COL_PITCH * 2.4);
    controls.target.set(0, rows * SPREAD * 0.45, 0);
    camera.near = 0.2; camera.far = cols * COL_PITCH * 12; camera.updateProjectionMatrix();
    controls.enableRotate = true;
    controls.update();
  }

  let dirty = true;
  let matArr = null;   // instanceMatrix array, bound in rebuild()
  const hooks = {
    setArch(arch) { state.arch = arch; rebuild(); dirty = true; },
    setHot(perLayer) { state.hot = perLayer; dirty = true; },
    setAttention(list) { state.attention = list || []; dirty = true; },
    setShowLayer(n) { state.showLayer = n == null ? null : Number(n); dirty = true; },
    setOverlay(on) { state.overlay = !!on; dirty = true; },
    get state() { return state; },
    token(row) {
      const rows = state.rows || 0, cols = state.cols || 1;
      const mags = row?.layerMagnitudes; const experts = row?.expertsByLayer;
      if (mags) for (let l = 0; l < rows && l < mags.length; l++) {
        const g = gridOf(l); const v = Number(mags[l]); if (!Number.isFinite(v)) continue;
        for (let c = 0; c < cols; c++) g[c] += (v * 0.35 - g[c]) * 0.10;
      }
      if (experts) for (let l = 0; l < rows && l < mags.length; l++) {
        const chosen = experts[l]; if (!chosen) continue;
        const g = gridOf(l); const mag = Number(mags[l]) || 0.5;
        for (const e of chosen) { const c = Number(e); if (c >= 0 && c < cols) g[c] = clamp(g[c] + 0.55 * mag, 0, 1); }
      }
      if (row?.attention) state.attention = row.attention;
      dirty = true;
    },
    truth(ev) {
      if (!state.rows) return;
      if (ev?.type === 'gt-activation') { const l = Number(ev.layer); const g = gridOf(l); if (g.length) g[0] = clamp(Number(ev.magnitude), 0, 1); dirty = true; }
      if (ev?.type === 'gt-routing') { const l = Number(ev.layer); const g = gridOf(l); for (const e of (ev.experts || [])) if (e < g.length) g[e] = 1; dirty = true; }
    },
    step(ms) {
      if (!mesh) return;
      const rows = state.rows, cols = state.cols, hot = state.hot;
      const t = (Date.now() % 6000) / 6000;
      const pulse = 0.92 + 0.08 * Math.sin(t * Math.PI * 2);
      let changed = dirty;
      for (let l = 0; l < rows; l++) {
        const g = gridOf(l); const hotRow = hot ? hot[l] : null;
        for (let c = 0; c < cols; c++) {
          const i = l * cols + c; if (i >= scaleBuf.length) continue;
          const prev = scaleBuf[i];
          const v = g[c] * pulse;
          scaleBuf[i] = v;
          const isHot = hotRow ? hotRow.has(c) : false;
          const col = isHot ? palette.hot : (v > 0.02 ? palette.norm : palette.cold);
          const o = i * 3;
          if (Math.abs(colorBuf[o] - col.r) > 0.01 || Math.abs(colorBuf[o + 1] - col.g) > 0.01 || Math.abs(colorBuf[o + 2] - col.b) > 0.01) changed = true;
          colorBuf[o] = col.r; colorBuf[o + 1] = col.g; colorBuf[o + 2] = col.b;
          const s = Math.max(0.05, v);
          const m = i * 16;
          matArr[m] = s; matArr[m + 5] = s; matArr[m + 10] = s; matArr[m + 15] = 1;
          matArr[m + 12] = (c - (cols - 1) / 2) * COL_PITCH; matArr[m + 13] = l * SPREAD; matArr[m + 14] = 0;
          matArr[m + 1] = 0; matArr[m + 2] = 0; matArr[m + 3] = 0; matArr[m + 4] = 0; matArr[m + 6] = 0; matArr[m + 7] = 0;
          matArr[m + 8] = 0; matArr[m + 9] = 0; matArr[m + 11] = 0;
          if (s !== prev) changed = true;
        }
      }
      void hash01; void ms;
      if (changed) draw(); dirty = false;
    },
  };
  const m4 = new Float32Array(16);  // column-major identity scratch for instance matrices
  function resetM4(i) { const o = i * 16; m4[o] = 1; m4[o + 5] = 1; m4[o + 10] = 1; m4[o + 15] = 1; }
  function draw() {
    const rect = canvas.getBoundingClientRect();
    const dpr = renderer.getPixelRatio();
    const w = Math.max(240, Math.round((rect.width || 640) * dpr));
    const h = Math.max(180, Math.round((rect.height || 420) * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    camera.aspect = w / h; camera.updateProjectionMatrix();
    state.spin += 0.0012;              // slow, subtle auto-orbit
    controls.target.set(Math.sin(state.spin) * 0.3, (state.rows * SPREAD * 0.45), Math.cos(state.spin) * 0.3);
    controls.update();
    if (mesh) { mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true; mesh.count = Math.min(mesh.instanceMatrix.count, (state.rows || 0) * (state.cols || 1)); }
    renderer.render(scene, camera);
  }
  rebuild();
  return hooks;
}
export default mountBrain3d;
