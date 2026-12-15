// 2D brain view: layers as rows (bottom = embedding, top = LM head), experts as
// columns. A cell lights up when that expert takes part in the current token,
// intensity = estimated activation magnitude; cells that keep lighting up stay
// warmer (the "hot experts" signal). Dense layers are drawn as one strip whose
// length is the estimated mean activation. Below the grid: the attention overlay
// for the current token over previous tokens, toggleable, plus a "show layer N"
// readout. Everything here is derived from estimate.js unless a row is marked
// ground-truth.
import { clamp } from '../core/util.js';

const COL_W = 5, ROW_H = 10, PAD = 6;
const DECAY = 0.965;      // heat decay per frame toward the row floor
const HOT_GAIN = 0.55;    // share of a new activation that persists

export function mountBrain2d(canvas, opts = {}) {
  const ctx = canvas.getContext('2d');
  const state = { arch: null, grid: [], hot: null, attention: [], showLayer: null, overlay: true, dpr: 1, w: 0, h: 0 };
  const colors = { norm: [79, 176, 232], warn: [211, 176, 165], bad: [217, 138, 111], hot: [185, 213, 232], cold: [26, 35, 42], gt: [111, 163, 127], floor: [22, 30, 36] };
  let dirty = true;
  const hooks = {
    setArch(arch) {
      state.arch = arch;
      const rows = Math.max(4, Math.min(96, Number(arch?.rows || 12)));
      const cols = Math.max(1, Math.min(256, Number(arch?.nExperts || 1)));
      state.grid = Array.from({ length: rows }, () => new Float64Array(cols));
      state.hot = null;
      dirty = true;
    },
    setHot(perLayer) { state.hot = perLayer; dirty = true; },
    setAttention(list) { state.attention = list || []; dirty = true; },
    setShowLayer(n) { state.showLayer = n == null ? null : Number(n); dirty = true; },
    setOverlay(on) { state.overlay = !!on; dirty = true; },
    get state() { return state; },
    // A token event lights up the grid. `row` is an estimate.js row (or a
    // ground-truth event from advanced.js, which is what this view prefers).
    token(row) {
      if (!state.arch) return;
      const rows = state.grid.length;
      const mags = Array.isArray(row?.layerMagnitudes) ? row.layerMagnitudes : null;
      const experts = row?.expertsByLayer || null;
      if (mags) for (let l = 0; l < rows; l++) {
        const v = Number(mags[l]);
        if (!Number.isFinite(v)) continue;
        const floor = 0.06;
        for (let c = 0; c < state.grid[l].length; c++) state.grid[l][c] += (v * 0.35 - state.grid[l][c]) * 0.10;
      }
      if (experts) for (let l = 0; l < rows; l++) {
        const chosen = experts[l];
        if (!chosen) continue;
        const mag = mags ? Number(mags[l]) || 0.5 : 0.5;
        const cell = state.grid[l];
        for (const e of chosen) { const c = Number(e); if (c >= 0 && c < cell.length) cell[c] = clamp(cell[c] + HOT_GAIN * mag, 0, 1); }
      }
      if (row?.attention) state.attention = row.attention;
      dirty = true;
    },
    // ground-truth override from advanced.js
    truth(ev) {
      if (ev?.type === 'gt-activation' && state.arch) { const l = Number(ev.layer); if (l < state.grid.length) state.grid[l][0] = clamp(Number(ev.magnitude), 0, 1); dirty = true; }
      if (ev?.type === 'gt-routing' && state.arch) { const l = Number(ev.layer); const cell = state.grid[l] || []; for (const e of (ev.experts || [])) if (e < cell.length) cell[e] = 1; dirty = true; }
    },
    step(ms) {
      let changed = false;
      for (const rowArr of state.grid) for (let c = 0; c < rowArr.length; c++) {
        const v = rowArr[c];
        if (v > 0.02) { rowArr[c] = v * DECAY; changed = true; }
        else if (v !== 0) { rowArr[c] = 0; changed = true; }
      }
      dirty = dirty || changed;
      if (dirty) { draw(); dirty = false; }
    },
  };
  function fit() {
    const dpr = Math.max(1, Math.min(2, Number(window.devicePixelRatio) || 1));
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width || 640));
    const h = Math.max(240, Math.round(rect.height || 420));
    if (dpr !== state.dpr || w !== state.w || h !== state.h) { state.dpr = dpr; state.w = w; state.h = h; canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    return [state.w, state.h, state.dpr];
  }
  function rgba(c, a) { return `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0},${(a * 100 | 0) / 100})`; }
  function draw() {
    const [w, h, dpr] = fit();
    ctx.save(); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0d1113'; ctx.fillRect(0, 0, w, h);
    const arch = state.arch || { rows: state.grid.length, nExperts: 1 };
    const rows = state.grid.length;
    const overlayH = state.overlay && state.attention.length ? Math.min(64, 10 + state.attention.length * 2) : 0;
    const gridH = h - PAD * 2 - overlayH - (overlayH ? 12 : 0);
    const rowH = Math.max(3, Math.min(18, Math.floor(gridH / rows)));
    const cols = Math.max(1, Math.min(64, arch.nExperts || 1));
    const colW = Math.max(2, Math.min(14, Math.floor((w - PAD * 2) / cols)));
    const gx = PAD, gy = PAD + Math.max(0, gridH - rowH * rows);  // bottom = embedding
    // rows bottom -> top
    for (let r = 0; r < rows; r++) {
      const l = rows - 1 - r;
      const y = gy + r * rowH;
      const isMoe = arch.nExperts > 0 && l < (arch.moeRows || rows);
      const hotRow = state.hot && state.hot[l] ? state.hot[l] : null;
      const cell = state.grid[l];
      if (isMoe && cell.length > 1) {
        for (let c = 0; c < Math.min(cols, cell.length); c++) {
          const v = cell[c];
          const isHot = hotRow ? hotRow.has(c) : false;
          const base = v > 0.02 ? v : 0;
          ctx.fillStyle = rgba(isHot ? colors.hot : colors.norm, 0.10 + base * 0.85);
          if (base <= 0.02 && !isHot) ctx.fillStyle = rgba(colors.cold, 1);
          ctx.fillRect(gx + c * colW, y, colW - 1, rowH - 2);
          if (isHot && base <= 0.02) { ctx.fillStyle = rgba(colors.hot, 0.35); ctx.fillRect(gx + c * colW, y, colW - 1, rowH - 2); }
        }
      } else {
        const v = cell.length ? cell[0] : 0;
        const len = Math.max(2, Math.round((w - PAD * 2 - 4) * clamp(v, 0, 1)));
        ctx.fillStyle = rgba(colors.norm, 0.12 + v * 0.8);
        ctx.fillRect(gx, y + Math.floor((rowH - 2) / 2) - 1, len, 3);
      }
      if (state.showLayer != null && l === Number(state.showLayer)) {
        ctx.strokeStyle = rgba(colors.norm, 0.9); ctx.lineWidth = 1;
        ctx.strokeRect(gx - 2, y - 2, cols * colW + 3, rowH + 2);
      }
    }
    // axis labels: embedding at the bottom, head at the top
    ctx.font = '10px ' + 'IBM Plex Mono, Consolas, monospace';
    ctx.fillStyle = rgba(colors.norm, 0.5);
    ctx.fillText(arch.head || 'lm head', gx, PAD + 8);
    ctx.fillText('embedding', gx, gy + rows * rowH - 2);
    // attention overlay for the current token
    if (overlayH && state.attention.length) {
      const oy = gy + rows * rowH + 12;
      const n = state.attention.length;
      const cw = Math.max(2, Math.floor((w - PAD * 2) / Math.min(64, n)));
      const maxW = Math.max(...state.attention.map((a) => a.w)) || 1;
      for (let i = 0; i < Math.min(64, n); i++) {
        const a = state.attention[i];
        const v = clamp(a.w / maxW, 0, 1);
        ctx.fillStyle = rgba(colors.norm, 0.08 + v * 0.85);
        ctx.fillRect(gx + i * cw, oy, cw - 1, Math.min(48, 10 + Math.floor(n * 2)) - 6);
      }
    }
    ctx.restore();
  }
  return hooks;
}
export default mountBrain2d;
