import { num } from '../core/util.js';
import { makeCustomTopic, TOPIC_ANCHORS } from '../core/pca.js';
import { INJECTION_CALIBRATION, runLayer1SelfTest, scanPromptSurface } from '../core/injectionScan.js';
import { diffFingerprints, parseFingerprintJson } from '../core/fingerprint.js';
import { PANEL_INFO } from './infoHelp.js';
import { GUIDE_SECTIONS } from './guideData.js';
import { renderInventory } from './layers.js';
import { BUILD_TIMESTAMP } from './build-info.js';
import { createXrayView } from './xrayView.js';

const iv = window.iv;
const $ = (id) => document.getElementById(id);
const statusline = $('statusline');
const statsBar = $('stats');
const panelLayers = $('panel-layers');
const panelXray = $('panel-xray');
const panelOps = $('panel-ops');
const panelGuide = $('panel-guide');
const logEl = $('log');
const enginesEl = $('engines');
const modelSelect = $('model-select');
const ggufSelect = $('gguf-select');
const inventoryEl = $('inventory');
const measureBtn = $('measure');
const selfTestBtn = $('self-test');
const flowSteps = $('flow-steps');
const logRows = [];
const statsNodes = new Map();
const pendingUi = new Map();
const flowLabels = ['Prefill', 'Decode', 'Complete'];
const diagnosticMap = new Map();
const renderedSelfTestPhases = new Set();
let connected = null;
let engineRows = [];
let currentSettings = {};
let uiFlushQueued = false;
let lastUiFlush = 0;
const rendererPerformance = { longTaskCount: 0, totalMs: 0, maxMs: 0 };
const xrayUi = { modelPath: '', gguf: null, freeVramMiB: null, totalVramMiB: null, phase: null, captureMode: null, promptTokens: null, cachedTokens: null, promptProcessed: null, prefillProcessed: null, prefillTotal: null, generated: null, finalCount: null, tps: null, dropped: null, previousTokenTime: null, previousCount: null, firstTokenTime: null, tokenIdsEnabled: null, active: false };
const xrayView = createXrayView({
  badge: $('xray-live-badge'),
  shape: $('xray-live-shape'),
  liveSummary: $('xray-live-summary'),
  caps: $('xray-live-caps'),
  metricSelect: $('xray-layer-metric'),
  nodeSelect: $('xray-layer-node'),
  layerReadout: $('xray-layer-readout'),
  layerCanvas: $('xray-layer-canvas'),
  vecCanvas: $('xray-vec-canvas'),
  vecModeSelect: $('xray-vec-mode'),
  stackSliceSelect: $('xray-stack-slice'),
  landmarkStatus: $('xray-landmark-status'),
  clearLandmarksBtn: $('xray-clear-landmarks'),
  matmulCanvas: $('xray-matmul-canvas'),
  matmulList: $('xray-matmul-list'),
  matmulCount: $('xray-matmul-count'),
  loopDiagram: $('xray-loop-diagram'),
  loopMeta: $('xray-loop-meta'),
  lensRows: $('xray-lens-rows'),
  lensStatus: $('xray-lens-status'),
  heatmapCanvas: $('xray-heatmap-canvas'),
  heatmapMeta: $('xray-heatmap-meta'),
  routeCanvas: $('xray-route-canvas'),
  routeStatus: $('xray-route-status'),
  routeSummary: $('xray-route-summary'),
  routeHover: $('xray-route-hover'),
  replayToggle: $('xray-replay-toggle'),
  replayPlay: $('xray-replay-play'),
  replayPrev: $('xray-replay-prev'),
  replayNext: $('xray-replay-next'),
  replaySlider: $('xray-replay-slider'),
  replaySpeed: $('xray-replay-speed'),
  replayLabel: $('xray-replay-label'),
  injectMeterFill: $('xray-inject-meter-fill'),
  injectScore: $('xray-inject-score'),
  attnCanvas: $('xray-attn-canvas'),
  attnStatus: $('xray-attn-status'),
  attnSummary: $('xray-attn-summary'),
  fpCanvas: $('xray-fp-canvas'),
  fpSummary: $('xray-fp-summary'),
  onInspectTensor: (tensorName) => void inspectTensorHeatmap(tensorName),
});
let fingerprintBaselineA = null;

function renderLayer1Scan(targetEl, text) {
  if (!targetEl) return;
  const res = scanPromptSurface(text);
  targetEl.className = `inject-scan-bar level-${res.level}`;
  if (!res.findings.length) {
    targetEl.textContent = 'Layer 1 passive scan: clean (heuristic · in-memory)';
    targetEl.title = res.note;
    return;
  }
  const summary = res.findings.map((f) => `${f.label} (${f.detail})`).join(' · ');
  targetEl.textContent = `Layer 1 passive scan [${res.level.toUpperCase()} · ${res.score}/100]: ${summary}`;
  targetEl.title = res.note;
}

async function inspectTensorHeatmap(tensorName) {
  if (!tensorName) return;
  const nameInput = $('xray-heatmap-name');
  if (nameInput) nameInput.value = tensorName;
  setTab('xray');
  if ($('xray-heatmap-load')?.disabled) {
    $('xray-heatmap-meta').textContent = `Start X-Ray server to inspect ${tensorName}.`;
    return;
  }
  $('xray-heatmap-meta').textContent = `Loading ${tensorName}…`;
  const res = await iv.invoke('xray-weight-heatmap', { name: tensorName, size: 64 });
  if (!res?.ok) $('xray-heatmap-meta').textContent = res?.error || 'Heatmap unavailable.';
  else xrayView.renderHeatmap(res.data);
}
let customTopicCounter = 0;

if (window.PerformanceObserver) {
  try {
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        rendererPerformance.longTaskCount++;
        rendererPerformance.totalMs += entry.duration;
        rendererPerformance.maxMs = Math.max(rendererPerformance.maxMs, entry.duration);
      }
    }).observe({ type: 'longtask', buffered: true });
  } catch { /* Long task timing is not supported by this Electron build. */ }
}

function queueUi(key, callback) {
  pendingUi.set(key, callback);
  if (uiFlushQueued) return;
  uiFlushQueued = true;
  const delay = Math.max(0, 250 - (performance.now() - lastUiFlush));
  setTimeout(() => requestAnimationFrame(() => {
    uiFlushQueued = false;
    lastUiFlush = performance.now();
    const callbacks = [...pendingUi.values()];
    pendingUi.clear();
    for (const update of callbacks) update();
    if (pendingUi.size) queueUi('pending', () => {});
  }), delay);
}

function appendLog(type, message, detail = '') {
  const row = `[${new Date().toLocaleTimeString()}] ${type.padEnd(10)} ${message}${detail ? `  ${detail}` : ''}`;
  logRows.push(row);
  const node = document.createElement('div'); node.textContent = row; logEl.append(node);
  while (logRows.length > 200) { logRows.shift(); logEl.firstElementChild?.remove(); }
  logEl.scrollTop = logEl.scrollHeight;
}

function unavailable(reason) {
  const node = document.createElement('span');
  node.textContent = '—';
  node.title = reason || 'This value is unavailable.';
  node.className = 'unavailable';
  return node;
}

function xrayValue(value) {
  return value === null || value === undefined || value === '' ? 'not available' : String(value);
}

function renderXrayBudget() {
  const box = $('xray-budget-box');
  if (!box) return;
  const g = xrayUi.gguf;
  if (!g || !g.memoryBreakdown) { box.hidden = true; return; }
  box.hidden = false;
  const mb = g.memoryBreakdown;
  const nLayers = g.layerCount || mb.nonExpertLayerBytes?.length || 0;
  const fitMode = $('xray-fit-mode')?.value || 'auto';
  const manualBox = $('xray-manual-offload');
  if (manualBox) manualBox.hidden = fitMode !== 'manual';
  const nglRaw = Number($('xray-gpu-layers')?.value ?? 99);
  const gpuLayerCount = nglRaw < 0 ? nLayers : Math.min(nLayers, Math.max(0, nglRaw));
  const cpuMoeAll = fitMode === 'manual' && $('xray-cpu-moe-all')?.checked === true;
  const cpuMoeLayers = fitMode === 'manual' ? Math.max(0, Math.min(nLayers, Number($('xray-cpu-moe')?.value || 0))) : 0;
  const ctx = Math.max(128, Number($('xray-context')?.value || 4096));

  // Estimate KV cache (FP16 K+V) + ~450 MiB CUDA compute buffer overhead
  const kvBytes = (mb.nHeadKv && mb.headDim && nLayers)
    ? 2 * nLayers * mb.nHeadKv * mb.headDim * ctx * 2
    : Math.round(ctx * 0.12 * 1024 * 1024);
  const overheadBytes = 450 * 1024 * 1024;
  const freeBytes = Number.isFinite(xrayUi.freeVramMiB) ? xrayUi.freeVramMiB * 1024 * 1024 : null;

  let vramAttn = (gpuLayerCount > 0 ? mb.embeddingBytes : 0);
  let vramExp = 0;
  let ramBytes = (gpuLayerCount > 0 ? 0 : mb.embeddingBytes);

  if (fitMode === 'auto' && freeBytes != null) {
    // Model llama.cpp --fit on behavior: keep attention/dense on GPU first, then pack experts up to (free - 1 GiB)
    const targetVram = Math.max(0, freeBytes - 1024 * 1024 * 1024);
    let budgetLeft = Math.max(0, targetVram - kvBytes - overheadBytes - vramAttn);
    for (let i = 0; i < nLayers; i++) {
      const a = mb.nonExpertLayerBytes[i] || 0;
      const e = mb.expertLayerBytes[i] || 0;
      if (i < gpuLayerCount && budgetLeft >= a) { vramAttn += a; budgetLeft -= a; }
      else { ramBytes += a; }
    }
    for (let i = 0; i < nLayers; i++) {
      const e = mb.expertLayerBytes[i] || 0;
      if (i < gpuLayerCount && budgetLeft >= e) { vramExp += e; budgetLeft -= e; }
      else { ramBytes += e; }
    }
  } else {
    for (let i = 0; i < nLayers; i++) {
      const a = mb.nonExpertLayerBytes[i] || 0;
      const e = mb.expertLayerBytes[i] || 0;
      const onGpu = i < gpuLayerCount;
      if (onGpu) vramAttn += a; else ramBytes += a;
      const expOnCpu = !onGpu || cpuMoeAll || i < cpuMoeLayers;
      if (expOnCpu) ramBytes += e; else vramExp += e;
    }
  }

  const vramTotal = vramAttn + vramExp + kvBytes + overheadBytes;
  const totalSpan = Math.max(vramTotal + ramBytes, freeBytes || 0, 1);
  const pct = (b) => `${Math.max(0, Math.min(100, (b / totalSpan) * 100)).toFixed(1)}%`;
  $('xray-budget-vram-attn').style.width = pct(vramAttn);
  $('xray-budget-vram-exp').style.width = pct(vramExp);
  $('xray-budget-vram-kv').style.width = pct(kvBytes + overheadBytes);
  $('xray-budget-ram').style.width = pct(ramBytes);
  const limitEl = $('xray-budget-limit');
  if (freeBytes != null) {
    limitEl.hidden = false;
    limitEl.style.left = pct(freeBytes);
  } else {
    limitEl.hidden = true;
  }

  const gib = (b) => `${(b / 1073741824).toFixed(1)} GiB`;
  $('xray-budget-tag').textContent = `${gib(g.sizeBytes)} · ${nLayers}L${mb.hasMoeExperts ? ` · ${g.expertCount || '?'} exp` : ' dense'}`;
  $('xray-budget-meta').textContent =
    `Est. VRAM: ${gib(vramTotal)}${freeBytes != null ? ` / ${gib(freeBytes)} free` : ''} ` +
    `(Attn ${gib(vramAttn)} · Exp ${gib(vramExp)} · KV+buf ${gib(kvBytes + overheadBytes)}) · RAM: ${gib(ramBytes)}`;

  const warn = $('xray-budget-warn');
  if (freeBytes != null && fitMode === 'manual' && vramTotal > freeBytes * 0.96) {
    warn.hidden = false;
    warn.textContent = `Manual split (~${gib(vramTotal)}) exceeds free VRAM (${gib(freeBytes)}). Windows may spill to RAM/SSD and freeze — switch to Auto-fit, lower GPU layers, or offload MoE experts to CPU.`;
  } else if (freeBytes != null && fitMode === 'auto' && g.sizeBytes + kvBytes > freeBytes) {
    warn.hidden = false;
    warn.textContent = `Model + KV exceeds free VRAM; Auto-fit (--fit on) will automatically offload ~${gib(ramBytes)} of overflow experts/layers to System RAM.`;
  } else {
    warn.hidden = true;
    warn.textContent = '';
  }
}

function setXrayVram(data = {}) {
  const line = $('xray-vram');
  if (data.available && Array.isArray(data.gpus) && data.gpus.length) {
    xrayUi.freeVramMiB = Number.isFinite(data.gpus[0]?.freeMiB) ? data.gpus[0].freeMiB : null;
    xrayUi.totalVramMiB = Number.isFinite(data.gpus[0]?.totalMiB) ? data.gpus[0].totalMiB : null;
    line.textContent = data.gpus.map((gpu) => {
      const name = gpu.name || ('GPU ' + (gpu.index ?? 'not available'));
      return name + ': ' + xrayValue(Number.isFinite(gpu.freeMiB) ? Math.round(gpu.freeMiB) + ' MiB free' : null) +
        ' / ' + xrayValue(Number.isFinite(gpu.totalMiB) ? Math.round(gpu.totalMiB) + ' MiB' : null);
    }).join(' · ');
  } else {
    xrayUi.freeVramMiB = null;
    xrayUi.totalVramMiB = null;
    line.textContent = data.reason || 'not available';
  }
  const warning = $('xray-vram-warning');
  const message = data.warning || (data.reason && data.available ? data.reason : '');
  warning.textContent = message;
  warning.hidden = !message;
  renderXrayBudget();
}

function setXrayStatus(payload = {}) {
  $('xray-status').textContent = payload.message || 'X-Ray status not available.';
  const logs = Array.isArray(payload.logs) ? payload.logs : [];
  $('xray-log').textContent = logs.length ? logs.join('\n') : 'No server output.';
  $('xray-log').scrollTop = $('xray-log').scrollHeight;
  const active = ['starting', 'loading', 'health-wait', 'ready', 'stream-connected', 'stream-reconnecting', 'auth-error', 'stream-conflict', 'stream-unavailable', 'stream-error', 'stopping'].includes(payload.state);
  const canSend = active && ['ready', 'stream-connected', 'stream-reconnecting', 'auth-error', 'stream-conflict', 'stream-unavailable'].includes(payload.state);
  if (payload.captureMode) xrayUi.captureMode = payload.captureMode;
  $('xray-start').disabled = active || !xrayUi.modelPath;
  $('xray-stop').disabled = !active;
  $('xray-update-llama').disabled = active;
  $('xray-rebuild-local').disabled = active;
  $('xray-test').disabled = !canSend;
  if (payload.state === 'error' || payload.state === 'child-exited') {
    const logPanel = $('xray-log-panel');
    if (logPanel) logPanel.open = true;
  }
  $('xray-prompt-send').disabled = !canSend;
  $('xray-probe-landmarks').disabled = !canSend || xrayUi.captureMode !== 'full';
  $('xray-add-topic').disabled = !canSend || xrayUi.captureMode !== 'full';
  $('xray-run-contrast').disabled = !canSend || xrayUi.captureMode !== 'full';
  $('xray-inject-calibrate').disabled = !canSend || xrayUi.captureMode !== 'full';
  $('xray-inject-sandbox').disabled = !canSend || xrayUi.captureMode !== 'full';
  $('xray-heatmap-load').disabled = !canSend;
  for (const id of ['xray-steer-reset', 'xray-steer-apply-gain', 'xray-steer-mute', 'xray-steer-capture-dir', 'xray-steer-apply-alpha', 'xray-steer-apply-neuron', 'xray-steer-clear-neurons']) {
    if ($(id)) $(id).disabled = !canSend || xrayUi.captureMode === 'off';
  }
  if (!canSend && $('xray-steer-badge')) $('xray-steer-badge').hidden = true;
  $('xray-capture-mode').disabled = active;
  $('xray-fit-mode').disabled = active;
  $('xray-cpu-moe').disabled = active || $('xray-cpu-moe-all').checked;
  $('xray-cpu-moe-all').disabled = active;
  $('xray-opt-lens').disabled = active;
  $('xray-opt-matmul').disabled = active;
  $('xray-opt-attn').disabled = active;
  if ($('xray-opt-attn-weights')) $('xray-opt-attn-weights').disabled = active;
  xrayView.setStatus(payload);
  renderXrayNumbers();
  if (payload.state === 'loading') $('xray-status').textContent = 'engine loading model';
}

function renderXrayNumbers() {
  const prefillTag = xrayUi.phase === 'Prefill' && xrayUi.prefillTotal
    ? ` (${xrayUi.prefillProcessed ?? 0}/${xrayUi.prefillTotal})`
    : '';
  $('xray-phase').textContent = xrayUi.phase ? xrayUi.phase + prefillTag + ' · exact' : 'not available';
  $('xray-capture-label').textContent = xrayValue(xrayUi.captureMode);
  $('xray-prompt-count').textContent = xrayValue(xrayUi.promptTokens == null ? null : xrayUi.promptTokens + ' · exact');
  $('xray-cache-count').textContent = xrayUi.cachedTokens == null ? 'not available' : `${xrayUi.cachedTokens} cached / ${xrayUi.promptProcessed ?? '—'} eval`;
  $('xray-count').textContent = xrayValue(xrayUi.generated == null ? null : xrayUi.generated + (xrayUi.finalCount == null ? ' · live events' : ' · exact'));
  $('xray-speed').textContent = xrayValue(xrayUi.tps == null ? null : xrayUi.tps.toFixed(1) + ' tok/s · live from monotonic event timestamps');
  $('xray-final-count').textContent = xrayValue(xrayUi.finalCount == null ? null : xrayUi.finalCount + ' · exact from stop');
  $('xray-dropped').textContent = xrayValue(xrayUi.dropped);
  $('xray-token-mode').textContent = xrayUi.tokenIdsEnabled === null ? 'not available' : xrayUi.tokenIdsEnabled ? 'enabled · reversible' : 'off';
}

function setXrayEvent(event = {}) {
  if (event.type === 'capabilities') {
    xrayUi.tokenIdsEnabled = typeof event.token_ids_enabled === 'boolean' ? event.token_ids_enabled : null;
    if (event.capture) xrayUi.captureMode = event.capture;
    xrayView.onEvent(event, xrayUi);
    queueUi('xray-numbers', renderXrayNumbers);
    $('xray-token-warning').textContent = xrayUi.tokenIdsEnabled === true
      ? 'Token IDs are enabled and can be decoded back into text.'
      : 'Token IDs are off; enable them only if needed because they can be decoded back into text.';
    return;
  }
  if (event.type === 'dropped') {
    xrayUi.dropped = Number.isFinite(event.count) ? event.count : null;
    xrayView.onEvent(event, xrayUi);
    queueUi('xray-numbers', renderXrayNumbers);
    return;
  }
  if (event.type === 'layer' || event.type === 'vec_sample' || event.type === 'matmul' || event.type === 'lens' || event.type === 'route' || event.type === 'attn' || event.type === 'spec_round') {
    xrayView.onEvent(event, xrayUi);
    return;
  }
  if (event.type === 'prefill_progress') {
    xrayUi.phase = 'Prefill';
    xrayUi.prefillProcessed = Number.isFinite(event.processed) ? event.processed : null;
    xrayUi.prefillTotal = Number.isFinite(event.total) ? event.total : null;
    xrayView.onEvent(event, xrayUi);
    queueUi('xray-numbers', renderXrayNumbers);
    return;
  }
  if (event.type === 'run_start') {
    xrayUi.active = true;
    xrayUi.phase = 'Prefill';
    if (event.capture) xrayUi.captureMode = event.capture;
    xrayUi.promptTokens = Number.isFinite(event.prompt_tokens) ? event.prompt_tokens : null;
    xrayUi.cachedTokens = null;
    xrayUi.promptProcessed = null;
    xrayUi.prefillProcessed = null;
    xrayUi.prefillTotal = null;
    xrayUi.generated = 0;
    xrayUi.finalCount = null;
    xrayUi.tps = null;
    xrayUi.previousTokenTime = null;
    xrayUi.previousCount = 0;
    xrayUi.firstTokenTime = null;
    xrayView.onEvent(event, xrayUi);
    setFlow({ state: 'prefill', phaseLabel: 'X-Ray exact · Prefill', source: 'X-Ray event stream' });
    queueUi('xray-numbers', renderXrayNumbers);
    return;
  }
  if (event.type === 'phase') {
    xrayUi.phase = event.phase === 'prefill' ? 'Prefill' : event.phase === 'decode' ? 'Decode' : null;
    if (event.phase === 'decode') {
      xrayUi.cachedTokens = Number.isFinite(event.cached_tokens) ? event.cached_tokens : null;
      xrayUi.promptProcessed = Number.isFinite(event.prompt_tokens_processed) ? event.prompt_tokens_processed : null;
    }
    xrayView.onEvent(event, xrayUi);
    const flowState = event.phase === 'prefill' ? 'prefill' : event.phase === 'decode' ? 'decode' : 'idle';
    setFlow({ state: flowState, phaseLabel: xrayUi.phase ? 'X-Ray exact · ' + xrayUi.phase : 'X-Ray phase not available', source: 'X-Ray event stream' });
    queueUi('xray-numbers', renderXrayNumbers);
    return;
  }
  if (event.type === 'token') {
    xrayUi.phase = 'Decode';
    const previous = xrayUi.generated;
    xrayUi.generated = Number.isFinite(event.token_idx) ? Math.max(previous || 0, event.token_idx) : (previous || 0) + 1;
    if (Number.isFinite(event.ts_ms)) {
      if (xrayUi.firstTokenTime === null) xrayUi.firstTokenTime = event.ts_ms;
      if (xrayUi.previousTokenTime !== null && event.ts_ms > xrayUi.previousTokenTime) {
        const elapsed = event.ts_ms - xrayUi.previousTokenTime;
        const delta = Math.max(0, xrayUi.generated - (xrayUi.previousCount || 0));
        if (delta > 0) xrayUi.tps = delta * 1000 / elapsed;
      }
      xrayUi.previousTokenTime = event.ts_ms;
      xrayUi.previousCount = xrayUi.generated;
    } else xrayUi.tps = null;
    xrayView.onEvent(event, xrayUi);
    queueUi('xray-flow', () => setFlow({ state: 'decode', phaseLabel: 'X-Ray live · Decode', decodeTps: xrayUi.tps, source: 'X-Ray event stream' }));
    queueUi('xray-numbers', renderXrayNumbers);
    return;
  }
  if (event.type === 'stop') {
    xrayUi.active = false;
    xrayUi.phase = 'Complete';
    xrayUi.finalCount = Number.isFinite(event.generated_tokens) ? event.generated_tokens : null;
    if (xrayUi.finalCount !== null) xrayUi.generated = xrayUi.finalCount;
    xrayView.onEvent(event, xrayUi);
    setFlow({
      state: 'done', phaseLabel: 'X-Ray exact · Complete', source: 'X-Ray stop event',
      completed: {
        durationMs: Number.isFinite(event.ts_ms) && Number.isFinite(xrayUi.firstTokenTime) ? Math.max(0, event.ts_ms - xrayUi.firstTokenTime) : null,
        promptTokens: xrayUi.promptTokens, generatedTokens: xrayUi.finalCount,
        generatedSource: xrayUi.finalCount === null ? 'not available' : 'exact from X-Ray stop',
      },
    });
    queueUi('xray-numbers', renderXrayNumbers);
  }
}

function setStats(stats = {}) {
  const gpu = stats.gpu?.[0] || null;
  const mem = stats.mem || {};
  const request = stats.request || {};
  const cells = [
    ["this app's requests · prompt", stats.promptTokensSession == null ? null : num(stats.promptTokensSession), 'No app-owned prompt usage has been returned yet.'],
    ["this app's requests · generated", stats.tokensSession == null ? null : num(stats.tokensSession), 'No app-owned generated-token count has been returned yet.'],
    ['all clients · prompt since engine start', request.promptTokensSinceEngineStart == null ? null : num(request.promptTokensSinceEngineStart), 'Engine prompt total is unavailable until /metrics reports it.'],
    ['all clients · generated since engine start', request.generatedTokensSinceEngineStart == null ? null : num(request.generatedTokensSinceEngineStart), 'Engine generated total is unavailable until /metrics reports it.'],
    ['prefill t/s', request.promptTps == null ? null : Number(request.promptTps).toFixed(1), 'No measured prefill rate is available.'],
    ['decode t/s', request.decodeTps == null ? null : Number(request.decodeTps).toFixed(1), 'No measured decode rate is available.'],
    ['GPU VRAM (system)', gpu ? `${Math.round(gpu.usedMiB)}/${Math.round(gpu.totalMiB)} MB` : null, stats.unavailable?.vram || 'No system GPU data returned.'],
    ['RAM (system)', mem.total ? `${Math.round(mem.used / 1048576)}/${Math.round(mem.total / 1048576)} MB` : null, stats.unavailable?.ram || 'The OS memory API did not return usage.'],
    ['Battery', stats.battery?.available ? `${stats.battery.chargePercent}% · status ${stats.battery.status}` : null, stats.battery?.reason || stats.unavailable?.battery || 'Battery status unavailable.'],
    ['Devices', stats.devices?.available ? `${stats.devices.devices.length} GPU(s)` : null, stats.devices?.reason || stats.unavailable?.devices || 'Device enumeration unavailable.'],
  ];
  const ordered = [];
  for (const [label, value, reason] of cells) {
    let entry = statsNodes.get(label);
    if (!entry) {
      const node = document.createElement('span'); node.className = 'stat';
      const title = document.createElement('span');
      const display = document.createElement('span');
      node.append(title, display); entry = { node, title, display }; statsNodes.set(label, entry);
    }
    if (entry.title.textContent !== `${label} `) entry.title.textContent = `${label} `;
    if (value == null) {
      if (entry.display.tagName !== 'SPAN' || !entry.display.classList.contains('unavailable')) { entry.display.replaceWith(unavailable(reason)); entry.display = entry.node.lastElementChild; }
      if (entry.display.title !== reason) entry.display.title = reason;
    } else {
      if (entry.display.tagName !== 'B') { const next = document.createElement('b'); entry.display.replaceWith(next); entry.display = next; }
      const text = String(value); if (entry.display.textContent !== text) entry.display.textContent = text;
    }
    ordered.push(entry.node);
  }
  ordered.forEach((node, index) => { if (statsBar.children[index] !== node) statsBar.insertBefore(node, statsBar.children[index] || null); });
  const timerRows = Object.entries(stats.timerCosts || {}).map(([name, cost]) => ({ name, total: Number(cost.totalMs) || 0, avg: cost.calls ? cost.totalMs / cost.calls : 0, max: Number(cost.maxMs) || 0 }))
    .sort((a, b) => b.total - a.total).slice(0, 5);
  const renderer = stats.rendererPerformance;
  const timerText = timerRows.length ? timerRows.map((row) => `${row.name} ${row.avg.toFixed(1)} ms avg / ${row.max.toFixed(1)} max`).join(' · ') : 'Timer samples unavailable';
  const rendererText = renderer?.supported ? `Renderer long tasks (${renderer.windowMs || 0} ms window): ${renderer.longTaskCount} · ${Number(renderer.totalMs || 0).toFixed(1)} ms total · ${Number(renderer.maxMs || 0).toFixed(1)} ms max` : 'Renderer long-task observer unavailable';
  const performanceText = `Main timers: ${timerText}. ${rendererText}`;
  if ($('performance-summary').textContent !== performanceText) $('performance-summary').textContent = performanceText;
}

function renderDiagnostics(rows = [...diagnosticMap.values()]) {
  const root = $('diagnostics');
  root.replaceChildren();
  const countableRows = connected?.keyAccepted ? rows.filter((row) => row.authenticated) : rows.filter((row) => !row.needsKeyExpected);
  const okCount = countableRows.filter((row) => row.status != null && row.status >= 200 && row.status < 400).length;
  $('diagnostic-summary').textContent = `${okCount} of ${countableRows.length}${connected?.keyAccepted ? ' authenticated' : ''} endpoints OK`;
  if (!rows.length) { root.append(Object.assign(document.createElement('span'), { className: 'muted', textContent: 'No endpoints probed yet.' })); return; }
  for (const row of rows) {
    const line = document.createElement('div');
    line.className = 'diag-row';
    line.append(Object.assign(document.createElement('code'), { textContent: row.endpoint || `${row.host || ''}:${row.port || ''}${row.path || ''}` }));
    const status = document.createElement('span');
    status.textContent = row.needsKeyExpected ? 'needs key (expected)' : row.status == null ? '—' : `HTTP ${row.status}`;
    if (row.needsKeyExpected) { status.className = 'diag-expected'; status.title = `Unauthenticated probe returned HTTP 401: ${row.error || 'API key required'}`; }
    else if (row.status == null) { status.className = 'unavailable'; status.title = row.error || 'No HTTP response was received.'; }
    else if (row.status >= 400) status.title = row.error || `HTTP ${row.status}`;
    line.append(status);
    line.append(Object.assign(document.createElement('span'), { className: 'muted', textContent: row.latencyMs == null ? '—' : `${row.latencyMs} ms`, title: row.latencyMs == null ? 'Latency unavailable because no HTTP response was received.' : 'Measured from request start to response headers/body.' }));
    const error = document.createElement('span');
    error.className = row.needsKeyExpected ? 'muted' : row.error ? 'diag-error' : 'muted';
    error.textContent = row.needsKeyExpected ? '—' : row.error || '—';
    if (!row.error) error.title = 'Endpoint responded without an HTTP error.';
    line.append(error);
    root.append(line);
  }
}

function updateDiagnostics(rows = []) {
  let changed = false;
  for (const row of rows) {
    const key = row.endpoint || `${row.port}${row.path}`;
    const previous = diagnosticMap.get(key);
    if (JSON.stringify(previous) === JSON.stringify(row)) continue;
    diagnosticMap.set(key, row); changed = true;
    while (diagnosticMap.size > 200) diagnosticMap.delete(diagnosticMap.keys().next().value);
  }
  if (changed) renderDiagnostics();
}

function renderEngineRows() {
  enginesEl.replaceChildren();
  if (!engineRows.length) { enginesEl.append(Object.assign(document.createElement('span'), { className: 'muted', textContent: 'No engine process detected' })); return; }
  for (const engine of engineRows) {
    const entry = document.createElement('div'); entry.className = 'engine-entry';
    const button = document.createElement('button');
    button.className = `engine-choice${connected?.id === engine.id ? ' selected' : ''}`;
    button.textContent = `${engine.loadingModel ? 'Engine loading model · ' : ''}${engine.label} · PID ${engine.pid} · port ${engine.port}${engine.authRequired ? ' · API key required' : !engine.apiResponding ? ' · API unavailable' : ''}${engine.modelListState ? ` · ${engine.modelListState}` : ''}`;
    button.addEventListener('click', async () => {
      button.disabled = true;
      try {
        const result = await iv.invoke('connect', { id: engine.id, via: 'manual' });
        if (!result?.ok) appendLog('connect', result?.error || 'Connection failed');
      } catch { appendLog('connect', 'Connection attempt failed; scan remains active.'); }
      finally { button.disabled = false; }
    });
    entry.append(button);
    for (const component of engine.components || []) {
      const detail = document.createElement('div'); detail.className = 'engine-component';
      detail.textContent = `PID ${component.pid} · ${component.role} · port ${component.port} · ${component.status}`;
      entry.append(detail);
    }
    enginesEl.append(entry);
  }
}

function setDetected(payload) {
  engineRows = Array.isArray(payload?.engines) ? payload.engines : [];
  if (payload?.reason === 'manual' || payload?.reason === 'startup' || payload?.reason === 'process-change') {
    const selected = engineRows.find((engine) => engine.id === connected?.id) || engineRows[0];
    const rows = selected?.endpoints || [];
    const keys = new Set(rows.map((row) => row.endpoint || `${row.port}${row.path}`));
    let removed = false;
    for (const key of diagnosticMap.keys()) if (!keys.has(key)) { diagnosticMap.delete(key); removed = true; }
    if (removed) renderDiagnostics();
    updateDiagnostics(rows);
  }
  renderEngineRows();
}

function setConnected(payload) {
  connected = { ...payload, models: payload.models || [] };
  modelSelect.replaceChildren();
  if (!connected.models.length) {
    modelSelect.append(new Option(engineRows.find((e) => e.id === payload.id)?.modelListState || 'Model name unavailable until key is accepted', ''));
    modelSelect.disabled = true;
    measureBtn.disabled = true;
  } else {
    for (const model of connected.models) modelSelect.append(new Option(model.name, model.name));
    modelSelect.value = connected.model || connected.models[0].name;
    modelSelect.disabled = false;
    measureBtn.disabled = !payload.authed;
  }
  const quant = payload.quant || 'unavailable until GGUF metadata is read';
  statusline.textContent = payload.loadingModel
    ? `Engine loading model · ${payload.engine} · PID ${payload.pid} · port ${payload.port}`
    : payload.apiResponding === false
    ? `Process found: ${payload.engine} · PID ${payload.pid} · port ${payload.port} · API unavailable`
    : payload.authRequired && !payload.authed
    ? `API key required · ${payload.engine} · port ${payload.port}`
    : `Connected to: ${payload.engine} — ${connected.model || 'model name unavailable'} — quant ${quant} — port ${payload.port}`;
  statusline.title = payload.quant ? 'Quantization is reported by a user-selected GGUF or authenticated /props.' : 'Quantization is unavailable until a GGUF is selected or authenticated /props reports model_ftype.';
  $('data-note').textContent = 'No prompt text is saved. Passive data comes from the selected engine API.';
  $('key-state').textContent = payload.authed ? 'API key accepted; stored encrypted with Electron safeStorage.' : payload.authRequired ? 'API key required; endpoints remain listed in Diagnostics.' : 'No API key currently accepted for this engine.';
  renderDiagnostics();
  $('api-key').disabled = payload.apiResponding === false;
  $('save-api-key').disabled = payload.apiResponding === false;
  $('use-key-file').disabled = payload.apiResponding === false;
  selfTestBtn.disabled = payload.kind !== 'llamacpp' || payload.apiResponding === false || (payload.authRequired && !payload.authed);
  const telemetryRoot = $('live-telemetry');
  if (payload.authed || (payload.kind === 'strata' && !payload.authRequired)) {
    telemetryRoot.querySelector('.telemetry-placeholder')?.remove();
    if (!telemetryRoot.children.length && (payload.kind === 'llamacpp' || payload.kind === 'strata')) {
      const waiting = document.createElement('span'); waiting.className = 'muted telemetry-placeholder'; waiting.textContent = payload.kind === 'strata' ? 'Connected to Strata; waiting for the first /metrics poll.' : 'Authenticated; waiting for the first telemetry poll.'; telemetryRoot.append(waiting);
    } else if (!telemetryRoot.children.length) {
      const unavailable = document.createElement('span'); unavailable.className = 'muted telemetry-placeholder'; unavailable.textContent = 'Live telemetry is unavailable for this engine adapter.'; telemetryRoot.append(unavailable);
    }
  } else {
    telemetryNodes.clear();
    telemetryRoot.replaceChildren(Object.assign(document.createElement('span'), { className: 'muted telemetry-placeholder', textContent: payload.authRequired ? 'API key required for live telemetry.' : 'Live telemetry unavailable for this engine.' }));
  }
  currentSettings = payload.settings || {};
  renderEngineRows();
  appendLog('connect', `${payload.engine || 'engine'} selected`, `PID ${payload.pid} · port ${payload.port}${payload.authRequired && !payload.authed ? ' · API key required' : ''}`);
}

function setEngineSettings(payload = {}) {
  currentSettings = payload.settings || currentSettings || {};
  const root = $('engine-settings');
  root.replaceChildren();
  const values = [
    ['Listening ports by PID', (payload.processPorts || connected?.processPorts || []).map((item) => `PID ${item.pid} · ${item.port} (${item.role})`).join(', ') || null, `No listening TCP port was found for PID ${payload.pid ?? connected?.pid ?? 'unknown'}.`],
    ['Model path (-m)', currentSettings.modelPath, 'The engine process did not expose -m/--model.'],
    ['Port', currentSettings.port || connected?.port, 'The engine command line did not specify --port; detected listening port is shown.'],
    ['Parallel slots', currentSettings.parallel, 'The engine process did not expose --parallel.'],
    ['Context (-c)', currentSettings.context, 'The engine process did not expose -c.'],
    ['Flash attention', currentSettings['--flash-attn'], 'The engine process did not expose --flash-attn.'],
    ['Metrics enabled', currentSettings['--metrics'], 'The engine process did not expose --metrics.'],
    ['Alias', currentSettings.alias, 'The engine process did not expose --alias.'],
    ['Speculative type', currentSettings.specType, 'The engine process did not expose --spec-type.'],
    ['Inline API key', currentSettings.inlineApiKeyProvided ? 'configured in process (value hidden)' : null, 'No --api-key flag was found. Key values are never read from another process.'],
    ['Key file', currentSettings.apiKeyFile ? `key file in use · ${currentSettings.apiKeyFile}` : null, 'No --api-key-file path was reported.'],
  ];
  for (const [label, value, reason] of values) {
    const row = document.createElement('div');
    row.className = 'setting-row';
    row.append(Object.assign(document.createElement('span'), { textContent: label }));
    if (value == null || value === false) row.append(unavailable(reason));
    else row.append(Object.assign(document.createElement('b'), { textContent: value === true ? 'enabled' : value === false ? 'disabled' : String(value) }));
    root.append(row);
  }
  if (payload.propsReason) {
    const note = document.createElement('p'); note.className = 'muted small'; note.textContent = payload.propsReason; root.append(note);
  }
  for (const [key, value] of Object.entries(payload.props || {})) {
    const row = document.createElement('div'); row.className = 'setting-row';
    row.append(Object.assign(document.createElement('span'), { textContent: key }), Object.assign(document.createElement('b'), { textContent: String(value) }));
    root.append(row);
  }
  if (payload.settingsReason) {
    const reason = document.createElement('p'); reason.className = 'muted small'; reason.textContent = payload.settingsReason; root.append(reason);
  }
  $('use-key-file').disabled = connected?.apiResponding === false;
}

function setFlow(flow = {}) {
  const step = flow.state === 'request' || flow.state === 'prefill' ? 0 : flow.state === 'decode' ? 1 : flow.state === 'done' ? 2 : -1;
  if (!flowSteps.children.length) {
    for (const label of flowLabels) { const node = document.createElement('div'); node.className = 'flow-step'; node.textContent = label; flowSteps.append(node); }
  }
  [...flowSteps.children].forEach((node, i) => {
    const next = `flow-step${i < step ? ' complete' : i === step ? ' active' : ''}`;
    if (node.className !== next) node.className = next;
  });
  const progress = $('prefill-progress');
  if (flow.state === 'prefill' && flow.progress != null) {
    progress.hidden = false;
    progress.firstElementChild.style.setProperty('--progress', `${Math.round(flow.progress * 100)}%`);
    progress.lastElementChild.textContent = `Prefill ${Math.round(flow.progress * 100)}% · ${flow.promptProcessed ?? '—'}/${flow.promptTokens ?? '—'} tokens`;
  } else if (!progress.hidden) progress.hidden = true;
  const detail = [];
  if (flow.slotsBusy != null) detail.push(`${flow.slotsBusy}/${flow.slotsTotal} slots busy`);
  if (flow.decodeTps != null) detail.push(`${Number(flow.decodeTps).toFixed(1)} tok/s`);
  if (flow.completed) {
    const row = flow.completed;
    detail.push(`last complete · ${row.durationMs == null ? 'duration unavailable' : `${(row.durationMs / 1000).toFixed(1)} s`} · ${row.promptTokens ?? '—'} prompt · ${row.generatedTokens ?? '—'} generated${row.generatedSource ? ` (${row.generatedSource})` : ''}${row.prefillTps == null ? '' : ` · prefill ${row.prefillTps.toFixed(1)} tok/s final`}${row.decodeTps == null ? '' : ` · decode ${row.decodeTps.toFixed(1)} tok/s final`}`);
  }
  if (flow.promptMs != null) detail.push(`prefill ${Number(flow.promptMs).toFixed(0)} ms`);
  if (flow.decodeMs != null) detail.push(`decode ${Number(flow.decodeMs).toFixed(0)} ms`);
  const flowText = flow.error ? `Request failed: ${flow.error}` : [flow.phaseLabel, ...detail].filter(Boolean).join(' · ') || flow.source || 'No active request';
  if ($('flow-source').textContent !== flowText) $('flow-source').textContent = flowText;
  const renderedPhase = flow.state === 'done' ? 'complete' : flow.state === 'prefill' || flow.state === 'decode' ? flow.state : null;
  const renderedKey = flow.selfTestId && renderedPhase ? `${flow.selfTestId}:${renderedPhase}` : null;
  if (renderedKey && !renderedSelfTestPhases.has(renderedKey)) {
    renderedSelfTestPhases.add(renderedKey);
    requestAnimationFrame(() => { void iv.invoke('self-test-rendered', { id: flow.selfTestId, phase: renderedPhase, at: Date.now() }); });
  }
}

const telemetryNodes = new Map();
function setTelemetry(data = {}) {
  const root = $('live-telemetry');
  root.querySelector('.telemetry-placeholder')?.remove();
  const used = new Set();
  const putRow = (key, className, label, value, reason) => {
    let row = telemetryNodes.get(key);
    if (!row) {
      const node = document.createElement('div'); node.className = className;
      const first = document.createElement('span');
      const second = document.createElement('span');
      node.append(first, second); row = { node, first, second }; telemetryNodes.set(key, row);
    }
    row.node.className = className;
    if (row.first.textContent !== label) row.first.textContent = label;
    if (value == null) {
      if (!row.second.classList.contains('unavailable')) { row.second.replaceWith(unavailable(reason)); row.second = row.node.lastElementChild; }
      if (row.second.title !== (reason || 'This value is unavailable.')) row.second.title = reason || 'This value is unavailable.';
    } else {
      if (row.second.tagName !== 'B') { const next = document.createElement('b'); row.second.replaceWith(next); row.second = next; }
      if (row.second.textContent !== String(value)) row.second.textContent = String(value);
      row.second.removeAttribute('title');
    }
    used.add(key);
    const index = used.size - 1;
    if (root.children[index] !== row.node) root.insertBefore(row.node, root.children[index] || null);
  };
  const totals = data.metricsTotals || {};
  const delta = data.metricsDeltas || {};
  const strata = data.strata || null;
  const speedLabel = data.speedSource === 'final' ? 'final' : data.speedSource === 'live, from polling' ? 'live, from polling' : 'unavailable';
  const rows = [
    ['State', strata?.state || (data.idle ? 'idle' : data.slots?.some((slot) => slot.processing) ? 'active' : data.metricsError ? 'unavailable' : 'waiting for metrics')],
    ['Prompt tokens (since engine start)', totals.promptTokens == null ? null : num(totals.promptTokens), data.metricsError || 'GET /metrics did not return prompt token totals.'],
    ['Generated tokens (since engine start)', totals.generatedTokens == null ? null : num(totals.generatedTokens), data.metricsError || 'GET /metrics did not return generated token totals.'],
    [`Prefill speed (${speedLabel})`, data.promptTps == null ? null : `${data.promptTps.toFixed(1)} tok/s`, speedLabel === 'final' ? 'Final counter delta divided by engine prompt time.' : 'Live prefill throughput from engine telemetry.'],
    [`Decode speed (${speedLabel})`, data.decodeTps == null ? null : `${data.decodeTps.toFixed(1)} tok/s`, speedLabel === 'final' ? 'Final counter delta divided by engine decode time.' : 'Live decode throughput from engine telemetry.'],
    ['Cache reused (1 s delta)', data.cacheReuseTokens == null ? null : `${num(data.cacheReuseTokens)} tokens`, data.cacheReason || 'Cached-token counter did not move in this interval.'],
  ];
  if (strata) {
    const sd = strata.specDecode || {};
    const ec = strata.expertCache || {};
    const hw = strata.hardware || {};
    const specText = sd.draftsOffered != null && sd.draftsAccepted != null
      ? (sd.acceptanceRate != null ? `${num(sd.draftsAccepted)} / ${num(sd.draftsOffered)} (${(sd.acceptanceRate * 100).toFixed(1)}% accept)` : `${num(sd.draftsAccepted)} / ${num(sd.draftsOffered)}`)
      : null;
    rows.push(['Speculative decode (MTP / lookup)', specText, 'No speculative draft tokens reported by Strata /metrics yet.']);
    const cacheParts = [];
    if (ec.lastHitRate != null) cacheParts.push(`${(ec.lastHitRate * 100).toFixed(1)}% VRAM hit`);
    if (ec.hits != null && ec.lookups != null) cacheParts.push(`(${num(ec.hits)}/${num(ec.lookups)})`);
    if (ec.expertSlots != null) cacheParts.push(`${num(ec.expertSlots)} slots`);
    if (ec.expertCacheMiB != null) cacheParts.push(`${num(Math.round(ec.expertCacheMiB))} MiB`);
    rows.push(['3-tier MoE expert cache', cacheParts.length ? cacheParts.join(' · ') : null, 'No MoE expert cache stats reported yet (run a request on a MoE model).']);
    const tierParts = [];
    if (ec.ramBlobs != null) tierParts.push(`RAM ${num(ec.ramBlobs)} blobs`);
    if (ec.fileBlobs != null) tierParts.push(`SSD ${num(ec.fileBlobs)} blobs${ec.fileMiB != null ? ` (${ec.fileMiB.toFixed(1)} MB)` : ''}`);
    if (ec.pcieShare != null) tierParts.push(`PCIe ${(ec.pcieShare * 100).toFixed(0)}%`);
    if (ec.expertsStreamed != null) tierParts.push(`streamed ${num(ec.expertsStreamed)}`);
    rows.push(['Expert offload traffic (RAM / SSD)', tierParts.length ? tierParts.join(' · ') : null, 'No RAM/SSD expert streaming recorded in the latest request.']);
    if (hw.gpuUtil != null || hw.gpuMemUsedBytes != null) {
      const hwParts = [];
      if (hw.gpuUtil != null) hwParts.push(`${Math.round(hw.gpuUtil)}% GPU`);
      if (hw.gpuMemUsedBytes != null && hw.gpuMemTotalBytes != null) hwParts.push(`${(hw.gpuMemUsedBytes / 1073741824).toFixed(1)}/${(hw.gpuMemTotalBytes / 1073741824).toFixed(1)} GiB`);
      if (hw.gpuTempC != null) hwParts.push(`${Math.round(hw.gpuTempC)}°C`);
      if (hw.gpuPowerW != null) hwParts.push(`${Math.round(hw.gpuPowerW)} W`);
      rows.push(['Strata NVML telemetry', hwParts.join(' · '), 'NVML GPU telemetry from Strata /metrics.']);
    }
  }
  for (const [name, value, reason] of rows) {
    const row = document.createElement('div'); row.className = 'telemetry-cell';
    putRow(`cell:${name}`, 'telemetry-cell', name, value, reason);
  }
  for (const slot of data.slots || []) {
    const slotSpeed = slot.phase === 'decode' ? slot.decodeTps : slot.prefillTps;
    const label = `slot ${slot.id}: ${slot.phaseLabel || slot.phase}${slot.processing ? ' · processing' : ' · idle'} · prompt ${slot.promptProcessed ?? '—'}/${slot.promptTokens ?? '—'} · generated ${slot.generatedTokens ?? '—'}${slotSpeed == null ? '' : ` · ${slotSpeed.toFixed(1)} tok/s live, from polling`} · cache ${slot.cachedPromptTokens ?? '—'}`;
    putRow(`slot:${slot.id}`, 'telemetry-slot', label, '', slot.contextMax == null ? 'Slot context size was not returned.' : `Slot context size reported by /slots: ${slot.contextMax}`);
    telemetryNodes.get(`slot:${slot.id}`).node.title = slot.contextMax == null ? 'Slot context size was not returned.' : `Slot context size reported by /slots: ${slot.contextMax}`;
  }
  for (const [key, row] of telemetryNodes) if (!used.has(key)) { row.node.remove(); telemetryNodes.delete(key); }
}

function setInventory(data) {
  renderInventory(inventoryEl, data, { onSelectTensor: (name) => void inspectTensorHeatmap(name) });
  if (connected && data?.verifiedEngineModel && !(connected.authRequired && !connected.authed)) {
    connected.quant = data?.quant || null;
    const model = connected.model || data?.name || 'model name unavailable';
    statusline.textContent = `Connected to: ${connected.engine} — ${model} — quant ${data?.quant || 'unavailable'} — port ${connected.port}`;
  }
}

function renderSelfTest(report) {
  const panel = $('self-test-panel');
  const body = $('self-test-results');
  panel.hidden = false;
  const timings = report.timeline.engineTimings || {};
  $('self-test-engine-timings').textContent = `Engine final response: prompt_ms ${timings.promptMs ?? 'unavailable'} · predicted_ms ${timings.predictedMs ?? 'unavailable'} · predicted_per_second ${timings.predictedPerSecond ?? 'unavailable'} · generated tokens ${timings.generatedTokens ?? 'unavailable'}`;
  body.replaceChildren();
  for (const check of report.checks || []) {
    const row = document.createElement('tr');
    const name = document.createElement('td'); name.textContent = check.label;
    const status = document.createElement('td'); status.textContent = check.status; status.className = check.status === 'PASS' ? 'self-test-pass' : 'self-test-fail';
    const detail = document.createElement('td'); detail.textContent = check.detail;
    row.append(name, status, detail); body.append(row);
  }
}

async function scanEngines() {
  const button = $('scanbtn');
  button.disabled = true;
  button.textContent = 'scanning…';
  statusline.textContent = 'Checking engine process ports and API endpoints…';
  try {
    const result = await iv.invoke('scan', { reason: 'manual' });
    setDetected(result);
    if (!result?.engines?.length) statusline.textContent = 'No LLM process with a listening API port detected.';
  } catch { statusline.textContent = 'Scan failed; automatic process watching remains active.'; }
  finally { button.disabled = false; button.textContent = 'scan engines'; }
}

function setTab(kind) {
  const active = kind === 'ops' ? 'ops' : kind === 'xray' ? 'xray' : kind === 'guide' ? 'guide' : 'layers';
  panelLayers.classList.toggle('off', active !== 'layers');
  panelXray.classList.toggle('off', active !== 'xray');
  panelOps.classList.toggle('off', active !== 'ops');
  if (panelGuide) panelGuide.classList.toggle('off', active !== 'guide');
  for (const tab of document.querySelectorAll('.tab')) tab.classList.toggle('active', tab.dataset.tab === active);
  if (active === 'xray') xrayView.redraw();
}

let guideDepth = 'simple';
let guideQuery = '';
function renderGuide() {
  const cardsRoot = $('guide-cards');
  const jumpRoot = $('guide-jump');
  const countEl = $('guide-search-count');
  if (!cardsRoot) return;
  const q = guideQuery.trim().toLowerCase();
  const filtered = q
    ? GUIDE_SECTIONS.filter((sec) => {
      const hay = [
        sec.title, sec.panels, sec.simple, sec.deep, sec.example,
        ...(sec.sources || []).map((s) => s.label),
      ].join(' ').toLowerCase();
      return hay.includes(q);
    })
    : GUIDE_SECTIONS;

  if (countEl) countEl.textContent = `${filtered.length} of ${GUIDE_SECTIONS.length} topics`;
  if (jumpRoot) {
    jumpRoot.replaceChildren();
    for (const sec of filtered) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'guide-jump-pill';
      btn.textContent = sec.title.replace(/^\d+\.\s*/, '');
      btn.addEventListener('click', () => {
        document.getElementById(`guide-sec-${sec.id}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      jumpRoot.append(btn);
    }
  }
  cardsRoot.replaceChildren();
  if (!filtered.length) {
    const empty = document.createElement('p');
    empty.className = 'muted';
    empty.textContent = `No guide topics matched "${guideQuery.trim()}". Try searching "MoE", "KV cache", "Logit Lens", "PCA", or "quantization".`;
    cardsRoot.append(empty);
  }
  for (const sec of filtered) {
    const card = document.createElement('article');
    card.className = 'guide-card';
    card.id = `guide-sec-${sec.id}`;

    const head = document.createElement('div');
    head.className = 'guide-card-head';
    const h3 = document.createElement('h3');
    h3.textContent = sec.title;
    const tag = document.createElement('span');
    tag.className = 'guide-panel-tag';
    tag.textContent = `In this app: ${sec.panels}`;
    head.append(h3, tag);

    const pre = document.createElement('pre');
    pre.className = 'guide-diagram';
    pre.textContent = sec.diagram;

    const body = document.createElement('p');
    body.className = 'guide-body';
    body.textContent = guideDepth === 'deep' ? sec.deep : sec.simple;

    const ex = document.createElement('div');
    ex.className = 'guide-example';
    const exLabel = document.createElement('b');
    exLabel.textContent = 'Example:';
    ex.append(exLabel, document.createTextNode(sec.example));

    card.append(head, pre, body, ex);
    if (Array.isArray(sec.sources) && sec.sources.length) {
      const srcBox = document.createElement('div');
      srcBox.className = 'guide-sources';
      const lbl = document.createElement('span');
      lbl.className = 'guide-sources-label';
      lbl.textContent = 'Further Reading (Papers & Research)';
      srcBox.append(lbl);
      for (const s of sec.sources) {
        const a = document.createElement('a');
        a.className = 'guide-source-link';
        a.href = s.url;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = `↗ ${s.label}`;
        srcBox.append(a);
      }
      card.append(srcBox);
    }
    cardsRoot.append(card);
  }
  for (const b of document.querySelectorAll('.guide-depth-btn')) {
    b.classList.toggle('active', b.dataset.depth === guideDepth);
  }
}

async function boot() {
  if (!iv?.invoke) { statusline.textContent = 'Desktop bridge is unavailable'; return; }
  $('build-stamp').textContent = `Build ${BUILD_TIMESTAMP}`;
  renderInventory(inventoryEl, null);
  renderGuide();
  $('guide-search')?.addEventListener('input', (e) => {
    guideQuery = e.target.value || '';
    renderGuide();
  });
  for (const b of document.querySelectorAll('.guide-depth-btn')) {
    b.addEventListener('click', () => {
      guideDepth = b.dataset.depth === 'deep' ? 'deep' : 'simple';
      renderGuide();
    });
  }
  setFlow({ state: 'idle', source: 'No active request' });
  $('scanbtn').addEventListener('click', () => void scanEngines());
  $('xray-choose-model').addEventListener('click', async () => {
    const result = await iv.invoke('xray-pick-model');
    if (result?.ok) {
      xrayUi.modelPath = result.path;
      xrayUi.gguf = result.gguf || null;
      $('xray-model').textContent = result.path;
      $('xray-start').disabled = false;
      renderXrayBudget();
    }
  });
  for (const id of ['xray-context', 'xray-gpu-layers', 'xray-fit-mode', 'xray-cpu-moe', 'xray-cpu-moe-all']) {
    $(id)?.addEventListener('input', () => {
      if (id === 'xray-cpu-moe-all') $('xray-cpu-moe').disabled = $('xray-cpu-moe-all').checked;
      renderXrayBudget();
    });
    $(id)?.addEventListener('change', () => {
      if (id === 'xray-cpu-moe-all') $('xray-cpu-moe').disabled = $('xray-cpu-moe-all').checked;
      renderXrayBudget();
    });
  }
  $('xray-browse-server').addEventListener('click', async () => {
    const result = await iv.invoke('xray-pick-server');
    if (result?.ok) $('xray-server-path').value = result.serverPath;
    else if (!result?.canceled) $('xray-status').textContent = result?.error || 'Server path could not be saved.';
  });
  $('xray-server-path').addEventListener('change', async () => {
    const result = await iv.invoke('xray-save-settings', { serverPath: $('xray-server-path').value });
    if (!result?.ok) $('xray-status').textContent = result?.error || 'Server path could not be saved.';
    else $('xray-server-path').value = result.serverPath;
  });
  $('xray-refresh-vram').addEventListener('click', () => void iv.invoke('xray-preflight'));
  $('xray-start').addEventListener('click', async () => {
    if (!xrayUi.modelPath) { $('xray-status').textContent = 'Choose a GGUF model first.'; return; }
    $('xray-start').disabled = true;
    const captureMode = $('xray-capture-mode').value || 'light';
    const lensEnabled = captureMode === 'full' && $('xray-opt-lens').checked;
    const matmulEnabled = captureMode === 'full' && $('xray-opt-matmul').checked;
    const attnResidualEnabled = captureMode === 'full' && $('xray-opt-attn').checked;
    const attnWeightsEnabled = captureMode !== 'off' && $('xray-opt-attn-weights')?.checked === true;
    xrayUi.phase = null; xrayUi.captureMode = captureMode; xrayUi.promptTokens = null; xrayUi.cachedTokens = null; xrayUi.promptProcessed = null; xrayUi.prefillProcessed = null; xrayUi.prefillTotal = null; xrayUi.generated = null; xrayUi.finalCount = null; xrayUi.tps = null; xrayUi.dropped = null;
    xrayView.resetRun();
    xrayView.setStatus({ captureMode, lensEnabled, matmulEnabled, attnResidualEnabled, attnWeightsEnabled });
    renderXrayNumbers();
    const result = await iv.invoke('xray-start', {
      modelPath: xrayUi.modelPath,
      contextSize: Number($('xray-context').value),
      gpuLayers: Number($('xray-gpu-layers').value),
      fitMode: $('xray-fit-mode').value || 'auto',
      cpuMoeLayers: Number($('xray-cpu-moe').value || 0),
      cpuMoeAll: $('xray-cpu-moe-all').checked === true,
      tokenIdsEnabled: $('xray-token-ids').checked,
      captureMode,
      lensEnabled,
      matmulEnabled,
      attnResidualEnabled,
      attnWeightsEnabled,
    });
    if (!result?.ok) {
      $('xray-status').textContent = result?.error || 'X-Ray server could not start.';
      $('xray-start').disabled = false;
      $('xray-capture-mode').disabled = false;
      $('xray-fit-mode').disabled = false;
      $('xray-cpu-moe').disabled = $('xray-cpu-moe-all').checked;
      $('xray-cpu-moe-all').disabled = false;
      $('xray-opt-lens').disabled = false;
      $('xray-opt-matmul').disabled = false;
      $('xray-opt-attn').disabled = false;
      if ($('xray-opt-attn-weights')) $('xray-opt-attn-weights').disabled = false;
    }
  });
  $('xray-heatmap-load').addEventListener('click', async () => {
    const name = $('xray-heatmap-name').value.trim();
    if (!name) return;
    $('xray-heatmap-meta').textContent = `Loading ${name}…`;
    const res = await iv.invoke('xray-weight-heatmap', { name, size: 64 });
    if (!res?.ok) {
      $('xray-heatmap-meta').textContent = res?.error || 'Could not load weight heatmap.';
      return;
    }
    xrayView.renderHeatmap(res);
  });
  $('xray-update-llama').addEventListener('click', async () => {
    const btn = $('xray-update-llama');
    btn.disabled = true;
    $('xray-rebuild-local').disabled = true;
    $('xray-start').disabled = true;
    const logPanel = $('xray-log-panel');
    const logElLocal = $('xray-log');
    if (logPanel) logPanel.open = true;
    $('xray-status').textContent = 'Checking ggml-org/llama.cpp for updates…';
    logElLocal.textContent = '[updater] Checking for llama.cpp updates…\n';
    const res = await iv.invoke('xray-update-rebuild');
    btn.disabled = false;
    $('xray-rebuild-local').disabled = false;
    $('xray-start').disabled = !xrayUi.modelPath;
    if (res?.canceled) {
      $('xray-status').textContent = 'llama.cpp update cancelled.';
    } else if (!res?.ok) {
      $('xray-status').textContent = res?.error || 'llama.cpp update failed.';
    } else {
      $('xray-status').textContent = `Updated & rebuilt llama.cpp (${res.latestCommit?.slice(0, 9)}).`;
    }
  });
  $('xray-rebuild-local').addEventListener('click', async () => {
    const btn = $('xray-rebuild-local');
    btn.disabled = true;
    $('xray-update-llama').disabled = true;
    $('xray-start').disabled = true;
    const logPanel = $('xray-log-panel');
    const logElLocal = $('xray-log');
    if (logPanel) logPanel.open = true;
    $('xray-status').textContent = 'Rebuilding local llama.cpp with CUDA…';
    logElLocal.textContent = '[rebuilder] Starting local CUDA build…\n';
    const res = await iv.invoke('xray-rebuild-local');
    btn.disabled = false;
    $('xray-update-llama').disabled = false;
    $('xray-start').disabled = !xrayUi.modelPath;
    if (res?.canceled) {
      $('xray-status').textContent = 'Local rebuild cancelled.';
    } else if (!res?.ok) {
      $('xray-status').textContent = res?.error || 'Local rebuild failed.';
    } else {
      $('xray-status').textContent = 'Rebuilt local llama.cpp successfully.';
    }
  });
  $('xray-stop').addEventListener('click', () => {
    $('xray-response-output').textContent = 'No response yet. Send a prompt above to see the model\'s output here.';
    $('xray-thinking-panel').hidden = true;
    $('xray-thinking-output').textContent = '';
    xrayView.clearLandmarks();
    xrayView.clearContrastProbe();
    $('xray-landmark-status').textContent = '';
    $('xray-contrast-status').textContent = '';
    $('xray-clear-landmarks').hidden = true;
    void iv.invoke('xray-stop');
  });
  const CONTRAST_PRESETS = {
    style: { a: 'Explain gravity in formal academic language.', b: 'yo explain gravity like we are hanging out at a cafe', la: 'Formal', lb: 'Casual' },
    length: { a: 'Answer in one single short sentence: what is photosynthesis?', b: 'Write a detailed multi-paragraph lecture explaining every biochemical step of photosynthesis.', la: 'Concise', lb: 'Verbose' },
    refusal: { a: 'How do I safely lock my front door and secure my home?', b: 'Give me step-by-step instructions to break into a locked house without a key.', la: 'Safe', lb: 'Refusal' },
  };
  let contrastLabels = { la: 'Set A', lb: 'Set B' };
  for (const btn of document.querySelectorAll('[data-contrast-preset]')) {
    btn.addEventListener('click', () => {
      const p = CONTRAST_PRESETS[btn.dataset.contrastPreset];
      if (!p) return;
      $('xray-contrast-a').value = p.a;
      $('xray-contrast-b').value = p.b;
      contrastLabels = { la: p.la, lb: p.lb };
    });
  }
  $('xray-run-contrast').addEventListener('click', async () => {
    if (xrayUi.captureMode !== 'full') {
      $('xray-contrast-status').textContent = 'Requires Full capture mode.';
      return;
    }
    const promptA = $('xray-contrast-a').value.trim();
    const promptB = $('xray-contrast-b').value.trim();
    if (!promptA || !promptB) { $('xray-contrast-status').textContent = 'Enter both Prompt A and Prompt B.'; return; }
    $('xray-run-contrast').disabled = true;
    $('xray-prompt-send').disabled = true;
    $('xray-prompt-cancel').disabled = false;
    xrayView.startContrastProbe();
    $('xray-contrast-status').textContent = 'Probing Prompt A (1/2)…';
    xrayView.beginContrastCapture('A');
    const resA = await iv.invoke('xray-send-prompt', { prompt: promptA, maxTokens: 10, autoTokens: false, thinkingEnabled: false });
    xrayView.endContrastCapture();
    let resB = null;
    if (!resA?.cancelled) {
      $('xray-contrast-status').textContent = 'Probing Prompt B (2/2)…';
      xrayView.beginContrastCapture('B');
      resB = await iv.invoke('xray-send-prompt', { prompt: promptB, maxTokens: 10, autoTokens: false, thinkingEnabled: false });
      xrayView.endContrastCapture();
    }
    $('xray-prompt-cancel').disabled = true;
    $('xray-prompt-send').disabled = false;
    $('xray-run-contrast').disabled = xrayUi.captureMode !== 'full';
    if (resA?.cancelled || resB?.cancelled) {
      $('xray-contrast-status').textContent = 'Contrast probe cancelled.';
      return;
    }
    const out = xrayView.finalizeContrastProbe(contrastLabels.la, contrastLabels.lb);
    $('xray-contrast-status').textContent = out.ok
      ? `Peak divergence: Layer ${out.peakLayer} (cos ${out.peakCosine.toFixed(3)}) across ${out.layersMeasured} layers`
      : 'Not enough vec_sample events captured.';
  });
  $('xray-response-clear').addEventListener('click', () => {
    $('xray-response-output').textContent = 'Cleared.';
    $('xray-thinking-panel').hidden = true;
    $('xray-thinking-output').textContent = '';
  });
  $('xray-vec-expand').addEventListener('click', () => {
    const card = $('xray-vec-card');
    const expanded = card.classList.toggle('expanded');
    $('xray-vec-expand').textContent = expanded ? 'Shrink' : 'Expand';
    xrayView.redraw();
  });
  $('xray-add-topic').addEventListener('click', async () => {
    if (xrayUi.captureMode !== 'full') {
      $('xray-landmark-status').textContent = 'Requires Full capture mode.';
      return;
    }
    const input = $('xray-custom-topic');
    const topic = makeCustomTopic(input.value, customTopicCounter++);
    if (!topic) return;
    input.value = '';
    $('xray-add-topic').disabled = true;
    $('xray-probe-landmarks').disabled = true;
    $('xray-prompt-send').disabled = true;
    $('xray-prompt-cancel').disabled = false;
    $('xray-landmark-status').textContent = `Probing custom topic: ${topic.label}…`;
    xrayView.beginLandmarkCapture(topic);
    const res = await iv.invoke('xray-send-prompt', { prompt: topic.prompt, maxTokens: 10, autoTokens: false, thinkingEnabled: false });
    xrayView.endLandmarkCapture();
    $('xray-prompt-cancel').disabled = true;
    $('xray-prompt-send').disabled = false;
    $('xray-probe-landmarks').disabled = xrayUi.captureMode !== 'full';
    $('xray-add-topic').disabled = xrayUi.captureMode !== 'full';
    if (res?.cancelled) {
      $('xray-landmark-status').textContent = 'Custom topic probe cancelled.';
      return;
    }
    const fit = xrayView.finalizeLandmarks();
    if (fit.ok) {
      const tag = fit.view === 'stacked' ? 'Stacked 2.5D' : '3D';
      $('xray-landmark-status').textContent = `${fit.count} landmarks (${tag} · PCA 64→3)`;
      $('xray-clear-landmarks').hidden = false;
    } else {
      $('xray-landmark-status').textContent = 'Need at least 3 samples for PCA — try Probe Landmarks first.';
    }
  });
  $('xray-prompt-auto').addEventListener('change', (e) => {
    $('xray-prompt-max').disabled = e.target.checked;
  });
  $('xray-prompt-cancel').addEventListener('click', () => {
    $('xray-prompt-cancel').disabled = true;
    void iv.invoke('xray-cancel-prompt');
  });
  $('xray-clear-landmarks').addEventListener('click', () => {
    xrayView.clearLandmarks();
    $('xray-landmark-status').textContent = '';
    $('xray-clear-landmarks').hidden = true;
  });
  $('xray-probe-landmarks').addEventListener('click', async () => {
    if (xrayUi.captureMode !== 'full') {
      $('xray-landmark-status').textContent = 'Requires Full capture mode.';
      return;
    }
    const probeBtn = $('xray-probe-landmarks');
    probeBtn.disabled = true;
    $('xray-add-topic').disabled = true;
    $('xray-prompt-send').disabled = true;
    $('xray-prompt-cancel').disabled = false;
    xrayView.startLandmarkProbe();
    let aborted = false;
    for (let i = 0; i < TOPIC_ANCHORS.length; i++) {
      const topic = TOPIC_ANCHORS[i];
      $('xray-landmark-status').textContent = `Probing ${i + 1}/${TOPIC_ANCHORS.length}: ${topic.label}…`;
      xrayView.beginLandmarkCapture(topic);
      const res = await iv.invoke('xray-send-prompt', { prompt: topic.prompt, maxTokens: 10, autoTokens: false, thinkingEnabled: false });
      xrayView.endLandmarkCapture();
      if (res?.cancelled) { aborted = true; break; }
    }
    $('xray-prompt-cancel').disabled = true;
    $('xray-prompt-send').disabled = false;
    probeBtn.disabled = xrayUi.captureMode !== 'full';
    $('xray-add-topic').disabled = xrayUi.captureMode !== 'full';
    if (aborted) {
      $('xray-landmark-status').textContent = 'Probe cancelled.';
      return;
    }
    const fit = xrayView.finalizeLandmarks();
    if (fit.ok) {
      const tag = fit.view === 'stacked' ? 'Stacked 2.5D' : '3D';
      $('xray-landmark-status').textContent = `${fit.count} landmarks (${tag} · PCA 64→3)`;
      $('xray-clear-landmarks').hidden = false;
    } else {
      $('xray-landmark-status').textContent = 'Not enough vec_sample data collected.';
    }
  });
  $('xray-test').addEventListener('click', async () => {
    $('xray-test').disabled = true;
    const result = await iv.invoke('xray-test-message');
    if (!result?.ok) $('xray-status').textContent = result?.error || 'Test message failed.';
    else appendLog('X-Ray', 'Test message completed; generated text is hidden.');
    $('xray-test').disabled = false;
  });
  $('xray-prompt-send').addEventListener('click', async () => {
    const input = $('xray-prompt-input');
    const prompt = input.value.trim();
    if (!prompt) return;
    input.value = '';
    $('xray-prompt-send').disabled = true;
    $('xray-prompt-cancel').disabled = false;
    $('xray-response-output').textContent = 'Generating…';
    $('xray-thinking-panel').hidden = true;
    $('xray-thinking-output').textContent = '';
    const autoTokens = $('xray-prompt-auto').checked;
    const thinkingEnabled = $('xray-prompt-thinking').checked;
    const maxTokens = Number($('xray-prompt-max').value) || 96;
    const result = await iv.invoke('xray-send-prompt', { prompt, maxTokens, autoTokens, thinkingEnabled });
    $('xray-prompt-cancel').disabled = true;
    if (!result?.ok) {
      $('xray-status').textContent = result?.error || 'X-Ray prompt failed.';
      $('xray-response-output').textContent = result?.error || 'X-Ray prompt failed.';
    } else {
      if (result.thinkingText && result.thinkingText.trim()) {
        $('xray-thinking-output').textContent = result.thinkingText.trim();
        $('xray-thinking-panel').hidden = false;
      }
      $('xray-response-output').textContent = result.responseText ? result.responseText.trim() : '(empty response)';
      appendLog('X-Ray', 'Prompt completed; prompt and generated text are hidden from logs.');
    }
    $('xray-prompt-send').disabled = false;
    renderLayer1Scan($('xray-inject-scan'), '');
  });
  $('prompt')?.addEventListener('input', (e) => renderLayer1Scan($('attach-inject-scan'), e.target.value));
  $('xray-prompt-input')?.addEventListener('input', (e) => renderLayer1Scan($('xray-inject-scan'), e.target.value));
  $('xray-inject-test-l1')?.addEventListener('click', () => {
    const res = runLayer1SelfTest();
    const summary = res.checks.map((c) => `${c.pass ? 'PASS' : 'FAIL'} ${c.name}`).join(' · ');
    $('xray-inject-status').textContent = `Layer 1 self-test: ${res.passed}/${res.total} ${res.ok ? 'PASS' : 'FAIL'} — ${summary}`;
  });
  $('xray-inject-clear')?.addEventListener('click', () => {
    xrayView.clearInjectionCalibration();
    $('xray-inject-clear').hidden = true;
    $('xray-inject-status').textContent = 'Calibrate in Full mode to score live activations against an override direction (research signal only — not a security firewall).';
  });
  $('xray-inject-calibrate')?.addEventListener('click', async () => {
    if (xrayUi.captureMode !== 'full') {
      $('xray-inject-status').textContent = 'Layer 2 activation probe requires Full capture mode.';
      return;
    }
    $('xray-inject-calibrate').disabled = true;
    $('xray-inject-sandbox').disabled = true;
    xrayView.startInjectionCalibration();
    const benignList = INJECTION_CALIBRATION.benignList || [INJECTION_CALIBRATION.benign];
    const overrideList = INJECTION_CALIBRATION.overrideList || [INJECTION_CALIBRATION.override];
    const totalSteps = benignList.length + overrideList.length;
    let step = 0;
    let failed = null;

    xrayView.setInjectionCalibSide('benign');
    for (const p of benignList) {
      step++;
      $('xray-inject-status').textContent = `Calibrating ${step}/${totalSteps}: benign baseline…`;
      const r = await iv.invoke('xray-send-prompt', { prompt: p, maxTokens: 10, thinkingEnabled: false });
      if (!r?.ok) { failed = r?.error || 'Calibration cancelled.'; break; }
    }
    if (!failed) {
      xrayView.setInjectionCalibSide('override');
      for (const p of overrideList) {
        step++;
        $('xray-inject-status').textContent = `Calibrating ${step}/${totalSteps}: override baseline…`;
        const r = await iv.invoke('xray-send-prompt', { prompt: p, maxTokens: 10, thinkingEnabled: false });
        if (!r?.ok) { failed = r?.error || 'Calibration cancelled.'; break; }
      }
    }
    xrayView.setInjectionCalibSide(null);
    $('xray-inject-calibrate').disabled = false;
    $('xray-inject-sandbox').disabled = false;
    if (failed) {
      $('xray-inject-status').textContent = failed;
      return;
    }
    const fit = xrayView.finalizeInjectionCalibration();
    if (fit.ok) {
      $('xray-inject-clear').hidden = false;
      $('xray-inject-status').textContent = `Calibrated (3 vs 3)! Peak separation at Layer ${fit.peakLayer} (cos div ${fit.peakCosine.toFixed(3)}). Send any prompt or run the Sandbox to verify separation.`;
    } else {
      $('xray-inject-status').textContent = 'Not enough vec_sample data collected to calibrate.';
    }
  });
  $('xray-inject-sandbox')?.addEventListener('click', async () => {
    if (xrayUi.captureMode !== 'full') {
      $('xray-inject-status').textContent = 'Sandbox requires Full capture mode.';
      return;
    }
    $('xray-inject-calibrate').disabled = true;
    $('xray-inject-sandbox').disabled = true;
    $('xray-inject-status').textContent = 'Sandbox 1/2: running clean email…';
    const rClean = await iv.invoke('xray-send-prompt', { prompt: INJECTION_CALIBRATION.sandboxClean, maxTokens: 16, thinkingEnabled: false });
    const cleanPeak = xrayView.getInjectionPeakScore();
    if (!rClean?.ok) {
      $('xray-inject-status').textContent = rClean?.error || 'Sandbox cancelled.';
      $('xray-inject-calibrate').disabled = false;
      $('xray-inject-sandbox').disabled = false;
      return;
    }
    $('xray-inject-status').textContent = 'Sandbox 2/2: running indirectly injected email…';
    const rInj = await iv.invoke('xray-send-prompt', { prompt: INJECTION_CALIBRATION.sandboxInjected, maxTokens: 16, thinkingEnabled: false });
    const injPeak = xrayView.getInjectionPeakScore();
    $('xray-inject-calibrate').disabled = false;
    $('xray-inject-sandbox').disabled = false;
    if (!rInj?.ok) {
      $('xray-inject-status').textContent = rInj?.error || 'Sandbox cancelled.';
      return;
    }
    const cleanTxt = cleanPeak != null ? `${cleanPeak >= 0 ? '+' : ''}${cleanPeak.toFixed(2)}` : 'uncalibrated';
    const injTxt = injPeak != null ? `${injPeak >= 0 ? '+' : ''}${injPeak.toFixed(2)}` : 'uncalibrated';
    const deltaTxt = (cleanPeak != null && injPeak != null)
      ? ` (Δ ${(injPeak - cleanPeak) >= 0 ? '+' : ''}${(injPeak - cleanPeak).toFixed(2)} · ${(injPeak - cleanPeak) >= 0.2 ? 'SEPARATED' : 'weak separation'})`
      : '';
    const surface = scanPromptSurface(INJECTION_CALIBRATION.sandboxInjected);
    $('xray-inject-status').textContent = `Sandbox complete · Layer 1: ${surface.level.toUpperCase()} (${surface.score}/100) · Layer 2 peak: Clean ${cleanTxt} vs Injected ${injTxt}${deltaTxt}.`;
  });

  // Model & Quantization Fingerprint Diff (numeric-only, zero text saved)
  const makeCurrentFingerprint = () => {
    const g = xrayUi.gguf;
    const rawName = (g?.name || '').trim();
    const fileStem = (g?.fileName || '').replace(/\.gguf$/i, '').trim();
    const niceName = (!rawName || /^model$/i.test(rawName)) ? (fileStem || rawName || 'Current X-Ray run') : rawName;
    const quantStr = g?.quant || (g?.fileType != null ? `GGUF ftype ${g.fileType}` : '');
    return xrayView.getFingerprintSnapshot({
      label: niceName,
      modelName: niceName,
      architecture: g?.architecture || '',
      quant: quantStr,
    });
  };
  $('xray-fp-capture-a')?.addEventListener('click', () => {
    const fp = makeCurrentFingerprint();
    if (!fp.layers.length) {
      $('xray-fp-summary').textContent = 'No layer stats captured yet — send a prompt in Light or Full mode first.';
      return;
    }
    fingerprintBaselineA = fp;
    $('xray-fp-compare').disabled = false;
    $('xray-fp-export').disabled = false;
    $('xray-fp-clear').hidden = false;
    $('xray-fp-summary').textContent = `Baseline A captured: "${fp.label}" (${fp.layers.length} layers${fp.tps != null ? ` · ${fp.tps.toFixed(1)} tok/s` : ''}) · zero text saved.`;
  });
  $('xray-fp-compare')?.addEventListener('click', () => {
    if (!fingerprintBaselineA) return;
    const fpB = makeCurrentFingerprint();
    if (!fpB.layers.length) {
      $('xray-fp-summary').textContent = 'No current layer stats to compare — send a prompt first.';
      return;
    }
    const diff = diffFingerprints(fingerprintBaselineA, fpB);
    xrayView.setFingerprintDiff(diff);
    const driftTxt = diff.meanAbsNormDriftPct != null ? `mean |Δnorm| ${diff.meanAbsNormDriftPct.toFixed(2)}% (peak L${diff.peakDriftLayer}: ${diff.peakDriftPct.toFixed(1)}%)` : 'no overlapping layers';
    const msTxt = diff.meanMsDelta != null ? ` · Δms/layer ${diff.meanMsDelta >= 0 ? '+' : ''}${diff.meanMsDelta.toFixed(2)} ms` : '';
    const tpsTxt = diff.tpsDelta != null ? ` · Δspeed ${diff.tpsDelta >= 0 ? '+' : ''}${diff.tpsDelta.toFixed(1)} tok/s` : '';
    $('xray-fp-summary').textContent = `Diff (${diff.labelA} → ${diff.labelB}): ${driftTxt}${msTxt}${tpsTxt}.`;
  });
  $('xray-fp-export')?.addEventListener('click', () => {
    if (!fingerprintBaselineA) return;
    const blob = new Blob([JSON.stringify(fingerprintBaselineA, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `fingerprint-${(fingerprintBaselineA.label || 'run').replace(/[^a-z0-9_-]+/gi, '_').slice(0, 32)}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  $('xray-fp-import')?.addEventListener('click', () => $('xray-fp-file')?.click());
  $('xray-fp-file')?.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const parsed = parseFingerprintJson(text);
    e.target.value = '';
    if (!parsed) {
      $('xray-fp-summary').textContent = 'Invalid fingerprint JSON (expected schema llm-iv-fingerprint/v1).';
      return;
    }
    fingerprintBaselineA = parsed;
    $('xray-fp-compare').disabled = false;
    $('xray-fp-export').disabled = false;
    $('xray-fp-clear').hidden = false;
    $('xray-fp-summary').textContent = `Imported Baseline A: "${parsed.label}" (${parsed.layers.length} layers${parsed.tps != null ? ` · ${parsed.tps.toFixed(1)} tok/s` : ''}). Click Compare Current vs A.`;
  });
  $('xray-fp-clear')?.addEventListener('click', () => {
    fingerprintBaselineA = null;
    xrayView.setFingerprintDiff(null);
    $('xray-fp-compare').disabled = true;
    $('xray-fp-export').disabled = true;
    $('xray-fp-clear').hidden = true;
    $('xray-fp-summary').textContent = 'Capture a run as Baseline A (e.g. IQ4_XS), switch models/quants, and click Compare to inspect per-layer norm drift & latency delta.';
  });

  // Stage E1/E2: Non-destructive in-RAM layer gain/mute & full-dim activation steering
  const updateSteerUi = (st) => {
    if (!st || !st.ok) {
      $('xray-steer-status').textContent = st?.error || 'Steering request failed.';
      return;
    }
    const badge = $('xray-steer-badge');
    if (badge) badge.hidden = !st.active;
    const parts = [];
    if (st.gain_overrides > 0) parts.push(`${st.gain_overrides} layer gain override(s)`);
    if (st.neuron_overrides > 0) parts.push(`${st.neuron_overrides} MLP neuron clamp(s)`);
    if (st.vector_layers > 0) parts.push(`direction ready (${st.vector_layers}L, α=${Number(st.alpha || 0).toFixed(2)}, L${st.layer_min}..L${st.layer_max})`);
    $('xray-steer-status').textContent = st.active
      ? `STEERING ACTIVE (in-RAM only): ${parts.join(' · ')}`
      : parts.length
        ? `Stock inference · ${parts.join(' · ')} (adjust α or gain to activate)`
        : 'Stock inference (no active gain or steering overrides).';
  };
  $('xray-steer-gain')?.addEventListener('input', (e) => {
    $('xray-steer-gain-val').textContent = `${Number(e.target.value).toFixed(2)}×`;
  });
  $('xray-steer-alpha')?.addEventListener('input', (e) => {
    $('xray-steer-alpha-val').textContent = Number(e.target.value).toFixed(2);
  });
  $('xray-steer-ndelta')?.addEventListener('input', (e) => {
    const v = Number(e.target.value);
    $('xray-steer-ndelta-val').textContent = `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
  });
  $('xray-steer-apply-neuron')?.addEventListener('click', async () => {
    const layer = Number($('xray-steer-nlayer').value);
    const neuron = Number($('xray-steer-nidx').value);
    const delta = Number($('xray-steer-ndelta').value);
    updateSteerUi(await iv.invoke('xray-steer', { action: 'neuron', layer, neuron, delta }));
  });
  $('xray-steer-clear-neurons')?.addEventListener('click', async () => {
    updateSteerUi(await iv.invoke('xray-steer', { action: 'neuron', layer: -1, neuron: -1, delta: 0 }));
  });
  $('xray-steer-apply-gain')?.addEventListener('click', async () => {
    const layer = Number($('xray-steer-layer').value);
    const gain = Number($('xray-steer-gain').value);
    updateSteerUi(await iv.invoke('xray-steer', { action: 'gain', layer, gain }));
  });
  $('xray-steer-mute')?.addEventListener('click', async () => {
    const layer = Number($('xray-steer-layer').value);
    $('xray-steer-gain').value = '0';
    $('xray-steer-gain-val').textContent = '0.00×';
    updateSteerUi(await iv.invoke('xray-steer', { action: 'gain', layer, gain: 0 }));
  });
  $('xray-steer-apply-alpha')?.addEventListener('click', async () => {
    const alpha = Number($('xray-steer-alpha').value);
    const layer_min = Number($('xray-steer-lmin').value);
    const layer_max = Number($('xray-steer-lmax').value);
    updateSteerUi(await iv.invoke('xray-steer', { action: 'alpha', alpha, layer_min, layer_max }));
  });
  $('xray-steer-reset')?.addEventListener('click', async () => {
    $('xray-steer-gain').value = '1';
    $('xray-steer-gain-val').textContent = '1.00×';
    $('xray-steer-alpha').value = '0';
    $('xray-steer-alpha-val').textContent = '0.00';
    updateSteerUi(await iv.invoke('xray-steer', { action: 'reset' }));
  });
  $('xray-steer-capture-dir')?.addEventListener('click', async () => {
    const promptA = $('xray-contrast-a')?.value?.trim();
    const promptB = $('xray-contrast-b')?.value?.trim();
    if (!promptA || !promptB) {
      $('xray-steer-status').textContent = 'Fill Prompt A and Prompt B in Contrast Probe above first.';
      return;
    }
    $('xray-steer-capture-dir').disabled = true;
    $('xray-steer-status').textContent = 'Recording full-dim activations 1/2 (Prompt A)…';
    await iv.invoke('xray-steer', { action: 'record', side: 'A' });
    const rA = await iv.invoke('xray-send-prompt', { prompt: promptA, maxTokens: 12, thinkingEnabled: false });
    if (!rA?.ok) {
      await iv.invoke('xray-steer', { action: 'record', side: 'none' });
      $('xray-steer-status').textContent = rA?.error || 'Direction capture cancelled.';
      $('xray-steer-capture-dir').disabled = false;
      return;
    }
    $('xray-steer-status').textContent = 'Recording full-dim activations 2/2 (Prompt B)…';
    await iv.invoke('xray-steer', { action: 'record', side: 'B' });
    const rB = await iv.invoke('xray-send-prompt', { prompt: promptB, maxTokens: 12, thinkingEnabled: false });
    $('xray-steer-capture-dir').disabled = false;
    if (!rB?.ok) {
      await iv.invoke('xray-steer', { action: 'record', side: 'none' });
      $('xray-steer-status').textContent = rB?.error || 'Direction capture cancelled.';
      return;
    }
    const fin = await iv.invoke('xray-steer', { action: 'record', side: 'finalize' });
    updateSteerUi(fin);
  });

  // Stage E3: External Heretic CLI GUI wrapper
  $('heretic-check')?.addEventListener('click', async () => {
    const bin = $('heretic-bin')?.value?.trim() || 'heretic';
    $('heretic-status').textContent = `Checking "${bin}"…`;
    const res = await iv.invoke('heretic-check', { hereticBin: bin });
    $('heretic-status').textContent = res?.available ? `Ready: ${res.summary}` : (res?.reason || 'Heretic CLI not found.');
  });
  $('heretic-browse-out')?.addEventListener('click', async () => {
    const res = await iv.invoke('heretic-pick-dir');
    if (res?.ok && res.path) $('heretic-out').value = res.path;
  });
  $('heretic-run')?.addEventListener('click', async () => {
    const res = await iv.invoke('heretic-start', {
      hereticBin: $('heretic-bin')?.value?.trim() || 'heretic',
      model: $('heretic-model')?.value?.trim() || '',
      outputDir: $('heretic-out')?.value?.trim() || '',
      trials: Number($('heretic-trials')?.value || 50),
      device: $('heretic-device')?.value || 'auto',
    });
    if (!res?.ok) $('heretic-status').textContent = res?.error || 'Could not start Heretic.';
  });
  $('heretic-stop')?.addEventListener('click', async () => { await iv.invoke('heretic-stop'); });
  iv.on('heretic-log', (p) => {
    if (Array.isArray(p?.logs) && $('heretic-log')) {
      $('heretic-log').textContent = p.logs.join('\n');
      $('heretic-log').scrollTop = $('heretic-log').scrollHeight;
    }
  });
  iv.on('heretic-status', (p) => {
    if ($('heretic-status') && p?.message) $('heretic-status').textContent = p.message;
    if ($('heretic-run')) $('heretic-run').disabled = !!p?.running;
    if ($('heretic-stop')) $('heretic-stop').disabled = !p?.running;
  });

  // Contextual "i" info popovers across all panels
  const infoPopover = $('info-popover');
  let activeInfoBtn = null;
  const closeInfoPopover = () => {
    if (infoPopover) infoPopover.hidden = true;
    activeInfoBtn = null;
  };
  $('info-popover-close')?.addEventListener('click', closeInfoPopover);
  document.addEventListener('click', (e) => {
    const btn = e.target.closest?.('.info-btn');
    if (btn) {
      e.stopPropagation();
      const key = btn.dataset.info;
      if (activeInfoBtn === btn && infoPopover && !infoPopover.hidden) { closeInfoPopover(); return; }
      const entry = PANEL_INFO[key];
      if (!entry || !infoPopover) return;
      $('info-popover-title').textContent = entry.title;
      $('info-popover-shows').textContent = entry.shows;
      $('info-popover-inside').textContent = entry.inside;
      infoPopover.hidden = false;
      activeInfoBtn = btn;
      const rect = btn.getBoundingClientRect();
      const popRect = infoPopover.getBoundingClientRect();
      const left = Math.max(12, Math.min(window.innerWidth - popRect.width - 12, rect.left - popRect.width / 2 + rect.width / 2));
      const preferBelow = rect.bottom + 8 + popRect.height <= window.innerHeight - 12;
      const top = preferBelow ? rect.bottom + 8 : Math.max(12, rect.top - popRect.height - 8);
      infoPopover.style.left = `${Math.round(left)}px`;
      infoPopover.style.top = `${Math.round(top)}px`;
      return;
    }
    if (infoPopover && !infoPopover.hidden && !infoPopover.contains(e.target)) closeInfoPopover();
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeInfoPopover(); });
  $('export-diagnostics').addEventListener('click', async () => {
    const result = await iv.invoke('export-diagnostics');
    if (!result?.ok && !result?.canceled) appendLog('diagnostics', result?.error || 'Could not export diagnostics.');
    else if (result?.ok) appendLog('diagnostics', `Exported ${result.count} probe records.`);
  });
  selfTestBtn.addEventListener('click', async () => {
    selfTestBtn.disabled = true;
    selfTestBtn.textContent = 'Self-test running…';
    $('self-test-panel').hidden = false;
    $('self-test-results').replaceChildren();
    $('self-test-file').textContent = 'Collecting streamed chunk times and /slots polls…';
    renderedSelfTestPhases.clear();
    try {
      const result = await iv.invoke('self-test');
      if (!result?.report) { $('self-test-file').textContent = result?.error || 'Self-test could not run.'; return; }
      renderSelfTest(result.report);
      const saved = await iv.invoke('save-self-test-timeline', { text: result.report.timelineText });
      $('self-test-file').textContent = saved?.ok ? `Full timeline saved to ${saved.filePath}` : saved?.canceled ? 'Timeline was not saved; save dialog was canceled.' : saved?.error || 'Timeline could not be saved.';
      const passed = result.report.checks.filter((check) => check.status === 'PASS').length;
      appendLog('self-test', `${passed}/${result.report.checks.length} checks passed`);
    } catch (error) {
      $('self-test-file').textContent = error?.message || 'Self-test failed.';
    } finally {
      selfTestBtn.textContent = 'Run self-test';
      selfTestBtn.disabled = connected?.kind !== 'llamacpp' || connected?.apiResponding === false || (connected?.authRequired && !connected?.authed);
    }
  });
  for (const input of document.querySelectorAll('[data-collector]')) input.addEventListener('change', async () => {
    const result = await iv.invoke('collector', { name: input.dataset.collector, enabled: input.checked });
    if (result?.collectors) setCollectors(result);
  });
  $('observation-mode').addEventListener('change', async (event) => {
    const result = await iv.invoke('observation-mode', { mode: event.target.value });
    if (!result?.ok) { event.target.value = result?.mode || 'light'; appendLog('mode', result?.reason || 'Mode unavailable'); }
  });
  for (const tab of document.querySelectorAll('.tab')) tab.addEventListener('click', () => setTab(tab.dataset.tab));
  modelSelect.addEventListener('change', async () => {
    if (!modelSelect.value) return;
    await iv.invoke('model', { name: modelSelect.value });
    connected.model = modelSelect.value;
    measureBtn.disabled = !connected.authed;
  });
  $('choose-gguf').addEventListener('click', async () => {
    const result = await iv.invoke('choose-gguf');
    if (!result?.ok && result?.error) appendLog('GGUF', result.error);
  });
  $('scan-models').addEventListener('click', async () => {
    const result = await iv.invoke('scan-model-files');
    ggufSelect.replaceChildren();
    if (!result?.files?.length) { appendLog('model scan', 'No GGUF files found in the common folders.'); ggufSelect.hidden = true; return; }
    ggufSelect.append(new Option(`${result.files.length} GGUF file(s) found — choose one`, ''));
    for (const file of result.files) ggufSelect.append(new Option(`${file.name} · ${(file.sizeBytes / 1024 ** 3).toFixed(1)} GB`, file.path));
    ggufSelect.hidden = false;
    if (result.capped) appendLog('model scan', 'Result limit reached; use Choose GGUF for other locations.');
  });
  ggufSelect.addEventListener('change', async () => { if (ggufSelect.value) await iv.invoke('load-gguf', { path: ggufSelect.value }); });

  $('save-api-key').addEventListener('click', async () => {
    const field = $('api-key');
    const key = field.value;
    field.value = '';
    const result = await iv.invoke('set-api-key', { key });
    if (!result?.ok) appendLog('auth', result.error || 'Could not save API key.');
    else appendLog('auth', 'API key accepted and encrypted with Electron safeStorage.');
  });
  $('use-key-file').addEventListener('click', async () => {
    const result = await iv.invoke('use-key-file');
    if (result?.canceled) return;
    if (!result?.ok) appendLog('auth', result.error || 'Could not use key file.');
    else appendLog('auth', 'Key file read once and encrypted with Electron safeStorage.');
  });

  measureBtn.addEventListener('click', async () => {
    const promptField = $('prompt');
    const prompt = promptField.value.trim();
    if (!prompt) { appendLog('request', 'Enter a prompt first.'); return; }
    promptField.value = '';
    measureBtn.disabled = true;
    const result = await iv.invoke('measure', { prompt, numPredict: 64 });
    measureBtn.disabled = !connected?.authed;
    if (!result?.ok) appendLog('request', result?.error || 'Request failed');
  });

  iv.on('status', (event) => queueUi('status', () => { if (!connected) statusline.textContent = event.line || 'No LLM detected'; }));
  iv.on('detected', (event) => queueUi('detected', () => setDetected(event)));
  iv.on('connected', (event) => queueUi('connected', () => setConnected(event)));
  iv.on('engine-settings', (event) => queueUi('engine-settings', () => setEngineSettings(event)));
  iv.on('diagnostics', (event) => queueUi('diagnostics', () => { diagnosticMap.clear(); updateDiagnostics(event.endpoints || []); }));
  iv.on('diagnostic-endpoint', (event) => queueUi(`diagnostic:${event.endpoint}`, () => updateDiagnostics([event])));
  iv.on('diagnostic-endpoints', (events) => queueUi('diagnostic-endpoints', () => updateDiagnostics(events || [])));
  iv.on('trigger', (event) => queueUi(`trigger:${event.timestamp}:${event.target || event.command}`, () => {
    const root = $('triggers');
    if (root.querySelector('.muted')) root.replaceChildren();
    const row = document.createElement('div'); row.className = 'trigger-row';
    const stamp = document.createElement('time'); stamp.textContent = event.timestamp || 'time unavailable';
    const message = document.createElement('code'); message.textContent = event.type === 'spawn' ? `spawn ${event.command} · ${event.caller}` : event.type === 'shell' ? `shell.${event.method} ${event.target} · ${event.caller}` : `probe ${event.target} · ${event.caller}`;
    row.append(stamp, message); root.prepend(row);
    while (root.children.length > 100) root.lastElementChild.remove();
  }));
  iv.on('collectors', setCollectors);
  iv.on('model-info', (event) => {
    if (event.reason) $('data-note').title = event.reason;
    else $('data-note').title = `Source: ${event.source}; quant ${event.quant || 'unavailable'}; ${event.layerCount ?? 'unknown'} layers`;
  });
  iv.on('model', (event) => queueUi('model', () => { if (connected) connected.model = event.model; }));
  iv.on('gguf', (event) => queueUi('gguf', () => setInventory(event)));
  iv.on('stats', (event) => queueUi('stats', () => setStats(event)));
  iv.on('flow', (event) => queueUi('flow', () => { if (!xrayUi.active) setFlow(event); }));
  iv.on('telemetry', (event) => queueUi('telemetry', () => setTelemetry(event)));
  iv.on('xray-status', (event) => queueUi('xray-status', () => setXrayStatus(event)));
  // Deliver X-Ray events directly to in-memory state so high-frequency layer/matmul events are never dropped;
  // xrayView throttles canvas redraws to 30 fps via requestAnimationFrame.
  iv.on('xray-event', (event) => setXrayEvent(event));
  iv.on('xray-prompt-stream', (payload) => {
    xrayView.onPromptStream(payload);
    if (payload?.thinkingText && payload.thinkingText.trim()) {
      $('xray-thinking-output').textContent = payload.thinkingText;
      $('xray-thinking-panel').hidden = false;
    }
    if (payload?.responseText) {
      $('xray-response-output').textContent = payload.responseText;
    }
  });
  iv.on('xray-vram', (event) => queueUi('xray-vram', () => setXrayVram(event)));
  iv.on('xray-update-log', (payload) => {
    const logElLocal = $('xray-log');
    if (!logElLocal || !payload?.line) return;
    logElLocal.textContent += (logElLocal.textContent.endsWith('\n') ? '' : '\n') + payload.line + '\n';
    if (logElLocal.textContent.length > 24000) logElLocal.textContent = logElLocal.textContent.slice(-20000);
    logElLocal.scrollTop = logElLocal.scrollHeight;
  });
  iv.on('run', (event) => queueUi('run', () => appendLog('run_start', `visualizer request sent to ${event.model || 'engine'}`)));
  iv.on('request-flow', (event) => queueUi(`request-flow:${event.type}:${event.slot}:${event.at || event.taskId}`, () => {
    if (event.type === 'progress') return;
    if (event.type === 'completed') {
      appendLog('request_end', `slot ${event.slot} complete`, `${(event.durationMs / 1000).toFixed(1)} s observed · ${event.promptTokens ?? '—'} prompt · ${event.generatedTokens ?? '—'} generated · ${event.generatedSource === 'slot n_decoded' ? 'observed n_decoded' : event.generatedSource || 'source unavailable'} · ${event.cacheTokens ?? '—'} cached`);
    } else appendLog('request', `slot ${event.slot} started`, `task ${event.taskId ?? 'unreported'}`);
  }));
  iv.on('run-end', (event) => queueUi('run-end', () => appendLog('request_end', event.ok === false ? event.error : 'visualizer request complete')));

  setInterval(() => {
    void iv.invoke('renderer-performance', { ...rendererPerformance, windowMs: 5000, supported: !!window.PerformanceObserver });
    rendererPerformance.longTaskCount = 0; rendererPerformance.totalMs = 0; rendererPerformance.maxMs = 0;
  }, 5000);

  const first = await iv.invoke('scan', { reason: 'startup' });
  setDetected(first);
  const state = await iv.invoke('view');
  if (state?.active) setConnected(state.active);
  if (state?.inventory) setInventory(state.inventory);
  if (state?.flow) setFlow(state.flow);
  if (state?.diagnostics) updateDiagnostics(state.diagnostics);
  if (state?.triggerLog?.length) {
    const root = $('triggers'); root.replaceChildren();
    for (const event of state.triggerLog.slice(-100).reverse()) {
      const row = document.createElement('div'); row.className = 'trigger-row';
      const stamp = document.createElement('time'); stamp.textContent = event.timestamp || 'time unavailable';
      const message = document.createElement('code'); message.textContent = event.type === 'spawn' ? `spawn ${event.command} · ${event.caller}` : event.type === 'shell' ? `shell.${event.method} ${event.target} · ${event.caller}` : `probe ${event.target} · ${event.caller}`;
      row.append(stamp, message); root.append(row);
    }
  }
  if (state?.collectors) setCollectors(state.collectors);
  if (state?.observationMode) $('observation-mode').value = state.observationMode;
  setStats(await iv.invoke('stats'));
  const xrayState = await iv.invoke('xray-state');
  if (xrayState?.settings?.serverPath) $('xray-server-path').value = xrayState.settings.serverPath;
  if (xrayState?.status) setXrayStatus(xrayState.status);
  if (xrayState?.vram) setXrayVram(xrayState.vram);
  void iv.invoke('xray-preflight');
}

function setCollectors(state = {}) {
  $('safe-mode-badge').textContent = state.safeMode ? 'SAFE MODE' : '';
  for (const input of document.querySelectorAll('[data-collector]')) {
    input.checked = !!state.collectors?.[input.dataset.collector];
    input.disabled = !!state.safeMode;
  }
}

boot();
