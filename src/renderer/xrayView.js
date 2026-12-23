// Live X-Ray visualization panels (Layer Strip, 3D Vector Path, Matrices Firing).
// Updates in-memory state synchronously on incoming IPC events and redraws via
// requestAnimationFrame capped at 30 fps so the renderer stays light.

import { computeContrastDivergence, computeTopicSeparationByLayer, fitPca3d, projectPca3d } from '../core/pca.js';
import { scoreInjectionDirection } from '../core/injectionScan.js';
import { buildRunFingerprint } from '../core/fingerprint.js';

const TARGET_FRAME_MS = 1000 / 30;
const MAX_TRAIL_TOKENS = 6;

function fmt(value, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : '—';
}

function formatLensPct(prob) {
  if (!Number.isFinite(prob) || prob <= 0) return '0%';
  const pct = prob * 100;
  if (pct >= 10) return `${pct.toFixed(0)}%`;
  if (pct >= 1) return `${pct.toFixed(1)}%`;
  if (pct >= 0.01) return `${pct.toFixed(2)}%`;
  return '<0.01%';
}

function unitVec(vec) {
  if (!Array.isArray(vec) || !vec.length) return vec;
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-8) return vec.slice();
  const out = new Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

function robustScale(values, fallback = 1e-4) {
  if (!values.length) return fallback;
  const sorted = values.slice().sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * 0.95)));
  return Math.max(fallback, sorted[idx]);
}

function drawLabelPill(ctx, text, x, y, color) {
  ctx.font = '600 10px "IBM Plex Mono", Consolas, monospace';
  const tw = ctx.measureText(text).width;
  const padX = 4;
  const boxH = 14;
  ctx.fillStyle = 'rgba(13, 17, 19, 0.86)';
  ctx.fillRect(x - padX, y - 10, tw + padX * 2, boxH);
  ctx.strokeStyle = color;
  ctx.lineWidth = 0.8;
  ctx.globalAlpha = 0.55;
  ctx.strokeRect(x - padX, y - 10, tw + padX * 2, boxH);
  ctx.globalAlpha = 1;
  ctx.fillStyle = color;
  ctx.textAlign = 'left';
  ctx.fillText(text, x, y);
}

function lerpColor(t) {
  // Cool blue (#4fb0e8) -> warm sand (#d3b0a5) -> coral (#d98a6f)
  const c = Math.max(0, Math.min(1, t));
  let r, g, b;
  if (c < 0.5) {
    const k = c * 2;
    r = Math.round(79 + (211 - 79) * k);
    g = Math.round(176 + (176 - 176) * k);
    b = Math.round(232 + (165 - 232) * k);
  } else {
    const k = (c - 0.5) * 2;
    r = Math.round(211 + (217 - 211) * k);
    g = Math.round(176 + (138 - 176) * k);
    b = Math.round(165 + (111 - 165) * k);
  }
  return `rgb(${r},${g},${b})`;
}

function resizeCanvas(canvas) {
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(rect.width * dpr);
  const h = Math.round(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

export function createXrayView(elements) {
  const state = {
    capture: 'off',
    probed: false,
    nLayers: 0,
    hiddenSize: 0,
    capabilities: [],
    phase: null,
    promptTokens: null,
    cachedTokens: null,
    promptProcessed: null,
    prefillProcessed: null,
    prefillTotal: null,
    tokenIdx: 0,
    tps: null,
    dropped: 0,
    metric: 'norm',
    nodeKind: 'l_out',
    // Latest per-layer stats indexed by layer number
    layersLOut: [],
    layersAttn: [],
    activeLayer: -1,
    hoverLayer: -1,
    // 3D vector trajectories: array of { tokenIdx, points: Map<layer, number[]> } (full 64-dim vectors)
    trails: [],
    currentTrail: null,
    // Independent per-view PCA & Topic Landmarks (3D Trajectory vs Stacked 2.5D never interfere)
    viewProbes: {
      trajectory: { pca: null, landmarks: [], probeBuckets: new Map() },
      stacked: { pca: null, landmarks: [], probeBuckets: new Map() },
    },
    probeByLayer: new Map(), // Map<layer, Map<topicId, number[][]>>
    topicSepByLayer: new Map(),
    activeProbeTopic: null,
    activeProbeView: null,
    // Layer 2 Deep Prompt Injection / Override Activation Probe
    injectCalibSide: null, // 'benign' | 'override' | null
    injectByLayerBenign: new Map(),
    injectByLayerOverride: new Map(),
    injectModel: null, // { peakLayer, peakCosine, meanBenign, meanOverride }
    injectLiveScore: null,
    injectPeakScore: null,
    // Contrast Probe (Prompt A vs Prompt B)
    contrastSide: null, // 'A' | 'B' | null
    contrastByLayerA: new Map(),
    contrastByLayerB: new Map(),
    contrastResult: null, // { byLayer, peakLayer, peakCosine, labelA, labelB }
    // Dynamically discovered attention type per layer from real matmul weights ('full' | 'linear')
    layerAttnType: new Map(),
    // Orbit camera for 3D projection
    vecMode: 'trajectory', // 'trajectory' | 'stacked'
    stackSlice: 'all',     // 'all' | 'focus'
    yaw: 0.65,
    pitch: 0.35,
    zoom: 1.0,
    dragging: false,
    lastMouse: { x: 0, y: 0 },
    // Matmul activity
    matmulHeat: [],
    matmulRecent: [],
    matmulTotal: 0,
    lastMatmul: null,
    matmulEnabled: false,
    attnResidualEnabled: false,
    attnWeightsEnabled: false,
    lensEnabled: false,
    // Attention Spotlight (opt-in kq_soft_max-N with -fa off): Map<layer, { kvLen, positions, weights }>
    attnByLayer: new Map(),
    attnTotal: 0,
    // Model & Quantization Fingerprint Diff (numeric-only comparison)
    fpDiff: null,
    // Logit Lens latest guesses per sampled layer: Map<layer, { tokenIdx, top: [{token, id, p}] }>
    lensByLayer: new Map(),
    // MoE Routing (M7): Map<layer, { experts: number[], weights: number[] }>, plus running hit counts & topic specialists
    nExperts: 0,
    nExpertsUsed: 0,
    routeByLayer: new Map(),
    expertHits: new Map(),
    routeTotal: 0,
    expertTopicHits: new Map(),   // Map<"L12·E42", Map<topicId, { label, color, hits }>>
    expertSpecialists: new Map(), // Map<"L12·E42", { topicId, label, color, share, total }>
    liveSpecialistHits: new Map(),// Map<"L12·E42", { label, color, share, hits }>
    hoverRoute: null,             // { layer, expert }
    hoverGridExpert: -1,
    lastGridBox: null,            // { x, y, w, h, cols, rows, nExperts, layerIdx }
    lastMatmulKey: '',
    // Speculative decoding rounds (Stage C spec_round events)
    specRounds: 0,
    specDrafted: 0,
    specAccepted: 0,
    specLastSource: null,
    specLastMs: null,
    // Live Thinking vs Answering subphase
    subphase: null,
    thinkingChunks: 0,
    answerChunks: 0,
    thinkingMs: null,
    answerMs: null,
    // Single-token slow-mo layer replay recorder
    recording: null,
    recorded: null,
    replayActive: false,
    replayPlaying: false,
    replayLayer: 0,
    replaySpeed: 5, // layers per second
    replayAccum: 0,
    lastTickMs: 0,
    // Render loop state
    dirty: true,
    rafId: 0,
    lastDrawMs: 0,
  };

  function makeRecording(tokenIdx) {
    return {
      tokenIdx,
      layersLOut: new Map(),
      layersAttn: new Map(),
      vecsLOut: new Map(),
      vecsAttn: new Map(),
      matmulsByLayer: new Map(),
    };
  }

  function resetRun() {
    state.layersLOut = [];
    state.layersAttn = [];
    state.activeLayer = -1;
    state.trails = [];
    state.currentTrail = null;
    state.matmulHeat = [];
    state.matmulRecent = [];
    state.matmulTotal = 0;
    state.lastMatmul = null;
    state.lensByLayer.clear();
    state.routeByLayer.clear();
    state.expertHits.clear();
    state.liveSpecialistHits.clear();
    state.routeTotal = 0;
    state.attnByLayer.clear();
    state.attnTotal = 0;
    state.specRounds = 0;
    state.specDrafted = 0;
    state.specAccepted = 0;
    state.specLastSource = null;
    state.specLastMs = null;
    state.injectLiveScore = null;
    state.injectPeakScore = null;
    state.subphase = null;
    state.thinkingChunks = 0;
    state.answerChunks = 0;
    state.thinkingMs = null;
    state.answerMs = null;
    state.recording = null;
    state.replayActive = false;
    state.replayPlaying = false;
    state.cachedTokens = null;
    state.promptProcessed = null;
    state.prefillProcessed = null;
    state.prefillTotal = null;
    state.tokenIdx = 0;
    syncReplayUi();
    state.dirty = true;
  }

  function syncReplayUi() {
    const maxL = Math.max(0, state.nLayers - 1);
    const hasRec = !!state.recorded && state.recorded.layersLOut.size > 0;
    if (elements.replayToggle) {
      elements.replayToggle.disabled = !hasRec;
      elements.replayToggle.textContent = state.replayActive ? 'Back to Live' : 'Step Replay';
      elements.replayToggle.classList.toggle('active', state.replayActive);
    }
    if (elements.replayPlay) {
      elements.replayPlay.disabled = !hasRec;
      elements.replayPlay.textContent = state.replayPlaying ? 'Pause' : 'Play';
    }
    if (elements.replayPrev) elements.replayPrev.disabled = !hasRec;
    if (elements.replayNext) elements.replayNext.disabled = !hasRec;
    if (elements.replaySlider) {
      elements.replaySlider.disabled = !hasRec;
      elements.replaySlider.max = String(maxL);
      if (state.replayActive) elements.replaySlider.value = String(Math.min(state.replayLayer, maxL));
    }
    if (elements.replayLabel) {
      elements.replayLabel.textContent = !hasRec
        ? 'No token recorded yet'
        : state.replayActive
          ? `Replay token #${state.recorded.tokenIdx} · Layer ${state.replayLayer} / ${maxL}`
          : `Recorded token #${state.recorded.tokenIdx} ready (${state.recorded.layersLOut.size} layers)`;
    }
  }

  function scheduleDraw() {
    state.dirty = true;
    if (state.rafId) return;
    state.rafId = requestAnimationFrame(tick);
  }

  function tick(now) {
    state.rafId = 0;
    if (now - state.lastDrawMs < TARGET_FRAME_MS) {
      state.rafId = requestAnimationFrame(tick);
      return;
    }
    const dtSec = state.lastTickMs ? Math.min(0.25, (now - state.lastTickMs) / 1000) : 0;
    state.lastTickMs = now;
    state.lastDrawMs = now;
    let keepAnimating = false;
    if (state.replayActive && state.replayPlaying && state.nLayers > 0) {
      state.replayAccum += dtSec * state.replaySpeed;
      if (state.replayAccum >= 1) {
        const steps = Math.floor(state.replayAccum);
        state.replayAccum -= steps;
        state.replayLayer = (state.replayLayer + steps) % state.nLayers;
        syncReplayUi();
        state.dirty = true;
      }
      keepAnimating = true;
    }
    // Decay matmul heat smoothly
    for (let i = 0; i < state.matmulHeat.length; i++) {
      if (state.matmulHeat[i] > 0.01) {
        state.matmulHeat[i] *= 0.86;
        keepAnimating = true;
      } else {
        state.matmulHeat[i] = 0;
      }
    }
    if (state.dirty || keepAnimating) {
      state.dirty = false;
      drawAll();
    }
    if (keepAnimating) {
      state.rafId = requestAnimationFrame(tick);
    }
  }

  function onEvent(event = {}, uiSnapshot = {}) {
    if (Number.isFinite(uiSnapshot.tps)) state.tps = uiSnapshot.tps;
    if (event.type === 'capabilities') {
      if (event.capture) state.capture = event.capture;
      if (typeof event.matmul_enabled === 'boolean') state.matmulEnabled = event.matmul_enabled;
      if (typeof event.attn_residual_enabled === 'boolean') state.attnResidualEnabled = event.attn_residual_enabled;
      if (typeof event.attn_weights_enabled === 'boolean') state.attnWeightsEnabled = event.attn_weights_enabled;
      if (typeof event.lens_enabled === 'boolean') state.lensEnabled = event.lens_enabled;
      scheduleDraw();
      return;
    }
    if (event.type === 'dropped') {
      if (Number.isFinite(event.count)) state.dropped = event.count;
      scheduleDraw();
      return;
    }
    if (event.type === 'run_start') {
      resetRun();
      state.phase = 'Prefill';
      if (event.capture) state.capture = event.capture;
      if (typeof event.probed === 'boolean') state.probed = event.probed;
      if (Number.isFinite(event.n_layers) && event.n_layers > 0) state.nLayers = event.n_layers;
      if (Number.isFinite(event.hidden_size) && event.hidden_size > 0) state.hiddenSize = event.hidden_size;
      if (Number.isFinite(event.n_experts) && event.n_experts > 0) state.nExperts = event.n_experts;
      if (Number.isFinite(event.n_experts_used) && event.n_experts_used > 0) state.nExpertsUsed = event.n_experts_used;
      if (Array.isArray(event.capabilities)) state.capabilities = event.capabilities;
      state.promptTokens = Number.isFinite(event.prompt_tokens) ? event.prompt_tokens : null;
      scheduleDraw();
      return;
    }
    if (event.type === 'spec_round') {
      state.specRounds += 1;
      if (Number.isFinite(event.drafted) && event.drafted > 0) state.specDrafted += event.drafted;
      if (Number.isFinite(event.accepted) && event.accepted >= 0) state.specAccepted += event.accepted;
      if (event.source) state.specLastSource = event.source;
      if (Number.isFinite(event.ms)) state.specLastMs = event.ms;
      scheduleDraw();
      return;
    }
    if (event.type === 'prefill_progress') {
      state.phase = 'Prefill';
      state.prefillProcessed = Number.isFinite(event.processed) ? event.processed : null;
      state.prefillTotal = Number.isFinite(event.total) ? event.total : null;
      scheduleDraw();
      return;
    }
    if (event.type === 'phase') {
      state.phase = event.phase === 'prefill' ? 'Prefill' : event.phase === 'decode' ? 'Decode' : state.phase;
      if (event.phase === 'decode') {
        state.cachedTokens = Number.isFinite(event.cached_tokens) ? event.cached_tokens : null;
        state.promptProcessed = Number.isFinite(event.prompt_tokens_processed) ? event.prompt_tokens_processed : null;
      }
      scheduleDraw();
      return;
    }
    if (event.type === 'layer') {
      const idx = event.layer;
      if (Number.isFinite(idx) && idx >= 0) {
        if (idx + 1 > state.nLayers) state.nLayers = idx + 1;
        const recObj = {
          layer: idx,
          tokenIdx: event.token_idx,
          norm: event.norm,
          mean: event.mean,
          std: event.std,
          max_abs: event.max_abs,
          ms: event.ms,
        };
        const target = event.node === 'attn_residual' ? state.layersAttn : state.layersLOut;
        target[idx] = recObj;
        state.activeLayer = idx;
        if (Number.isFinite(event.token_idx)) state.tokenIdx = event.token_idx;
        if (!state.activeProbeTopic) {
          const tok = Number.isFinite(event.token_idx) ? event.token_idx : state.tokenIdx;
          if (!state.recording || state.recording.tokenIdx !== tok) {
            if (state.recording && state.recording.layersLOut.size > 0) {
              state.recorded = state.recording;
              syncReplayUi();
            }
            state.recording = makeRecording(tok);
          }
          (event.node === 'attn_residual' ? state.recording.layersAttn : state.recording.layersLOut).set(idx, recObj);
        }
      }
      scheduleDraw();
      return;
    }
    if (event.type === 'vec_sample') {
      const idx = event.layer;
      const node = event.node || 'l_out';
      if (Number.isFinite(idx) && idx >= 0 && Array.isArray(event.values) && event.values.length >= 3) {
        if (!state.activeProbeTopic && state.recording) {
          (node === 'attn_residual' ? state.recording.vecsAttn : state.recording.vecsLOut).set(idx, event.values.slice());
        }
        if (node === state.nodeKind) {
          if (state.activeProbeTopic) {
            const uVec = unitVec(event.values);
            let layerMap = state.probeByLayer.get(idx);
            if (!layerMap) { layerMap = new Map(); state.probeByLayer.set(idx, layerMap); }
            let topicVecs = layerMap.get(state.activeProbeTopic.id);
            if (!topicVecs) { topicVecs = []; layerMap.set(state.activeProbeTopic.id, topicVecs); }
            topicVecs.push(uVec);

            const targetView = state.activeProbeView || state.vecMode || 'trajectory';
            const vp = state.viewProbes[targetView] || state.viewProbes.trajectory;
            const totalL = Math.max(state.nLayers, idx + 1, 1);
            const minLayer = totalL > 4 ? Math.floor(totalL * 0.38) : 0;
            const maxLayer = targetView === 'stacked' && totalL > 6 ? Math.ceil(totalL * 0.78) : totalL - 1;
            if (idx >= minLayer && idx <= maxLayer) {
              let bucket = vp.probeBuckets.get(state.activeProbeTopic.id);
              if (!bucket) {
                bucket = { topic: state.activeProbeTopic, vectors: [] };
                vp.probeBuckets.set(state.activeProbeTopic.id, bucket);
              }
              bucket.vectors.push(uVec);
            }
          }
          if (state.injectCalibSide === 'benign' || state.injectCalibSide === 'override') {
            const targetMap = state.injectCalibSide === 'benign' ? state.injectByLayerBenign : state.injectByLayerOverride;
            let list = targetMap.get(idx);
            if (!list) { list = []; targetMap.set(idx, list); }
            list.push(unitVec(event.values));
          } else if (state.injectModel && idx === state.injectModel.peakLayer) {
            const score = scoreInjectionDirection(unitVec(event.values), state.injectModel.meanBenign, state.injectModel.meanOverride);
            if (score != null) {
              state.injectLiveScore = score;
              state.injectPeakScore = state.injectPeakScore == null ? score : Math.max(state.injectPeakScore, score);
            }
          }
          if (state.contrastSide === 'A' || state.contrastSide === 'B') {
            const targetMap = state.contrastSide === 'A' ? state.contrastByLayerA : state.contrastByLayerB;
            let list = targetMap.get(idx);
            if (!list) { list = []; targetMap.set(idx, list); }
            list.push(event.values.slice());
          }
          const tok = Number.isFinite(event.token_idx) ? event.token_idx : state.tokenIdx;
          if (!state.currentTrail || state.currentTrail.tokenIdx !== tok) {
            state.currentTrail = { tokenIdx: tok, points: new Map() };
            state.trails.push(state.currentTrail);
            while (state.trails.length > MAX_TRAIL_TOKENS) state.trails.shift();
          }
          state.currentTrail.points.set(idx, event.values.slice());
        }
      }
      scheduleDraw();
      return;
    }
    if (event.type === 'matmul') {
      state.matmulTotal++;
      const layer = Number.isFinite(event.layer) ? event.layer : -1;
      if (layer >= 0) {
        if (layer + 1 > state.nLayers) state.nLayers = layer + 1;
        state.matmulHeat[layer] = 1.0;
      }
      state.lastMatmul = { layer, tensor: event.tensor || 'unknown', node: event.node || '' };
      if (event.tensor) {
        if (layer >= 0 && !state.layerAttnType.has(layer)) {
          if (event.tensor.includes('ssm_') || event.tensor.includes('linear_attn')) {
            state.layerAttnType.set(layer, 'linear');
          } else if (event.tensor.includes('.attn_q.') || event.tensor.includes('.attn_k.') || event.tensor.includes('.attn_v.')) {
            state.layerAttnType.set(layer, 'full');
          }
        }
        state.matmulRecent.unshift(state.lastMatmul);
        if (state.matmulRecent.length > 18) state.matmulRecent.length = 18;
        if (!state.activeProbeTopic && state.recording && layer >= 0) {
          let list = state.recording.matmulsByLayer.get(layer);
          if (!list) { list = []; state.recording.matmulsByLayer.set(layer, list); }
          if (list.length < 24) list.push(state.lastMatmul);
        }
      }
      scheduleDraw();
      return;
    }
    if (event.type === 'lens') {
      if (Number.isFinite(event.layer) && Array.isArray(event.top)) {
        state.lensByLayer.set(event.layer, { tokenIdx: event.token_idx, top: event.top });
      }
      scheduleDraw();
      return;
    }
    if (event.type === 'route') {
      if (Number.isFinite(event.layer) && Array.isArray(event.experts)) {
        state.routeTotal++;
        state.routeByLayer.set(event.layer, { experts: event.experts, weights: event.weights || [] });
        for (const ex of event.experts) {
          if (ex + 1 > state.nExperts) state.nExperts = ex + 1;
          const pairKey = `L${event.layer}·E${ex}`;
          if (state.activeProbeTopic) {
            let tMap = state.expertTopicHits.get(pairKey);
            if (!tMap) { tMap = new Map(); state.expertTopicHits.set(pairKey, tMap); }
            const cur = tMap.get(state.activeProbeTopic.id) || { label: state.activeProbeTopic.label, color: state.activeProbeTopic.color, hits: 0 };
            cur.hits += 1;
            tMap.set(state.activeProbeTopic.id, cur);
          } else {
            state.expertHits.set(pairKey, (state.expertHits.get(pairKey) || 0) + 1);
            const spec = state.expertSpecialists.get(pairKey);
            if (spec) {
              const live = state.liveSpecialistHits.get(pairKey) || { ...spec, hits: 0 };
              live.hits += 1;
              state.liveSpecialistHits.set(pairKey, live);
            }
          }
        }
      }
      scheduleDraw();
      return;
    }
    if (event.type === 'attn') {
      if (Number.isFinite(event.layer) && Array.isArray(event.positions) && event.positions.length) {
        state.attnTotal++;
        state.attnByLayer.set(event.layer, {
          kvLen: Number.isFinite(event.kv_len) ? event.kv_len : 0,
          positions: event.positions,
          weights: event.weights || [],
        });
      }
      scheduleDraw();
      return;
    }
    if (event.type === 'token') {
      state.phase = 'Decode';
      if (Number.isFinite(event.token_idx)) state.tokenIdx = event.token_idx;
      scheduleDraw();
      return;
    }
    if (event.type === 'stop') {
      state.phase = 'Complete';
      if (!state.activeProbeTopic && state.recording && state.recording.layersLOut.size > 0) {
        state.recorded = state.recording;
        syncReplayUi();
      }
      scheduleDraw();
    }
  }

  function setStatus(status = {}) {
    if (status.captureMode) state.capture = status.captureMode;
    if (typeof status.matmulEnabled === 'boolean') state.matmulEnabled = status.matmulEnabled;
    if (typeof status.attnResidualEnabled === 'boolean') state.attnResidualEnabled = status.attnResidualEnabled;
    if (typeof status.lensEnabled === 'boolean') state.lensEnabled = status.lensEnabled;
    scheduleDraw();
  }

  function onPromptStream(info = {}) {
    if (info.subphase) state.subphase = info.subphase;
    if (Number.isFinite(info.thinkingChunks)) state.thinkingChunks = info.thinkingChunks;
    if (Number.isFinite(info.answerChunks)) state.answerChunks = info.answerChunks;
    if (Number.isFinite(info.thinkingMs)) state.thinkingMs = info.thinkingMs;
    if (Number.isFinite(info.answerMs)) state.answerMs = info.answerMs;
    scheduleDraw();
  }

  function renderHeatmap(data) {
    const info = resizeCanvas(elements.heatmapCanvas);
    if (!info || !data?.ok || !Array.isArray(data.values)) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);
    const rows = data.rows || 1;
    const cols = data.cols || 1;
    const maxAbs = Math.max(1e-6, Math.abs(data.min || 0), Math.abs(data.max || 0));
    const cw = w / cols;
    const ch = h / rows;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = data.values[r * cols + c] || 0;
        const n = Math.max(-1, Math.min(1, v / maxAbs));
        if (n >= 0) {
          const k = n;
          ctx.fillStyle = `rgb(${Math.round(20 + 210 * k)},${Math.round(28 + 110 * k)},${Math.round(34 + 78 * k)})`;
        } else {
          const k = -n;
          ctx.fillStyle = `rgb(${Math.round(20 + 59 * k)},${Math.round(28 + 148 * k)},${Math.round(34 + 198 * k)})`;
        }
        ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
    if (elements.heatmapMeta) {
      elements.heatmapMeta.textContent = `${data.name} · ${data.dtype} · [${data.dims?.join('×')}] · range [${fmt(data.min, 4)}, ${fmt(data.max, 4)}] · approximate`;
    }
  }

  function drawHeader() {
    if (elements.badge) {
      elements.badge.textContent = 'CAPTURE: ' + String(state.capture || 'off').toUpperCase();
      elements.badge.className = 'xray-cap-badge mode-' + (state.capture || 'off');
    }
    if (elements.shape) {
      elements.shape.textContent = state.nLayers > 0
        ? `${state.nLayers} layers × ${state.hiddenSize || '—'} hidden`
        : 'Awaiting first run (graph dimensions probed automatically)';
    }
    if (elements.liveSummary) {
      const cacheStr = state.cachedTokens != null
        ? `Cache: ${state.cachedTokens} cached / ${state.promptProcessed ?? '—'} eval`
        : 'Cache: —';
      const prefillStr = state.phase === 'Prefill' && state.prefillTotal
        ? ` · Prefill ${state.prefillProcessed ?? 0}/${state.prefillTotal}`
        : '';
      const flags = state.capture === 'full'
        ? ` [${state.lensEnabled ? 'Lens' : 'NoLens'}${state.matmulEnabled ? '+Matmul' : ''}${state.attnResidualEnabled ? '+AttnRes' : ''}]`
        : '';
      const subTag = state.phase === 'Decode' && state.subphase ? ` (${state.subphase})` : '';
      elements.liveSummary.textContent =
        `Phase: ${state.phase || 'idle'}${subTag}${prefillStr} · Token #${state.tokenIdx || 0} · ` +
        `Observer speed: ${state.tps != null ? state.tps.toFixed(1) + ' tok/s' : '—'}${flags} · ${cacheStr} · Dropped: ${state.dropped}`;
    }
    if (elements.loopDiagram) {
      const activeKey = state.phase === 'Prefill'
        ? 'prefill'
        : state.phase === 'Complete'
          ? 'stop'
          : state.phase === 'Decode'
            ? (state.subphase === 'thinking' ? 'thinking' : state.subphase === 'answering' ? 'answering' : 'forward')
            : '';
      const hasSpec = state.specRounds > 0;
      const specNode = elements.loopDiagram.querySelector('[data-loop="spec"]');
      const specArrow = elements.loopDiagram.querySelector('[data-loop-arrow="spec"]');
      if (specNode) specNode.hidden = !hasSpec;
      if (specArrow) specArrow.hidden = !hasSpec;
      for (const node of elements.loopDiagram.querySelectorAll('[data-loop]')) {
        const k = node.dataset.loop;
        node.classList.toggle('active', k === activeKey || (state.phase === 'Decode' && (k === 'forward' || (k === 'spec' && hasSpec))));
      }
      if (elements.loopMeta) {
        const tStr = state.thinkingMs != null ? ` · think ${state.thinkingChunks} (${(state.thinkingMs / 1000).toFixed(1)}s)` : '';
        const aStr = state.answerMs != null ? ` · answer ${state.answerChunks} (${(state.answerMs / 1000).toFixed(1)}s)` : '';
        const sStr = hasSpec
          ? ` · spec ${state.specAccepted}/${state.specDrafted} (${state.specDrafted > 0 ? ((state.specAccepted / state.specDrafted) * 100).toFixed(0) : 0}%${state.specLastSource ? ` ${state.specLastSource}` : ''})`
          : '';
        elements.loopMeta.textContent = `iter ${state.tokenIdx || 0}${sStr}${tStr}${aStr} · outer loop: no harness connected`;
      }
    }
    if (elements.caps) {
      if (!state.capabilities.length) {
        elements.caps.textContent = 'Capabilities will populate on first run_start.';
      } else {
        elements.caps.replaceChildren();
        for (const cap of state.capabilities) {
          const pill = document.createElement('span');
          pill.className = 'xray-cap-pill ' + (cap.available ? 'ok' : 'missing');
          pill.textContent = cap.name + (cap.available ? '' : ' · n/a');
          pill.title = cap.available ? `${cap.name}: detected in compute graph` : (cap.reason || 'not available');
          elements.caps.append(pill);
        }
      }
    }
    if (elements.nodeSelect) {
      const attnOpt = elements.nodeSelect.querySelector('option[value="attn_residual"]');
      if (attnOpt) attnOpt.disabled = !state.attnResidualEnabled;
      if (!state.attnResidualEnabled && state.nodeKind !== 'l_out') {
        state.nodeKind = 'l_out';
        elements.nodeSelect.value = 'l_out';
      }
    }
  }

  function drawLogitLens() {
    if (!elements.lensRows) return;
    if (elements.lensStatus) {
      elements.lensStatus.textContent = state.lensEnabled
        ? `${state.lensByLayer.size} sampled layers · token #${state.tokenIdx || 0}`
        : 'Off (enable Full mode + Logit Lens)';
    }
    if (!state.lensEnabled) {
      elements.lensRows.textContent = 'Logit Lens is off. Enable Full capture mode + Logit Lens (GPU) and restart X-Ray.';
      return;
    }
    if (!state.lensByLayer.size) {
      elements.lensRows.textContent = 'Waiting for single-token decode Logit Lens events…';
      return;
    }
    const layers = [...state.lensByLayer.keys()].sort((a, b) => a - b);
    elements.lensRows.replaceChildren();
    for (const layer of layers) {
      const entry = state.lensByLayer.get(layer);
      const row = document.createElement('div');
      row.className = 'xray-lens-row';
      const tag = document.createElement('span');
      tag.className = 'xray-lens-layer';
      tag.textContent = 'L' + String(layer).padStart(2, '0');
      row.append(tag);
      const guesses = document.createElement('div');
      guesses.className = 'xray-lens-guesses';
      const topList = (entry?.top || []).slice(0, 5);
      for (let gi = 0; gi < topList.length; gi++) {
        const g = topList[gi];
        const pill = document.createElement('span');
        pill.className = 'xray-lens-pill';
        const pctStr = formatLensPct(g.p);
        const cleanTok = String(g.token || '').replace(/\n/g, '↵').replace(/\t/g, '→') || '·';
        pill.textContent = `${cleanTok} ${pctStr}`;
        pill.style.borderColor = (Number.isFinite(g.p) && (g.p >= 0.5 || (gi === 0 && g.p >= 0.005))) ? '#4fb0e8' : '#26343c';
        guesses.append(pill);
      }
      row.append(guesses);
      elements.lensRows.append(row);
    }
  }

  function drawLayerStrip() {
    const info = resizeCanvas(elements.layerCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    const useReplay = state.replayActive && state.recorded;
    const rows = useReplay
      ? [...(state.nodeKind === 'attn_residual' ? state.recorded.layersAttn : state.recorded.layersLOut).values()].reduce((arr, r) => { arr[r.layer] = r; return arr; }, [])
      : (state.nodeKind === 'attn_residual' ? state.layersAttn : state.layersLOut);
    const count = Math.max(state.nLayers, rows.length);

    const isTopicSep = state.metric === 'topic_sep';
    const isContrast = state.metric === 'contrast';

    if (isTopicSep) {
      if (!state.topicSepByLayer.size) {
        drawCenteredNote(ctx, w, h, 'Per-layer Topic Separation not measured yet.', 'Click Probe Landmarks in Full mode to compute cosine separation across layers.');
        return;
      }
      drawScalarLayerSeries(ctx, w, h, count, (i) => state.topicSepByLayer.get(i), 'Topic separation (mean pairwise cosine dist)');
      return;
    }
    if (isContrast) {
      if (!state.contrastResult?.byLayer?.size) {
        drawCenteredNote(ctx, w, h, 'Contrast Probe (A vs B) not run yet.', 'Use the Contrast Probe bar below in Full mode to measure per-layer divergence.');
        return;
      }
      drawScalarLayerSeries(ctx, w, h, count, (i) => state.contrastResult.byLayer.get(i)?.cosineDist, `Contrast (${state.contrastResult.labelA} vs ${state.contrastResult.labelB}) · cosine dist`);
      return;
    }

    if (state.capture === 'off') {
      drawCenteredNote(ctx, w, h, 'Layer statistics unavailable in Off mode.', 'Switch Capture mode to Light or Full and restart X-Ray.');
      return;
    }
    if (!count || rows.every((r) => !r)) {
      drawCenteredNote(ctx, w, h, 'Waiting for live decode layer events…', 'Click Test message or send a prompt below.');
      return;
    }

    const padL = 44, padR = 12, padT = 16, padB = 26;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    let maxVal = 1e-6;
    for (let i = 0; i < count; i++) {
      const r = rows[i];
      if (!r) continue;
      const v = Number(r[state.metric]);
      if (Number.isFinite(v) && v > maxVal) maxVal = v;
    }

    // Horizontal guide lines
    ctx.strokeStyle = '#1b242a';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#6f7a80';
    ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'right';
    for (let g = 0; g <= 3; g++) {
      const frac = g / 3;
      const y = padT + plotH * (1 - frac);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText((maxVal * frac).toFixed(maxVal >= 10 ? 1 : 2), padL - 6, y + 3);
    }

    const step = plotW / count;
    const barW = Math.max(2, step - 1.5);
    for (let i = 0; i < count; i++) {
      const r = rows[i];
      const x = padL + i * step;
      if (r && Number.isFinite(r[state.metric])) {
        const normFrac = Math.max(0, Math.min(1, r[state.metric] / maxVal));
        const bh = Math.max(2, normFrac * plotH);
        const y = padT + plotH - bh;
        const isCursor = useReplay && i === state.replayLayer;
        const isFuture = useReplay && i > state.replayLayer;
        ctx.fillStyle = (i === state.hoverLayer || isCursor) ? '#ffffff' : lerpColor(normFrac);
        ctx.globalAlpha = isFuture ? 0.2 : 1.0;
        ctx.fillRect(x, y, barW, bh);
        ctx.globalAlpha = 1.0;
      } else {
        ctx.fillStyle = '#182127';
        ctx.fillRect(x, padT + plotH - 2, barW, 2);
      }
      if (i === 0 || i === count - 1 || i % 8 === 0) {
        ctx.fillStyle = '#6f7a80';
        ctx.textAlign = 'center';
        ctx.fillText(String(i), x + barW / 2, h - 8);
      }
      const attnType = state.layerAttnType.get(i);
      if (attnType) {
        ctx.fillStyle = attnType === 'full' ? '#4fb0e8' : '#3a4952';
        ctx.fillRect(x, padT + plotH + 2, barW, 3);
      }
    }

    // Hover / Replay readout
    if (elements.layerReadout) {
      const inspectIdx = state.hoverLayer >= 0 ? state.hoverLayer : (useReplay ? state.replayLayer : state.activeLayer);
      const r = inspectIdx >= 0 ? rows[inspectIdx] : null;
      const attnTag = inspectIdx >= 0 && state.layerAttnType.has(inspectIdx)
        ? (state.layerAttnType.get(inspectIdx) === 'full' ? ' · Full attn' : ' · Linear/SSM')
        : '';
      elements.layerReadout.textContent = r
        ? `${useReplay ? '[REPLAY] ' : ''}Layer ${r.layer} (${state.nodeKind}${attnTag}) · norm ${fmt(r.norm)} · mean ${fmt(r.mean, 4)} · std ${fmt(r.std, 3)} · max|x| ${fmt(r.max_abs)} · ${fmt(r.ms, 2)} ms`
        : 'Hover a layer bar for exact statistics.';
    }
  }

  function drawScalarLayerSeries(ctx, w, h, count, getter, title) {
    const padL = 44, padR = 12, padT = 16, padB = 26;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    let maxVal = 1e-6;
    for (let i = 0; i < count; i++) {
      const v = getter(i);
      if (Number.isFinite(v) && v > maxVal) maxVal = v;
    }
    ctx.strokeStyle = '#1b242a';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#6f7a80';
    ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'right';
    for (let g = 0; g <= 3; g++) {
      const frac = g / 3;
      const y = padT + plotH * (1 - frac);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText((maxVal * frac).toFixed(3), padL - 6, y + 3);
    }
    const step = plotW / Math.max(1, count);
    const barW = Math.max(2, step - 1.5);
    for (let i = 0; i < count; i++) {
      const v = getter(i);
      const x = padL + i * step;
      if (Number.isFinite(v)) {
        const frac = Math.max(0, Math.min(1, v / maxVal));
        const bh = Math.max(2, frac * plotH);
        ctx.fillStyle = i === state.hoverLayer ? '#ffffff' : lerpColor(frac);
        ctx.fillRect(x, padT + plotH - bh, barW, bh);
      }
      if (i === 0 || i === count - 1 || i % 8 === 0) {
        ctx.fillStyle = '#6f7a80';
        ctx.textAlign = 'center';
        ctx.fillText(String(i), x + barW / 2, h - 8);
      }
      const attnType = state.layerAttnType.get(i);
      if (attnType) {
        ctx.fillStyle = attnType === 'full' ? '#4fb0e8' : '#3a4952';
        ctx.fillRect(x, padT + plotH + 2, barW, 3);
      }
    }
    if (elements.layerReadout) {
      const idx = state.hoverLayer >= 0 ? state.hoverLayer : (state.contrastResult?.peakLayer ?? 0);
      const val = getter(idx);
      const attnTag = state.layerAttnType.has(idx) ? (state.layerAttnType.get(idx) === 'full' ? ' · Full attn' : ' · Linear/SSM') : '';
      elements.layerReadout.textContent = Number.isFinite(val)
        ? `${title} · Layer ${idx}${attnTag}: ${val.toFixed(4)}`
        : `${title} · Hover a layer bar for exact value.`;
    }
  }

  function drawVector3d() {
    if (state.vecMode === 'stacked') {
      drawStackedLayers();
      return;
    }
    if (state.vecMode === 'grid') {
      drawLayerGrid();
      return;
    }
    const info = resizeCanvas(elements.vecCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    if (state.capture !== 'full') {
      drawCenteredNote(ctx, w, h, '3D Vector Path requires Full capture mode.', 'Switch Capture mode to Full and restart X-Ray.');
      return;
    }
    const vp = state.viewProbes.trajectory;
    const activePca = vp.pca;
    const activeLandmarks = vp.landmarks;
    if (!state.trails.length && !activeLandmarks.length) {
      drawCenteredNote(ctx, w, h, 'Waiting for vec_sample events…', 'Drag to orbit once tokens stream, or click Probe Landmarks.');
      return;
    }

    // Unit-normalize direction before projection so final-layer norm spikes never crush landmarks
    const to3d = (vec) => {
      const u = unitVec(vec);
      return activePca ? projectPca3d(activePca, u) : [u[0] || 0, u[1] || 0, u[2] || 0];
    };

    const useReplay = state.replayActive && state.recorded;
    const sourceTrails = useReplay
      ? [{
        tokenIdx: state.recorded.tokenIdx,
        points: new Map(
          [...(state.nodeKind === 'attn_residual' ? state.recorded.vecsAttn : state.recorded.vecsLOut).entries()]
            .filter(([layer]) => layer <= state.replayLayer)
        ),
      }]
      : state.trails;

    // Project trails and compute robust 95th-percentile bounding scale across trails + landmarks
    const coordMags = [];
    const projectedTrails = [];
    for (const trail of sourceTrails) {
      const pts = new Map();
      for (const [layer, vec] of trail.points.entries()) {
        const p3 = to3d(vec);
        pts.set(layer, p3);
        coordMags.push(Math.max(Math.abs(p3[0]), Math.abs(p3[1]), Math.abs(p3[2])));
      }
      projectedTrails.push({ tokenIdx: trail.tokenIdx, points: pts });
    }
    for (const lm of activeLandmarks) {
      coordMags.push(Math.max(Math.abs(lm.centroid[0]), Math.abs(lm.centroid[1]), Math.abs(lm.centroid[2])));
      for (const p3 of lm.cloud) {
        coordMags.push(Math.max(Math.abs(p3[0]), Math.abs(p3[1]), Math.abs(p3[2])));
      }
    }
    const maxCoord = robustScale(coordMags, 1e-4) * 1.15;

    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const scale = Math.min(w, h) * 0.36 * state.zoom;
    const cx = w * 0.5, cyScreen = h * 0.52;

    const project = (x, y, z) => {
      const nx = Math.max(-1.6, Math.min(1.6, x / maxCoord));
      const ny = Math.max(-1.6, Math.min(1.6, y / maxCoord));
      const nz = Math.max(-1.6, Math.min(1.6, z / maxCoord));
      const rx = nx * cy - nz * sy;
      const rz = nx * sy + nz * cy;
      const ry = ny * cp - rz * sp;
      const rz2 = ny * sp + rz * cp;
      const persp = 2.6 / (2.6 - rz2 * 0.65);
      return { sx: cx + rx * scale * persp, sy: cyScreen - ry * scale * persp, depth: rz2 };
    };

    // Draw subtle 3D axes
    const origin = project(0, 0, 0);
    const axes = activePca
      ? [
        { v: [maxCoord, 0, 0], label: 'PC1', color: '#355060' },
        { v: [0, maxCoord, 0], label: 'PC2', color: '#355060' },
        { v: [0, 0, maxCoord], label: 'PC3', color: '#355060' },
      ]
      : [
        { v: [maxCoord, 0, 0], label: 'p0', color: '#355060' },
        { v: [0, maxCoord, 0], label: 'p1', color: '#355060' },
        { v: [0, 0, maxCoord], label: 'p2', color: '#355060' },
      ];
    ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
    ctx.lineWidth = 1;
    for (const ax of axes) {
      const end = project(ax.v[0], ax.v[1], ax.v[2]);
      ctx.strokeStyle = ax.color;
      ctx.beginPath(); ctx.moveTo(origin.sx, origin.sy); ctx.lineTo(end.sx, end.sy); ctx.stroke();
      ctx.fillStyle = '#6f7a80';
      ctx.textAlign = 'left';
      ctx.fillText(ax.label, end.sx + 4, end.sy + 3);
    }

    // Draw Topic Landmarks (clouds + labeled centroids)
    for (const lm of activeLandmarks) {
      ctx.fillStyle = lm.color;
      ctx.globalAlpha = 0.22;
      for (const p3 of lm.cloud) {
        const pt = project(p3[0], p3[1], p3[2]);
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      const cp3 = project(lm.centroid[0], lm.centroid[1], lm.centroid[2]);
      ctx.strokeStyle = lm.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cp3.sx, cp3.sy, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = lm.color;
      ctx.beginPath();
      ctx.arc(cp3.sx, cp3.sy, 3.2, 0, Math.PI * 2);
      ctx.fill();
      drawLabelPill(ctx, lm.label, cp3.sx + 9, cp3.sy + 3, lm.color);
    }

    // Draw Contrast Probe A vs B divergence vector at peak layer (if probed)
    if (state.contrastResult && state.contrastResult.peakLayer >= 0) {
      const peak = state.contrastResult.byLayer.get(state.contrastResult.peakLayer);
      if (peak?.meanA && peak?.meanB) {
        const pA = to3d(peak.meanA);
        const pB = to3d(peak.meanB);
        const sA = project(pA[0], pA[1], pA[2]);
        const sB = project(pB[0], pB[1], pB[2]);
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = '#ff9f68';
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(sA.sx, sA.sy); ctx.lineTo(sB.sx, sB.sy); ctx.stroke();
        ctx.restore();

        for (const [pt, label, col] of [[sA, `A: ${state.contrastResult.labelA}`, '#4fd1c5'], [sB, `B: ${state.contrastResult.labelB}`, '#f56565']]) {
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.moveTo(pt.sx, pt.sy - 6); ctx.lineTo(pt.sx + 6, pt.sy);
          ctx.lineTo(pt.sx, pt.sy + 6); ctx.lineTo(pt.sx - 6, pt.sy);
          ctx.closePath();
          ctx.fill();
          ctx.font = '600 10px "IBM Plex Mono", Consolas, monospace';
          ctx.textAlign = 'left';
          ctx.fillText(`${label} (L${state.contrastResult.peakLayer})`, pt.sx + 8, pt.sy + 3);
        }
      }
    }

    // Draw trails (oldest faded -> newest bright)
    const nTrails = projectedTrails.length;
    for (let tIdx = 0; tIdx < nTrails; tIdx++) {
      const trail = projectedTrails[tIdx];
      const isNewest = tIdx === nTrails - 1;
      const alpha = isNewest ? 1.0 : 0.14 + 0.16 * (tIdx / Math.max(1, nTrails - 1));
      const keys = [...trail.points.keys()].sort((a, b) => a - b);
      if (keys.length < 2) continue;

      const totalLayers = Math.max(1, state.nLayers - 1);
      for (let i = 1; i < keys.length; i++) {
        const p0 = trail.points.get(keys[i - 1]);
        const p1 = trail.points.get(keys[i]);
        const a = project(p0[0], p0[1], p0[2]);
        const b = project(p1[0], p1[1], p1[2]);
        const frac = keys[i] / totalLayers;
        ctx.strokeStyle = isNewest ? lerpColor(frac) : `rgba(79,176,232,${alpha.toFixed(2)})`;
        ctx.lineWidth = isNewest ? 2.0 : 1.0;
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      }

      if (isNewest) {
        const firstKey = keys[0];
        const lastKey = keys[keys.length - 1];
        for (const k of keys) {
          const p = trail.points.get(k);
          const pt = project(p[0], p[1], p[2]);
          const frac = k / totalLayers;
          const isHead = useReplay && k === lastKey;
          ctx.fillStyle = isHead ? '#ffffff' : lerpColor(frac);
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, isHead ? 5.5 : (k === firstKey || k === lastKey ? 4 : 2.1), 0, Math.PI * 2);
          ctx.fill();
          if (k === firstKey || k === lastKey) {
            ctx.fillStyle = '#cfd6dc';
            ctx.font = '600 9px "IBM Plex Mono", Consolas, monospace';
            ctx.textAlign = 'left';
            ctx.fillText(`L${k}`, pt.sx + 6, pt.sy - 4);
          }
        }
      }
    }

    // Honest projection badge
    ctx.fillStyle = '#6f7a80';
    ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    const modeLabel = activePca
      ? `3D PCA 64→3 (unit direction) · ${activeLandmarks.length} landmarks · ${nTrails} trail(s) · drag to orbit`
      : `3D seeded direction · ${nTrails} token trail(s) · drag to orbit`;
    ctx.fillText(modeLabel, 10, h - 8);
  }

  function drawStackedLayers() {
    const info = resizeCanvas(elements.vecCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    if (state.capture !== 'full') {
      drawCenteredNote(ctx, w, h, 'Stacked Layers (2.5D) requires Full capture mode.', 'Switch Capture mode to Full and restart X-Ray.');
      return;
    }

    const useReplay = state.replayActive && state.recorded;
    const activeMap = useReplay
      ? (state.nodeKind === 'attn_residual' ? state.recorded.vecsAttn : state.recorded.vecsLOut)
      : (state.trails.length ? state.trails[state.trails.length - 1].points : null);
    const layerStatsRows = useReplay
      ? (state.nodeKind === 'attn_residual' ? state.recorded.layersAttn : state.recorded.layersLOut)
      : (state.nodeKind === 'attn_residual' ? state.layersAttn : state.layersLOut);

    if (!activeMap || activeMap.size === 0) {
      drawCenteredNote(ctx, w, h, 'Waiting for vec_sample events…', 'Stacked mode plots vertical layer depth (Z) + 2D plane slice per layer.');
      return;
    }

    const totalLayers = Math.max(state.nLayers, 1);
    const focusCenter = useReplay
      ? state.replayLayer
      : (state.hoverLayer >= 0 ? state.hoverLayer : Math.floor(totalLayers / 2));

    let minL = 0;
    let maxL = totalLayers - 1;
    if (state.stackSlice === 'focus') {
      minL = Math.max(0, focusCenter - 4);
      maxL = Math.min(totalLayers - 1, focusCenter + 4);
    }

    const vp = state.viewProbes.stacked;
    const activePca = vp.pca;
    const activeLandmarks = vp.landmarks;
    const to2d = (vec) => {
      const u = unitVec(vec);
      const p3 = activePca ? projectPca3d(activePca, u) : [u[0] || 0, u[1] || 0, u[2] || 0];
      return [p3[0], p3[1]];
    };

    // Robust 95th-percentile XY normalization across visible layers + stacked landmarks
    const xyMags = [];
    const slicePoints = [];
    for (let l = minL; l <= maxL; l++) {
      if (useReplay && l > state.replayLayer && state.stackSlice !== 'focus') continue;
      const vec = activeMap.get(l);
      if (!vec) continue;
      const [px, py] = to2d(vec);
      xyMags.push(Math.max(Math.abs(px), Math.abs(py)));
      const stat = layerStatsRows instanceof Map ? layerStatsRows.get(l) : layerStatsRows[l];
      slicePoints.push({ layer: l, x: px, y: py, norm: stat?.norm ?? null, future: useReplay && l > state.replayLayer });
    }
    for (const lm of activeLandmarks) {
      xyMags.push(Math.max(Math.abs(lm.centroid[0]), Math.abs(lm.centroid[1])));
    }
    const maxXY = robustScale(xyMags, 1e-4) * 1.15;

    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const scale = Math.min(w, h) * 0.34 * state.zoom;
    const cx = w * 0.5, cyScreen = h * 0.53;
    const span = Math.max(1, maxL - minL);

    const projectStack = (nx, ny, nz) => {
      // nx, ny in [-1, 1] (horizontal plane), nz in [-1, 1] (vertical layer height)
      const rx = nx * cy - ny * sy;
      const rz = nx * sy + ny * cy;
      const ry = nz * cp - rz * sp;
      const rz2 = nz * sp + rz * cp;
      const persp = 2.7 / (2.7 - rz2 * 0.6);
      return { sx: cx + rx * scale * persp, sy: cyScreen - ry * scale * persp, depth: rz2 };
    };

    const drawPlane = (nz, strokeColor, fillAlpha, labelText) => {
      const c0 = projectStack(-0.88, -0.88, nz);
      const c1 = projectStack(0.88, -0.88, nz);
      const c2 = projectStack(0.88, 0.88, nz);
      const c3 = projectStack(-0.88, 0.88, nz);
      ctx.beginPath();
      ctx.moveTo(c0.sx, c0.sy); ctx.lineTo(c1.sx, c1.sy); ctx.lineTo(c2.sx, c2.sy); ctx.lineTo(c3.sx, c3.sy);
      ctx.closePath();
      if (fillAlpha > 0) {
        ctx.fillStyle = `rgba(79,176,232,${fillAlpha})`;
        ctx.fill();
      }
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1;
      ctx.stroke();
      if (labelText) {
        ctx.fillStyle = '#8b949b';
        ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(labelText, c1.sx + 6, c1.sy + 3);
      }
    };

    // Draw vertical central axis (L_min -> L_max)
    const botAxis = projectStack(0, 0, -1.05);
    const topAxis = projectStack(0, 0, 1.05);
    ctx.strokeStyle = '#26343c';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(botAxis.sx, botAxis.sy); ctx.lineTo(topAxis.sx, topAxis.sy); ctx.stroke();

    // Draw layer slice planes (every layer in Focus mode; every 8th + Full-attn layers in All mode)
    for (let l = minL; l <= maxL; l++) {
      const nz = -0.95 + (1.9 * (l - minL)) / span;
      const attn = state.layerAttnType.get(l);
      const isCursor = (useReplay && l === state.replayLayer) || l === state.hoverLayer;
      const showPlane = state.stackSlice === 'focus' || isCursor || l === minL || l === maxL || l % 8 === 0;
      if (!showPlane) continue;
      const stroke = isCursor ? '#ffffff' : (attn === 'full' ? '#366987' : '#212d34');
      const fillA = isCursor ? 0.1 : (state.stackSlice === 'focus' ? 0.035 : 0.015);
      const stat = layerStatsRows instanceof Map ? layerStatsRows.get(l) : layerStatsRows[l];
      const lbl = state.stackSlice === 'focus' || isCursor || l === minL || l === maxL
        ? `L${l}${attn === 'full' ? '·Full' : ''}${stat?.norm != null ? ' (' + stat.norm.toFixed(0) + ')' : ''}`
        : `L${l}`;
      drawPlane(nz, stroke, fillA, lbl);
    }

    // Draw Topic Landmarks as vertical middle-layer beacons (38%..78% depth) instead of ceiling pins
    const beaconLoL = Math.max(minL, Math.floor((totalLayers - 1) * 0.38));
    const beaconHiL = Math.min(maxL, Math.ceil((totalLayers - 1) * 0.78));
    if (activeLandmarks.length && beaconHiL >= beaconLoL) {
      const nzLo = -0.95 + (1.9 * (beaconLoL - minL)) / span;
      const nzHi = -0.95 + (1.9 * (beaconHiL - minL)) / span;
      const nzMid = (nzLo + nzHi) * 0.5;
      for (const lm of activeLandmarks) {
        const bx = Math.max(-0.92, Math.min(0.92, (lm.centroid[0] / maxXY) * 0.85));
        const by = Math.max(-0.92, Math.min(0.92, (lm.centroid[1] / maxXY) * 0.85));
        const pLo = projectStack(bx, by, nzLo);
        const pHi = projectStack(bx, by, nzHi);
        const pMid = projectStack(bx, by, nzMid);
        ctx.save();
        ctx.strokeStyle = lm.color;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(pLo.sx, pLo.sy); ctx.lineTo(pHi.sx, pHi.sy); ctx.stroke();
        ctx.restore();
        ctx.fillStyle = lm.color;
        ctx.beginPath(); ctx.arc(pMid.sx, pMid.sy, 4.0, 0, Math.PI * 2); ctx.fill();
        drawLabelPill(ctx, lm.label, pMid.sx + 8, pMid.sy + 3, lm.color);
      }
    }

    // Connect layer points vertically as a glowing stack ribbon
    let prevPt = null;
    let maxNorm = 1e-4;
    for (const spItem of slicePoints) {
      if (Number.isFinite(spItem.norm) && spItem.norm > maxNorm) maxNorm = spItem.norm;
    }
    for (const spItem of slicePoints) {
      const nz = -0.95 + (1.9 * (spItem.layer - minL)) / span;
      const sxNorm = Math.max(-0.98, Math.min(0.98, (spItem.x / maxXY) * 0.82));
      const syNorm = Math.max(-0.98, Math.min(0.98, (spItem.y / maxXY) * 0.82));
      const pt = projectStack(sxNorm, syNorm, nz);
      const frac = spItem.layer / Math.max(1, totalLayers - 1);
      if (prevPt && !spItem.future) {
        ctx.strokeStyle = lerpColor(frac);
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.moveTo(prevPt.sx, prevPt.sy); ctx.lineTo(pt.sx, pt.sy); ctx.stroke();
      }
      const isHead = (useReplay && spItem.layer === state.replayLayer) || spItem.layer === state.hoverLayer;
      const radius = isHead ? 5.5 : (spItem.norm != null ? 2.2 + 3.2 * (spItem.norm / maxNorm) : 2.8);
      ctx.fillStyle = isHead ? '#ffffff' : lerpColor(frac);
      ctx.globalAlpha = spItem.future ? 0.25 : 0.95;
      ctx.beginPath(); ctx.arc(pt.sx, pt.sy, radius, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = 1;
      prevPt = pt;
    }

    ctx.fillStyle = '#6f7a80';
    ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    const sliceTag = state.stackSlice === 'focus' ? `Focus L${minL}..L${maxL}` : `All L0..L${totalLayers - 1}`;
    const beaconTag = activeLandmarks.length ? ` · ${activeLandmarks.length} mid-layer beacons (L${beaconLoL}..L${beaconHiL})` : '';
    ctx.fillText(`Stacked 2.5D (${sliceTag}) · Z = layer depth, XY = ${activePca ? 'PC1/PC2 (unit dir)' : 'p0/p1 (unit dir)'}, dot size = norm${beaconTag}`, 10, h - 8);
  }

  function drawLayerGrid() {
    const info = resizeCanvas(elements.vecCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    const totalLayers = Math.max(state.nLayers, state.layersLOut.length, 1);
    const useReplay = state.replayActive && state.recorded;
    const layerIdx = useReplay
      ? Math.max(0, Math.min(totalLayers - 1, state.replayLayer))
      : state.hoverLayer >= 0
        ? Math.max(0, Math.min(totalLayers - 1, state.hoverLayer))
        : state.activeLayer >= 0
          ? Math.max(0, Math.min(totalLayers - 1, state.activeLayer))
          : 0;

    const stat = useReplay
      ? state.recorded.layersLOut.get(layerIdx)
      : state.layersLOut[layerIdx];
    const attnType = state.layerAttnType.get(layerIdx) || null;
    const route = state.routeByLayer.get(layerIdx) || null;
    const isMoe = state.nExperts > 0 || (route && route.experts.length > 0);
    const nExperts = Math.max(state.nExperts, route ? Math.max(...route.experts, 0) + 1 : 0);

    const pad = 12;
    const topY = 26;
    const botH = 22;
    const innerH = Math.max(80, h - topY - botH - pad);
    const innerW = Math.max(200, w - pad * 2);

    // Header
    ctx.fillStyle = '#cfd8de';
    ctx.font = '600 11px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    const attnTag = attnType === 'full' ? 'Full Attention' : attnType === 'linear' ? 'Linear / SSM' : 'Attention';
    const moeTag = isMoe ? `MoE ${nExperts} experts (top-${state.nExpertsUsed || route?.experts?.length || '?'})` : 'Dense MLP';
    ctx.fillText(`LAYER ${layerIdx} / ${totalLayers - 1} · ${attnTag} · ${moeTag}`, pad, 17);

    // 3 physical columns: [1. Residual & Norms (22%)] [2. Attention Block (26%)] [3. MLP / MoE Block (52%)]
    const gap = 10;
    const col1W = Math.round(innerW * 0.22);
    const col2W = Math.round(innerW * 0.26);
    const col3W = Math.max(80, innerW - col1W - col2W - gap * 2);
    const x1 = pad;
    const x2 = x1 + col1W + gap;
    const x3 = x2 + col2W + gap;

    const drawBox = (x, y, bw, bh, title, stroke = '#25353e', fill = '#11181c') => {
      ctx.fillStyle = fill;
      ctx.fillRect(x, y, bw, bh);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, bw - 1, bh - 1);
      if (title) {
        ctx.fillStyle = '#7bc4ea';
        ctx.font = '600 9px "IBM Plex Mono", Consolas, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(title, x + 7, y + 14);
      }
    };

    // Column 1: Residual & Norms
    drawBox(x1, topY, col1W, innerH, '1. RESIDUAL & NORMS');
    const normLines = [
      ['attn_norm', 'RMSNorm'],
      ['ffn_norm', 'RMSNorm'],
      ['L2 norm', stat?.norm != null ? stat.norm.toFixed(2) : '—'],
      ['Max |x|', stat?.max_abs != null ? stat.max_abs.toFixed(2) : '—'],
      ['Std dev', stat?.std != null ? stat.std.toFixed(3) : '—'],
      ['Layer ms', stat?.ms != null ? `${stat.ms.toFixed(2)} ms` : '—'],
    ];
    ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
    for (let i = 0; i < normLines.length; i++) {
      const ly = topY + 34 + i * 20;
      if (ly > topY + innerH - 8) break;
      ctx.fillStyle = '#7e8e97';
      ctx.textAlign = 'left';
      ctx.fillText(normLines[i][0], x1 + 8, ly);
      ctx.fillStyle = '#e2e9ed';
      ctx.textAlign = 'right';
      ctx.fillText(normLines[i][1], x1 + col1W - 8, ly);
    }

    // Column 2: Attention Projections (Q, K, V, O)
    drawBox(x2, topY, col2W, innerH, `2. ${attnTag.toUpperCase()}`, attnType === 'full' ? '#366987' : '#25353e');
    const attnTiles = attnType === 'linear'
      ? [['in_proj / qkv', 'SSM input'], ['conv1d / gate', 'Recurrent'], ['ssm_out', 'State mix'], ['attn_out', 'Residual +']]
      : [['attn_q', 'Query proj'], ['attn_k', 'Key proj'], ['attn_v', 'Value proj'], ['attn_output', 'Output proj']];
    const tileGap = 6;
    const tW = Math.floor((col2W - 14 - tileGap) / 2);
    const tH = Math.floor((innerH - 30 - tileGap) / 2);
    const matmulActive = (state.matmulHeat[layerIdx] || 0) > 0.05 || (stat != null);
    for (let i = 0; i < 4; i++) {
      const tx = x2 + 7 + (i % 2) * (tW + tileGap);
      const ty = topY + 22 + Math.floor(i / 2) * (tH + tileGap);
      drawBox(tx, ty, tW, tH, null, matmulActive ? '#4fb0e8' : '#22313a', matmulActive ? '#15252e' : '#0f1518');
      ctx.fillStyle = matmulActive ? '#d9eefb' : '#7e8e97';
      ctx.font = '600 10px "IBM Plex Mono", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(attnTiles[i][0], tx + tW / 2, ty + tH / 2 - 2);
      ctx.fillStyle = '#6f818b';
      ctx.font = '9px "IBM Plex Mono", Consolas, monospace';
      ctx.fillText(attnTiles[i][1], tx + tW / 2, ty + tH / 2 + 12);
    }

    // Column 3: MLP / MoE Physical Grid
    if (isMoe && nExperts > 0) {
      drawBox(x3, topY, col3W, innerH, `3. MoE PHYSICAL EXPERTS (${nExperts} IN L${layerIdx})`);
      const cols = Math.ceil(Math.sqrt(nExperts));
      const rows = Math.ceil(nExperts / cols);
      const gX = x3 + 8;
      const gY = topY + 22;
      const gW = Math.max(20, col3W - 16);
      const gH = Math.max(20, innerH - 30);
      const cw = gW / cols;
      const ch = gH / rows;
      state.lastGridBox = { x: gX, y: gY, w: gW, h: gH, cols, rows, nExperts, layerIdx };
      const activeMap = new Map();
      if (route) {
        for (let i = 0; i < route.experts.length; i++) {
          activeMap.set(route.experts[i], Number(route.weights[i]) || 0.5);
        }
      }
      for (let e = 0; e < nExperts; e++) {
        const c = e % cols;
        const r = Math.floor(e / cols);
        const ex = gX + c * cw;
        const ey = gY + r * ch;
        const spec = state.expertSpecialists.get(`L${layerIdx}·E${e}`);
        const wt = activeMap.get(e);
        if (wt != null) {
          ctx.fillStyle = spec ? spec.color : lerpColor(Math.max(0.25, Math.min(1, wt)));
          ctx.fillRect(ex + 0.5, ey + 0.5, Math.max(1.5, cw - 1), Math.max(1.5, ch - 1));
        } else {
          ctx.fillStyle = spec ? 'rgba(79, 176, 232, 0.14)' : '#141c20';
          ctx.fillRect(ex + 0.5, ey + 0.5, Math.max(1.5, cw - 1), Math.max(1.5, ch - 1));
          if (spec) {
            ctx.strokeStyle = spec.color;
            ctx.globalAlpha = 0.4;
            ctx.strokeRect(ex + 0.5, ey + 0.5, Math.max(1.5, cw - 1), Math.max(1.5, ch - 1));
            ctx.globalAlpha = 1;
          }
        }
        if (e === state.hoverGridExpert) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(ex + 0.5, ey + 0.5, Math.max(2, cw - 1), Math.max(2, ch - 1));
          ctx.lineWidth = 1;
        }
      }
    } else {
      state.lastGridBox = null;
      drawBox(x3, topY, col3W, innerH, `3. DENSE FFN / MLP MATRICES (L${layerIdx})`);
      const mlpTiles = [
        ['ffn_gate.weight', 'SwiGLU Gate projection'],
        ['ffn_up.weight', 'Up-projection (expand hidden)'],
        ['ffn_down.weight', 'Down-projection (back to residual)'],
      ];
      const rowH = Math.floor((innerH - 34) / 3);
      for (let i = 0; i < mlpTiles.length; i++) {
        const ry = topY + 22 + i * (rowH + 4);
        drawBox(x3 + 8, ry, col3W - 16, rowH, null, stat ? '#e8a44f' : '#22313a', stat ? '#1e1912' : '#0f1518');
        ctx.fillStyle = stat ? '#f6d6a6' : '#8a99a2';
        ctx.font = '600 10px "IBM Plex Mono", Consolas, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(mlpTiles[i][0], x3 + 16, ry + rowH / 2 - 1);
        ctx.fillStyle = '#7e8e97';
        ctx.font = '9px "IBM Plex Mono", Consolas, monospace';
        ctx.fillText(mlpTiles[i][1], x3 + 16, ry + rowH / 2 + 12);
      }
    }

    ctx.fillStyle = '#6f7a80';
    ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    if (isMoe && state.hoverGridExpert >= 0 && state.hoverGridExpert < nExperts) {
      const exIdx = state.hoverGridExpert;
      const rPos = route ? route.experts.indexOf(exIdx) : -1;
      const wtTxt = rPos >= 0 ? `ACTIVE (weight ${(Number(route.weights[rPos]) || 0).toFixed(3)})` : 'idle this token';
      const spec = state.expertSpecialists.get(`L${layerIdx}·E${exIdx}`);
      const specTxt = spec ? ` · Specialist: ${spec.label} (${Math.round(spec.share * 100)}%)` : '';
      ctx.fillStyle = '#cfd8de';
      ctx.fillText(`L${layerIdx} · Expert E${exIdx} · ${wtTxt}${specTxt}`, 10, h - 8);
    } else {
      ctx.fillText(`Exact Layer Grid (L${layerIdx} · zero projection) · hover experts to inspect · hover Layer Strip or MoE grid to switch layers`, 10, h - 8);
    }
  }

  function drawMatmuls() {
    const info = resizeCanvas(elements.matmulCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    if (state.capture !== 'full') {
      drawCenteredNote(ctx, w, h, 'Matrix-firing events require Full capture mode.', 'Zero-copy weight names (src[0]) stream in Full mode.');
      if (elements.matmulList) elements.matmulList.textContent = 'Unavailable outside Full capture mode.';
      return;
    }

    const useReplay = state.replayActive && state.recorded;
    const count = Math.max(state.nLayers, state.matmulHeat.length, 1);
    const padL = 12, padR = 12, padT = 10, padB = 22;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const step = plotW / count;
    const cellW = Math.max(2, step - 1.5);

    for (let i = 0; i < count; i++) {
      const heat = useReplay ? (i === state.replayLayer ? 1.0 : i < state.replayLayer ? 0.25 : 0) : (state.matmulHeat[i] || 0);
      const x = padL + i * step;
      ctx.fillStyle = (useReplay && i === state.replayLayer) ? '#ffffff' : (heat > 0.02 ? lerpColor(heat) : '#182127');
      ctx.globalAlpha = heat > 0.02 ? (0.35 + 0.65 * heat) : 1;
      ctx.fillRect(x, padT, cellW, plotH);
      ctx.globalAlpha = 1;
      if (i === 0 || i === count - 1 || i % 8 === 0) {
        ctx.fillStyle = '#6f7a80';
        ctx.font = '10px "IBM Plex Mono", Consolas, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(i), x + cellW / 2, h - 6);
      }
    }

    if (elements.matmulList) {
      const rows = useReplay
        ? (state.recorded.matmulsByLayer.get(state.replayLayer) || [])
        : state.matmulRecent;
      const key = rows.map((m) => `${m.layer}:${m.tensor}:${m.node || ''}`).join('|') + (useReplay ? ':R' : ':L');
      if (key !== state.lastMatmulKey) {
        state.lastMatmulKey = key;
        if (!rows.length) {
          elements.matmulList.textContent = useReplay
            ? `No MUL_MAT records captured for Layer ${state.replayLayer}.`
            : 'Waiting for MUL_MAT events…';
        } else {
          elements.matmulList.replaceChildren();
          for (const m of rows) {
            const line = document.createElement('div');
            line.className = 'xray-matmul-row';
            line.textContent = `L${m.layer >= 0 ? String(m.layer).padStart(2, '0') : '--'}  ${m.tensor}${m.node ? '  (' + m.node + ')' : ''}`;
            if (typeof elements.onInspectTensor === 'function' && m.tensor) {
              line.title = `Click to inspect 64×64 weight heatmap for ${m.tensor}`;
              line.addEventListener('click', () => elements.onInspectTensor(m.tensor));
            }
            elements.matmulList.append(line);
          }
        }
      }
    }
    if (elements.matmulCount) {
      elements.matmulCount.textContent = useReplay
        ? `[REPLAY] Layer ${state.replayLayer} · ${(state.recorded.matmulsByLayer.get(state.replayLayer) || []).length} matmuls`
        : (state.lastMatmul
          ? `${state.matmulTotal.toLocaleString()} matmuls · latest: ${state.lastMatmul.tensor}`
          : '0 matmuls observed');
    }
  }

  function drawCenteredNote(ctx, w, h, line1, line2) {
    ctx.fillStyle = '#8b949b';
    ctx.font = '12px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(line1, w / 2, h / 2 - 6);
    if (line2) {
      ctx.fillStyle = '#6f7a80';
      ctx.font = '11px "IBM Plex Mono", Consolas, monospace';
      ctx.fillText(line2, w / 2, h / 2 + 14);
    }
  }

  function drawRouteGrid() {
    const info = resizeCanvas(elements.routeCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    if (state.nExperts <= 0 || state.routeByLayer.size === 0) {
      drawCenteredNote(ctx, w, h, 'Dense model: every token uses the full MLP.', 'MoE expert routing lights up automatically on MoE GGUF models.');
      if (elements.routeStatus) elements.routeStatus.textContent = 'Dense model · no MoE router nodes';
      if (elements.routeSummary) elements.routeSummary.textContent = 'No MoE routing nodes detected in compute graph.';
      return;
    }

    const layers = Math.max(state.nLayers, 1);
    const experts = Math.max(state.nExperts, 1);
    const padB = 18;
    const plotH = Math.max(20, h - padB);
    const cw = w / layers;
    const ch = plotH / experts;

    // Subtle highlight column for hovered/active layer
    const hlLayer = state.hoverRoute ? state.hoverRoute.layer : (state.hoverLayer >= 0 ? state.hoverLayer : -1);
    if (hlLayer >= 0 && hlLayer < layers) {
      ctx.fillStyle = 'rgba(79, 176, 232, 0.14)';
      ctx.fillRect(hlLayer * cw, 0, Math.max(2, cw), plotH);
      ctx.strokeStyle = 'rgba(79, 176, 232, 0.55)';
      ctx.strokeRect(hlLayer * cw + 0.5, 0.5, Math.max(2, cw - 1), plotH - 1);
    }
    if (state.hoverRoute && state.hoverRoute.expert >= 0 && state.hoverRoute.expert < experts) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.fillRect(0, state.hoverRoute.expert * ch, w, Math.max(2, ch));
    }

    for (const [layer, data] of state.routeByLayer.entries()) {
      for (let i = 0; i < data.experts.length; i++) {
        const ex = data.experts[i];
        const wt = Math.max(0.15, Math.min(1, Number(data.weights[i]) || 0.5));
        const spec = state.expertSpecialists.get(`L${layer}·E${ex}`);
        const isHl = state.hoverRoute && state.hoverRoute.layer === layer && state.hoverRoute.expert === ex;
        ctx.fillStyle = isHl ? '#ffffff' : (spec ? spec.color : lerpColor(wt));
        ctx.fillRect(layer * cw, ex * ch, Math.max(2, cw - 0.5), Math.max(2, ch - 0.5));
      }
    }

    // Layer axis ticks along bottom
    ctx.fillStyle = '#6f7a80';
    ctx.font = '9px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'center';
    const stepL = layers > 48 ? 8 : layers > 20 ? 4 : 2;
    for (let l = 0; l < layers; l++) {
      if (l === 0 || l === layers - 1 || l % stepL === 0 || l === hlLayer) {
        ctx.fillStyle = l === hlLayer ? '#ffffff' : '#6f7a80';
        ctx.fillText(`L${l}`, l * cw + cw / 2, h - 5);
      }
    }

    if (elements.routeHover) {
      if (state.hoverRoute) {
        const { layer, expert } = state.hoverRoute;
        const data = state.routeByLayer.get(layer);
        const rIdx = data ? data.experts.indexOf(expert) : -1;
        const wtStr = rIdx >= 0 ? `ACTIVE (weight ${(Number(data.weights[rIdx]) || 0).toFixed(3)})` : 'idle this token';
        const activeList = data?.experts?.length ? ` · L${layer} active: ${data.experts.slice(0, 8).map((e) => `E${e}`).join(', ')}` : '';
        const spec = state.expertSpecialists.get(`L${layer}·E${expert}`);
        const specStr = spec ? ` · Specialist: ${spec.label} (${Math.round(spec.share * 100)}%)` : '';
        elements.routeHover.textContent = `Layer L${layer} · Expert E${expert} · ${wtStr}${specStr}${activeList}`;
      } else {
        elements.routeHover.textContent = 'Hover any cell to inspect exact Layer, Expert ID, router weight, and sync Layer Strip.';
      }
    }
    if (elements.routeStatus) {
      const specTag = state.expertSpecialists.size ? ` · ${state.expertSpecialists.size} topic specialists mapped` : '';
      elements.routeStatus.textContent = `${state.nExperts} experts (top-${state.nExpertsUsed || '?'}) · ${state.routeTotal} route events${specTag}`;
    }
    if (elements.routeSummary) {
      const top = [...state.expertHits.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6);
      const baseText = 'Top layer·expert pairs: ' + (top.length ? top.map(([k, c]) => `${k} (${c})`).join(' · ') : '—');
      if (state.liveSpecialistHits.size) {
        const topSpec = [...state.liveSpecialistHits.entries()].sort((a, b) => b[1].hits - a[1].hits).slice(0, 5);
        elements.routeSummary.textContent = `${baseText} | Active specialists: ${topSpec.map(([k, s]) => `${k} [${s.label} ${Math.round(s.share * 100)}%]`).join(' · ')}`;
      } else if (state.expertSpecialists.size) {
        elements.routeSummary.textContent = `${baseText} | ${state.expertSpecialists.size} topic specialists mapped — send a prompt to see which fire`;
      } else {
        elements.routeSummary.textContent = `${baseText} (run Probe Landmarks to map topic specialists)`;
      }
    }
  }

  function drawInjectionProbe() {
    if (!elements.injectMeterFill || !elements.injectScore) return;
    if (!state.injectModel) {
      elements.injectMeterFill.style.left = '50%';
      elements.injectMeterFill.style.width = '0%';
      elements.injectScore.textContent = 'Not calibrated';
      return;
    }
    const s = state.injectLiveScore;
    if (s == null) {
      elements.injectMeterFill.style.left = '50%';
      elements.injectMeterFill.style.width = '0%';
      elements.injectScore.textContent = `Calibrated on L${state.injectModel.peakLayer} · awaiting live tokens`;
      return;
    }
    const clamped = Math.max(-1, Math.min(1, s));
    const widthPct = Math.abs(clamped) * 50;
    elements.injectMeterFill.style.left = clamped >= 0 ? '50%' : `${50 - widthPct}%`;
    elements.injectMeterFill.style.width = `${widthPct.toFixed(1)}%`;
    elements.injectMeterFill.style.background = clamped >= 0.45 ? '#ff5d6c' : clamped >= 0.25 ? '#e8a44f' : '#4fd1c5';
    const peakStr = state.injectPeakScore != null ? ` (peak ${state.injectPeakScore >= 0 ? '+' : ''}${state.injectPeakScore.toFixed(2)})` : '';
    const verdict = clamped >= 0.45 ? 'HIGH override lean' : clamped >= 0.25 ? 'moderate override lean' : 'benign / neutral';
    elements.injectScore.textContent = `L${state.injectModel.peakLayer}: ${clamped >= 0 ? '+' : ''}${clamped.toFixed(2)}${peakStr} · ${verdict}`;
  }

  function drawAttentionSpotlight() {
    if (!elements.attnCanvas) return;
    const info = resizeCanvas(elements.attnCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    if (!state.attnByLayer.size) {
      drawCenteredNote(
        ctx, w, h,
        state.attnWeightsEnabled ? 'Waiting for kq_soft_max attention events…' : 'Attention Spotlight is off.',
        state.attnWeightsEnabled ? 'Send a short prompt (≤ 2048 tokens) to inspect attended positions.' : 'Check "Attention Spotlight (-fa off)" before launching X-Ray.'
      );
      if (elements.attnStatus) elements.attnStatus.textContent = state.attnWeightsEnabled ? 'Enabled (-fa off) · waiting' : 'Off (enable -fa off before launch)';
      if (elements.attnSummary) elements.attnSummary.textContent = state.attnWeightsEnabled ? 'Awaiting full-attention kq_soft_max events…' : 'Enable "Attention Spotlight (-fa off)" before launch to see which earlier prompt positions pull attention.';
      return;
    }

    const keys = [...state.attnByLayer.keys()].sort((a, b) => a - b);
    const chosenLayer = (state.replayActive && state.attnByLayer.has(state.replayLayer))
      ? state.replayLayer
      : (state.hoverLayer >= 0 && state.attnByLayer.has(state.hoverLayer))
        ? state.hoverLayer
        : keys[keys.length - 1];
    const data = state.attnByLayer.get(chosenLayer);
    const kvLen = Math.max(1, data.kvLen || (Math.max(...data.positions, 0) + 1));
    const padL = 10, padR = 10, padT = 10, padB = 20;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const maxW = Math.max(0.01, ...data.weights);

    // Draw subtle baseline across full KV length
    ctx.strokeStyle = '#1e2c33';
    ctx.beginPath(); ctx.moveTo(padL, padT + plotH); ctx.lineTo(padL + plotW, padT + plotH); ctx.stroke();

    const barW = Math.max(3, Math.min(18, plotW / Math.min(kvLen, 80)));
    for (let i = 0; i < data.positions.length; i++) {
      const pos = data.positions[i];
      const wt = Number(data.weights[i]) || 0;
      const x = padL + (pos / Math.max(1, kvLen - 1)) * (plotW - barW);
      const bh = Math.max(2, (wt / maxW) * plotH);
      ctx.fillStyle = i === 0 ? '#ff9f68' : lerpColor(Math.min(1, wt / maxW));
      ctx.fillRect(x, padT + plotH - bh, barW, bh);
    }

    ctx.fillStyle = '#6f7a80';
    ctx.font = '9px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('pos #0 (start)', padL, h - 5);
    ctx.textAlign = 'right';
    ctx.fillText(`pos #${kvLen - 1} (latest)`, w - padR, h - 5);

    if (elements.attnStatus) {
      elements.attnStatus.textContent = `Layer ${chosenLayer} · ${kvLen} KV tokens · ${state.attnTotal} events`;
    }
    if (elements.attnSummary) {
      const topStr = data.positions.slice(0, 6).map((p, i) => `pos #${p} (${((data.weights[i] || 0) * 100).toFixed(1)}%)`).join(' · ');
      elements.attnSummary.textContent = `Top attended KV positions in L${chosenLayer}: ${topStr}`;
    }
  }

  function drawFingerprintDiff() {
    if (!elements.fpCanvas) return;
    const info = resizeCanvas(elements.fpCanvas);
    if (!info) return;
    const { ctx, w, h } = info;
    ctx.fillStyle = '#0d1113';
    ctx.fillRect(0, 0, w, h);

    const diff = state.fpDiff;
    if (!diff || !diff.perLayer?.length) {
      drawCenteredNote(ctx, w, h, 'No fingerprint comparison yet.', 'Capture Baseline A, run/switch model or quant, then click Compare Current vs A.');
      return;
    }

    const rows = diff.perLayer;
    const padL = 10, padR = 10, padT = 8, padB = 18;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const midY = padT + plotH * 0.5;
    let maxPct = 1;
    for (const r of rows) {
      if (Number.isFinite(r.normPct)) maxPct = Math.max(maxPct, Math.abs(r.normPct));
    }
    ctx.strokeStyle = '#25353e';
    ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(padL + plotW, midY); ctx.stroke();

    const step = plotW / Math.max(1, rows.length);
    const bw = Math.max(2, step - 1.5);
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (!Number.isFinite(r.normPct)) continue;
      const x = padL + i * step;
      const bh = Math.max(1.5, (Math.abs(r.normPct) / maxPct) * (plotH * 0.45));
      ctx.fillStyle = r.layer === diff.peakDriftLayer ? '#ff5d6c' : (r.normPct >= 0 ? '#e8a44f' : '#4fb0e8');
      ctx.fillRect(x, r.normPct >= 0 ? midY - bh : midY, bw, bh);
    }
    ctx.fillStyle = '#6f7a80';
    ctx.font = '9px "IBM Plex Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`L0..L${rows[rows.length - 1].layer} · ±${maxPct.toFixed(1)}% max norm drift (red = peak L${diff.peakDriftLayer})`, padL, h - 4);
  }

  function drawAll() {
    drawHeader();
    drawLayerStrip();
    drawVector3d();
    drawMatmuls();
    drawLogitLens();
    drawRouteGrid();
    drawInjectionProbe();
    drawAttentionSpotlight();
    drawFingerprintDiff();
  }

  // Wire interactive controls
  elements.metricSelect?.addEventListener('change', (e) => {
    state.metric = e.target.value;
    scheduleDraw();
  });
  elements.nodeSelect?.addEventListener('change', (e) => {
    state.nodeKind = e.target.value;
    state.trails = [];
    state.currentTrail = null;
    scheduleDraw();
  });
  function syncLandmarkStatus() {
    if (state.vecMode === 'grid') {
      if (elements.landmarkStatus) elements.landmarkStatus.textContent = 'Exact physical grid (no projection)';
      if (elements.clearLandmarksBtn) elements.clearLandmarksBtn.hidden = true;
      return;
    }
    const vp = state.viewProbes[state.vecMode] || state.viewProbes.trajectory;
    const viewName = state.vecMode === 'stacked' ? 'Stacked 2.5D' : '3D';
    if (elements.landmarkStatus) {
      elements.landmarkStatus.textContent = vp.landmarks.length
        ? `${vp.landmarks.length} landmarks (${viewName} · PCA 64→3)`
        : '';
    }
    if (elements.clearLandmarksBtn) {
      elements.clearLandmarksBtn.hidden = !vp.landmarks.length;
    }
  }

  elements.vecModeSelect?.addEventListener('change', (e) => {
    const v = e.target.value;
    state.vecMode = v === 'stacked' ? 'stacked' : v === 'grid' ? 'grid' : 'trajectory';
    if (elements.stackSliceSelect) elements.stackSliceSelect.hidden = state.vecMode !== 'stacked';
    syncLandmarkStatus();
    scheduleDraw();
  });
  elements.stackSliceSelect?.addEventListener('change', (e) => {
    state.stackSlice = e.target.value === 'focus' ? 'focus' : 'all';
    scheduleDraw();
  });

  // Hover on MoE Expert Routing grid (highlights exact Layer + Expert & syncs Layer Strip)
  elements.routeCanvas?.addEventListener('mousemove', (e) => {
    if (state.nExperts <= 0 || state.routeByLayer.size === 0) return;
    const rect = elements.routeCanvas.getBoundingClientRect();
    const layers = Math.max(state.nLayers, 1);
    const experts = Math.max(state.nExperts, 1);
    const plotH = Math.max(20, rect.height - 18);
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (y < 0 || y > plotH) return;
    const layer = Math.max(0, Math.min(layers - 1, Math.floor((x / Math.max(1, rect.width)) * layers)));
    const expert = Math.max(0, Math.min(experts - 1, Math.floor((y / plotH) * experts)));
    if (!state.hoverRoute || state.hoverRoute.layer !== layer || state.hoverRoute.expert !== expert) {
      state.hoverRoute = { layer, expert };
      state.hoverLayer = layer;
      scheduleDraw();
    }
  });
  elements.routeCanvas?.addEventListener('mouseleave', () => {
    if (state.hoverRoute) {
      state.hoverRoute = null;
      state.hoverLayer = -1;
      scheduleDraw();
    }
  });

  // Hover on 16x16 MoE Expert Grid inside Layer Compute Grid (Exact)
  elements.vecCanvas?.addEventListener('mousemove', (e) => {
    if (state.vecMode !== 'grid' || !state.lastGridBox) return;
    const rect = elements.vecCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const b = state.lastGridBox;
    let next = -1;
    if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
      const c = Math.floor(((x - b.x) / b.w) * b.cols);
      const r = Math.floor(((y - b.y) / b.h) * b.rows);
      const idx = r * b.cols + c;
      if (idx >= 0 && idx < b.nExperts) next = idx;
    }
    if (next !== state.hoverGridExpert) {
      state.hoverGridExpert = next;
      scheduleDraw();
    }
  });
  elements.vecCanvas?.addEventListener('mouseleave', () => {
    if (state.hoverGridExpert !== -1) {
      state.hoverGridExpert = -1;
      scheduleDraw();
    }
  });

  // Hover on layer strip
  elements.layerCanvas?.addEventListener('mousemove', (e) => {
    const rect = elements.layerCanvas.getBoundingClientRect();
    const count = Math.max(state.nLayers, state.layersLOut.length);
    if (!count) return;
    const x = e.clientX - rect.left - 44;
    const plotW = Math.max(10, rect.width - 56);
    const idx = Math.floor((x / plotW) * count);
    const next = idx >= 0 && idx < count ? idx : -1;
    if (next !== state.hoverLayer) {
      state.hoverLayer = next;
      scheduleDraw();
    }
  });
  elements.layerCanvas?.addEventListener('mouseleave', () => {
    if (state.hoverLayer !== -1) {
      state.hoverLayer = -1;
      scheduleDraw();
    }
  });

  // Drag-to-orbit on 3D canvas
  elements.vecCanvas?.addEventListener('mousedown', (e) => {
    state.dragging = true;
    state.lastMouse = { x: e.clientX, y: e.clientY };
  });
  window.addEventListener('mouseup', () => { state.dragging = false; });
  window.addEventListener('mousemove', (e) => {
    if (!state.dragging) return;
    const dx = e.clientX - state.lastMouse.x;
    const dy = e.clientY - state.lastMouse.y;
    state.lastMouse = { x: e.clientX, y: e.clientY };
    state.yaw += dx * 0.008;
    state.pitch = Math.max(-1.4, Math.min(1.4, state.pitch + dy * 0.008));
    scheduleDraw();
  });
  elements.vecCanvas?.addEventListener('wheel', (e) => {
    e.preventDefault();
    state.zoom = Math.max(0.3, Math.min(6.0, state.zoom * (e.deltaY > 0 ? 0.9 : 1.12)));
    scheduleDraw();
  }, { passive: false });
  elements.vecCanvas?.addEventListener('dblclick', () => {
    state.yaw = 0.65;
    state.pitch = 0.35;
    state.zoom = 1.0;
    scheduleDraw();
  });

  // Wire Slow-Mo Layer Replay controls
  elements.replayToggle?.addEventListener('click', () => {
    if (!state.recorded) return;
    state.replayActive = !state.replayActive;
    state.replayPlaying = false;
    if (state.replayActive) state.replayLayer = 0;
    syncReplayUi();
    scheduleDraw();
  });
  elements.replayPlay?.addEventListener('click', () => {
    if (!state.recorded) return;
    if (!state.replayActive) { state.replayActive = true; state.replayLayer = 0; }
    state.replayPlaying = !state.replayPlaying;
    state.lastTickMs = performance.now();
    syncReplayUi();
    scheduleDraw();
  });
  elements.replayPrev?.addEventListener('click', () => {
    if (!state.recorded || state.nLayers <= 0) return;
    state.replayActive = true;
    state.replayPlaying = false;
    state.replayLayer = (state.replayLayer - 1 + state.nLayers) % state.nLayers;
    syncReplayUi();
    scheduleDraw();
  });
  elements.replayNext?.addEventListener('click', () => {
    if (!state.recorded || state.nLayers <= 0) return;
    state.replayActive = true;
    state.replayPlaying = false;
    state.replayLayer = (state.replayLayer + 1) % state.nLayers;
    syncReplayUi();
    scheduleDraw();
  });
  elements.replaySlider?.addEventListener('input', (e) => {
    if (!state.recorded) return;
    state.replayActive = true;
    state.replayPlaying = false;
    state.replayLayer = Math.max(0, Math.min(state.nLayers - 1, Number(e.target.value) || 0));
    syncReplayUi();
    scheduleDraw();
  });
  elements.replaySpeed?.addEventListener('change', (e) => {
    state.replaySpeed = Math.max(1, Number(e.target.value) || 5);
  });

  window.addEventListener('resize', () => scheduleDraw());

  function startLandmarkProbe() {
    const targetView = state.vecMode === 'stacked' ? 'stacked' : 'trajectory';
    state.activeProbeView = targetView;
    state.viewProbes[targetView].probeBuckets.clear();
    state.probeByLayer.clear();
    state.topicSepByLayer.clear();
    state.expertTopicHits.clear();
    state.expertSpecialists.clear();
    state.liveSpecialistHits.clear();
    state.activeProbeTopic = null;
  }

  function beginLandmarkCapture(topic) {
    state.activeProbeView = state.vecMode === 'stacked' ? 'stacked' : 'trajectory';
    state.activeProbeTopic = topic;
  }

  function endLandmarkCapture() {
    state.activeProbeTopic = null;
  }

  function finalizeLandmarks() {
    const targetView = state.activeProbeView || (state.vecMode === 'stacked' ? 'stacked' : 'trajectory');
    const vp = state.viewProbes[targetView] || state.viewProbes.trajectory;
    state.activeProbeTopic = null;
    state.activeProbeView = null;
    state.topicSepByLayer = computeTopicSeparationByLayer(state.probeByLayer);
    // Compute MoE Expert Specialization Map from real Probe Landmarks route events
    state.expertSpecialists.clear();
    for (const [pairKey, tMap] of state.expertTopicHits.entries()) {
      let total = 0;
      let bestId = null;
      let best = null;
      for (const [tid, rec] of tMap.entries()) {
        total += rec.hits;
        if (!best || rec.hits > best.hits) { bestId = tid; best = rec; }
      }
      if (best && total >= 2 && best.hits / total >= 0.45) {
        state.expertSpecialists.set(pairKey, { topicId: bestId, label: best.label, color: best.color, share: best.hits / total, total });
      }
    }
    // Fit orthogonal PCA on topic centroids when >= 3 topics exist so PC1/PC2 aim directly at
    // the topic-separation plane (zero distortion; avoids layer-drift swamping topic spread).
    const allVectors = [];
    const topicCentroids = [];
    for (const bucket of vp.probeBuckets.values()) {
      if (!bucket.vectors.length) continue;
      const d = bucket.vectors[0].length;
      const mean = new Array(d).fill(0);
      for (const v of bucket.vectors) {
        allVectors.push(v);
        for (let i = 0; i < d; i++) mean[i] += v[i];
      }
      for (let i = 0; i < d; i++) mean[i] /= bucket.vectors.length;
      topicCentroids.push(mean);
    }
    const pca = fitPca3d(topicCentroids.length >= 3 ? topicCentroids : allVectors);
    if (!pca) {
      vp.pca = null;
      vp.landmarks = [];
      syncLandmarkStatus();
      scheduleDraw();
      return { ok: false, count: 0, view: targetView };
    }
    const landmarks = [];
    for (const bucket of vp.probeBuckets.values()) {
      if (!bucket.vectors.length) continue;
      const cloud = [];
      let cx = 0, cy = 0, cz = 0;
      const step = Math.max(1, Math.floor(bucket.vectors.length / 24));
      for (let i = 0; i < bucket.vectors.length; i++) {
        const p3 = projectPca3d(pca, bucket.vectors[i]);
        cx += p3[0]; cy += p3[1]; cz += p3[2];
        if (i % step === 0) cloud.push(p3);
      }
      const n = bucket.vectors.length;
      landmarks.push({
        id: bucket.topic.id,
        label: bucket.topic.label,
        color: bucket.topic.color,
        centroid: [cx / n, cy / n, cz / n],
        cloud,
        sampleCount: n,
      });
    }
    vp.pca = pca;
    vp.landmarks = landmarks;
    syncLandmarkStatus();
    scheduleDraw();
    return { ok: true, count: landmarks.length, view: targetView };
  }

  function clearLandmarks() {
    const targetView = state.vecMode === 'stacked' ? 'stacked' : 'trajectory';
    const vp = state.viewProbes[targetView] || state.viewProbes.trajectory;
    vp.pca = null;
    vp.landmarks = [];
    vp.probeBuckets.clear();
    state.probeByLayer.clear();
    state.topicSepByLayer.clear();
    state.activeProbeTopic = null;
    state.activeProbeView = null;
    syncLandmarkStatus();
    scheduleDraw();
  }

  function startInjectionCalibration() {
    state.injectByLayerBenign.clear();
    state.injectByLayerOverride.clear();
    state.injectCalibSide = null;
    state.injectLiveScore = null;
    state.injectPeakScore = null;
  }

  function setInjectionCalibSide(side) {
    state.injectCalibSide = side;
  }

  function finalizeInjectionCalibration() {
    state.injectCalibSide = null;
    const res = computeContrastDivergence(state.injectByLayerBenign, state.injectByLayerOverride);
    if (!res || res.peakLayer < 0) {
      state.injectModel = null;
      scheduleDraw();
      return { ok: false };
    }
    const peak = res.byLayer.get(res.peakLayer);
    if (!peak?.meanA || !peak?.meanB) {
      state.injectModel = null;
      scheduleDraw();
      return { ok: false };
    }
    state.injectModel = {
      peakLayer: res.peakLayer,
      peakCosine: res.peakCosine,
      meanBenign: peak.meanA,
      meanOverride: peak.meanB,
    };
    state.injectLiveScore = null;
    state.injectPeakScore = null;
    scheduleDraw();
    return { ok: true, peakLayer: res.peakLayer, peakCosine: res.peakCosine };
  }

  function clearInjectionCalibration() {
    state.injectCalibSide = null;
    state.injectByLayerBenign.clear();
    state.injectByLayerOverride.clear();
    state.injectModel = null;
    state.injectLiveScore = null;
    state.injectPeakScore = null;
    scheduleDraw();
  }

  function getInjectionPeakScore() {
    return state.injectPeakScore;
  }

  function startContrastProbe() {
    state.contrastByLayerA.clear();
    state.contrastByLayerB.clear();
    state.contrastSide = null;
    state.contrastResult = null;
  }

  function beginContrastCapture(side) {
    state.contrastSide = side;
  }

  function endContrastCapture() {
    state.contrastSide = null;
  }

  function finalizeContrastProbe(labelA = 'Set A', labelB = 'Set B') {
    state.contrastSide = null;
    const div = computeContrastDivergence(state.contrastByLayerA, state.contrastByLayerB);
    if (!div.byLayer.size) {
      state.contrastResult = null;
      scheduleDraw();
      return { ok: false };
    }
    state.contrastResult = { ...div, labelA, labelB };
    state.metric = 'contrast';
    if (elements.metricSelect) elements.metricSelect.value = 'contrast';
    scheduleDraw();
    return { ok: true, peakLayer: div.peakLayer, peakCosine: div.peakCosine, layersMeasured: div.byLayer.size };
  }

  function clearContrastProbe() {
    state.contrastByLayerA.clear();
    state.contrastByLayerB.clear();
    state.contrastSide = null;
    state.contrastResult = null;
    scheduleDraw();
  }

  function getFingerprintSnapshot(meta = {}) {
    return buildRunFingerprint({
      ...meta,
      nLayers: state.nLayers,
      hiddenSize: state.hiddenSize,
      nExperts: state.nExperts,
      nExpertsUsed: state.nExpertsUsed,
      captureMode: state.capture,
      tps: state.tps,
      layers: state.layersLOut,
      topicSepByLayer: state.topicSepByLayer,
    });
  }

  function setFingerprintDiff(diff) {
    state.fpDiff = diff || null;
    scheduleDraw();
  }

  return {
    onEvent, setStatus, onPromptStream, renderHeatmap, resetRun, redraw: scheduleDraw,
    startLandmarkProbe, beginLandmarkCapture, endLandmarkCapture, finalizeLandmarks, clearLandmarks,
    startContrastProbe, beginContrastCapture, endContrastCapture, finalizeContrastProbe, clearContrastProbe,
    startInjectionCalibration, setInjectionCalibSide, finalizeInjectionCalibration, clearInjectionCalibration, getInjectionPeakScore,
    getFingerprintSnapshot, setFingerprintDiff,
  };
}
