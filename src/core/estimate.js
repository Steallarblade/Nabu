// Estimation engine. This is the honest core of the app: inference engines do not
// hand us per-layer activations or expert routing, so every pixel in the "brain"
// view is built from what we *can* get — per-token probabilities, latency, engine
// counters, and the model's known architecture — plus deterministic derivation.
//
// What is real: token text, probability and top-5 candidates (when the engine gives
// logprobs), token latency (wall clock between tokens), tokens/sec and KV usage
// (engine counters), VRAM (nvidia-smi), model name/quant/architecture (engine API).
// What is derived: per-layer activation magnitude, which experts fired for a token,
// attention weights per previous token, attention entropy.
// Rows carry `source` so the UI can say which is which. `ground-truth` is reserved
// for data parsed out of an engine that actually reports it (see advanced.js).
import { hash01, clamp } from './util.js';
import { ARCHS, quantFor } from './arch.js';

const ENTROPY_HIGH = 0.72;   // normalized entropy above this -> "diffuse" (yellow)
const PROB_LOW = 0.35;       // chosen-token probability below this -> "uncertain" (red)

// Derivable signals per architecture record.
function initArch(archRecord) {
  const rec = archRecord || {};
  const key = rec.key && ARCHS[rec.key] ? rec.key : 'smol_dense';
  const base = { ...ARCHS[key], ...(archRecord || {}) };
  const rows = Math.max(4, Math.min(96, Math.round(base.layers)));
  const experts = Math.max(0, Math.min(256, Math.round(base.n_experts)));
  const perToken = Math.max(1, Math.min(experts || 1, Math.round(base.experts_per_token || 1)));
  const moeEvery = experts > 0 ? Math.max(1, Math.round((base.moe_layers || base.layers) / rows * (base.moe_layers ? 1 : 1))) : 0;
  const moeLayers = experts > 0 ? Math.max(1, Math.min(rows, Math.round(((base.moe_layers || rows) / (base.layers || rows)) * rows))) : 0;
  return {
    key, label: base.label, family: experts > 0 ? 'moe' : 'dense',
    layers: rows, hidden: base.hidden, nExperts: experts, expertsPerToken: perToken,
    moeRows: moeLayers, head: base.head || 'lm_head',
    rows, expertRows: experts,
    note: base.note || null,
    quant: base.quant || null,
  };
}

class Estimator {
  constructor(archRecord, opts = {}) {
    this.arch = initArch(archRecord);
    this.opts = opts || {};
    this.expertCounts = [];   // [layerRow][expert] -> cumulative activations (the "hot" signal)
    this.layerHeat = new Float64Array(this.arch.rows);
    this.tokenHistory = [];
    this.recent = [];         // rolling latency window for tokens/sec
    this.known = { tokensSession: 0, promptTokens: 0 };
    this.currentAttention = [];
    this.advanced = false;    // true once real per-layer data arrives
    this.reset();
  }
  reset() {
    this.expertCounts = Array.from({ length: this.arch.rows }, () => new Float64Array(this.arch.nExperts || 1));
    this.layerHeat = new Float64Array(this.arch.rows);
    this.tokenHistory = [];
    this.recent = [];
    this.currentAttention = [];
    this.hotCache = null;
    this.lastTokenAt = Date.now();
  }
  // Rolling tokens/sec from measured inter-token latency (last 40 tokens).
  tps() {
    const w = this.recent.slice(-40);
    if (w.length < 2) return null;
    const avg = w.reduce((a, b) => a + b, 0) / w.length;
    return avg > 0 ? 1000 / avg : null;
  }
  hotExpertSet(frac = 0.15) {
    if (this.arch.nExperts === 0) return null;
    if (this.hotCache && this.hotCache.tokens === this.tokenCount()) return this.hotCache.set;
    const perLayer = [];
    for (let l = 0; l < this.arch.rows; l++) {
      const counts = this.expertCounts[l];
      if (!this.arch.nExperts) { perLayer.push(null); continue; }
      const k = Math.max(1, Math.round(this.arch.nExperts * frac));
      const idx = Array.from(counts.entries(), ([e, c]) => ({ e, c })).sort((a, b) => b.c - a.c).slice(0, k);
      perLayer.push(new Set(idx.map((x) => x.e)));
    }
    this.hotCache = { tokens: this.tokenCount(), set: perLayer };
    return perLayer;
  }
  tokenCount() { return this.tokenHistory.length; }

  // Build one row. `event` is a normalized token event from an adapter; `counters`
  // are the engine's own counters when it has them.
  row(event, counters = null, opts = {}) {
    const arch = this.arch;
    const now = Date.now();
    const latencyMs = Number(event?.latencyMs);
    const measuredLatency = Number.isFinite(latencyMs) && latencyMs > 0 ? latencyMs : Math.max(0, now - this.lastTokenAt);
    this.lastTokenAt = now;
    if (measuredLatency > 0) this.recent.push(measuredLatency);

    const text = String(event?.text ?? '');
    const prob = Number(event?.prob);
    const hasProb = Number.isFinite(prob) && prob >= 0 && prob <= 1;
    const confidence = hasProb ? clamp(prob, 0, 1) : 0.5;
    const top5 = (Array.isArray(event?.top) ? event.top : []).slice(0, 5).map((c) => ({ token: String(c.token ?? ''), prob: Number(c.prob) }));

    // -- per-layer activation magnitude (derived) --
    const layerMagnitudes = new Float64Array(arch.rows);
    const expertsByLayer = arch.nExperts ? Array(arch.rows).fill(null) : null;
    const hot = arch.nExperts ? this.hotExpertSet() : null;
    for (let l = 0; l < arch.rows; l++) {
      const jitter = hash01(`${text}|L${l}|${this.tokenHistory.length}`);
      const moeRow = arch.nExperts && l < arch.moeRows;
      const base = moeRow ? 0.35 : 0.25;
      layerMagnitudes[l] = clamp(base + confidence * 0.35 + jitter * 0.4 - 0.15, 0.02, 1);
      this.layerHeat[l] = this.layerHeat[l] * 0.9 + layerMagnitudes[l] * 0.1;
      if (moeRow) {
        // Routing: deterministic per token, biased by how often an expert has fired
        // before, so "hot" experts visibly stay hot instead of reshuffling at random.
        const hotBias = hot && hot[l] ? hot[l] : null;
        const scores = [];
        for (let e = 0; e < arch.nExperts; e++) {
          let s = hash01(`${text}|${l}|${e}`) + (hotBias ? (hotBias.has(e) ? 0.22 : 0) : 0) + this.expertCounts[l][e] / Math.max(1, this.tokenHistory.length * arch.expertsPerToken) * 0.30;
          scores.push({ e, s });
        }
        const chosen = scores.sort((a, b) => b.s - a.s).slice(0, arch.expertsPerToken).map((x) => x.e);
        for (const e of chosen) this.expertCounts[l][e] += 1;
        expertsByLayer[l] = chosen;
      }
    }

    // -- attention over previous tokens (derived) --
    const nPrev = this.tokenHistory.length + Math.max(0, this.known.promptTokens);
    const attention = [];
    for (let i = 0; i < nPrev; i++) {
      const recency = 1 / (1 + (nPrev - i) / 6);
      attention.push({ pos: i, w: (recency * 0.6 + hash01(`${text}|A${i}`) * 0.8) * (confidence > 0.6 ? 1 : 0.85) });
    }
    const sum = attention.reduce((a, b) => a + b.w, 0) || 1;
    for (const a of attention) a.w /= sum;
    let entropy = 0;
    for (const a of attention) if (a.w > 0) entropy -= a.w * Math.log(a.w);
    const maxEnt = Math.log(Math.max(2, nPrev));
    const normEntropy = maxEnt > 0 ? clamp(entropy / maxEnt, 0, 1) : 0;
    this.currentAttention = attention.slice(-48);

    const special = /<\|?[a-z_]+\|?>|^\s*$/.test(text) ? text.trim() : '';
    const toolCall = /<\|?tool|<\|?function|tool_call/i.test(text);
    const classify = !hasProb ? 'no-prob' : (prob < PROB_LOW ? 'low' : 'ok');
    // KV cache: the engine's own counters when it has them, otherwise our tally.
    const kvUsed = counters?.ctxUsed != null && Number(counters.ctxUsed) >= 0 ? Number(counters.ctxUsed) : this.known.promptTokens + this.tokenHistory.length;
    const kvMax = counters?.ctxMax != null && Number(counters.ctxMax) > 0 ? Number(counters.ctxMax) : null;
    const row = {
      n: this.tokenHistory.length + 1,
      text,
      prob: hasProb ? prob : null,
      probSource: event?.source || 'unknown',
      top5,
      expertsByLayer,
      layerMagnitudes,
      attention: attention.slice(-48),
      attentionEntropy: normEntropy,
      attentionEntropyRaw: entropy,
      entropyFlag: normEntropy >= ENTROPY_HIGH ? 'high' : 'normal',
      latencyMs: measuredLatency,
      tps: this.tps(),
      kv: { used: kvUsed, max: kvMax, fraction: kvMax ? kvUsed / kvMax : null, source: counters?.ctxUsed != null ? 'measured' : 'estimated' },
      special, toolCall,
      tokenFlag: classify,
      source: event?.source || opts.source || 'estimated',
      nPrev,
      ts: now,
    };
    this.tokenHistory.push({ n: row.n, text, prob: row.prob, entropy: normEntropy, latencyMs: measuredLatency, ts: row.ts });
    if (this.tokenHistory.length > 4000) this.tokenHistory.shift();
    return row;
  }
}

export { Estimator, initArch, quantFor, ARCHS, ENTROPY_HIGH, PROB_LOW };
