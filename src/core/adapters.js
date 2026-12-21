// Engine adapters. Each one speaks the engine's own HTTP API and normalises the
// answer into the shape the UI needs. Only Ollama / llama.cpp / OpenAI-compatible
// (LM Studio, Strata) transports are implemented; the shape differences are small.
import { normalize } from './util.js';
import { processMemory } from './usage.js';
import { logOutbound } from './actions.js';
import { parseStrataMetricsJson, parseStrataPrometheus } from '../../engines/strata/adapter.js';

const FETCH_TIMEOUT = 8000;

async function httpJson(url, body, timeout = FETCH_TIMEOUT, apiKey = null, onTrigger = null, caller = 'adapter.httpJson') {
  logOutbound(onTrigger, url, caller);
  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), timeout);
  try {
    const res = await fetch(url, {
      method: body ? 'POST' : 'GET',
      headers: { accept: 'application/json', ...(body ? { 'content-type': 'application/json' } : {}), ...(apiKey ? { authorization: `Bearer ${apiKey}` } : {}) },
      body: body ? JSON.stringify(body) : undefined,
      signal: ac.signal,
    });
    if (!res.ok) return { ok: false, status: res.status, error: res.status === 401 ? 'API key required' : `HTTP ${res.status} ${res.statusText || ''}`.trim() };
    return { ok: true, status: res.status, data: await res.json() };
  } catch (err) {
    return { ok: false, error: err.name === 'AbortError' ? 'timeout' : String(err.code || err.message) };
  } finally { clearTimeout(t); }
}

// Normalise an engine "models" payload into our row shape.
function modelRows(kind, data) {
  const arr = Array.isArray(data?.models) ? data.models : Array.isArray(data?.data) ? data.data : Array.isArray(data) ? data : [];
  const rows = [];
  for (const m of arr) {
    const name = normalize(m.name || m.model || m.id);
    if (!name) continue;
    const details = m.details || m.model_details || {};
    rows.push({
      name, size: Number(m.size || m.size_bytes || 0) || 0, vram: Number(m.size_vram || 0) || 0,
      quant: normalize(details.quantization_layer || m.quantization), family: normalize(details.family || m.family),
      params: normalize(details.parameter_size || m.parameter_size),
      running: Number(m.process_count || 0) > 0 || Number(m.size_vram || 0) > 0 || !!m.running,
      digest: normalize(m.digest), expiresAt: normalize(m.expires_at),
    });
  }
  return rows;
}

// SSE / NDJSON line reader shared by the streaming endpoints.
async function* lines(res, mode, timer) {
  const reader = res.body?.getReader();
  if (!reader) { clearTimeout(timer); return; }
  const decoder = new TextDecoder();
  let buffer = '';
  const parse = (raw) => {
    const line = raw.trim();
    if (!line) return null;
    if (mode === 'sse') {
      if (!line.startsWith('data:')) return null;
      const payload = line.slice(5).trim();
      if (payload === '[DONE]') return { done: true };
      try { return JSON.parse(payload); } catch { return null; }
    }
    try { return JSON.parse(line); } catch { return null; }
  };
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const rows = buffer.split('\n');
      buffer = rows.pop() || '';
      for (const row of rows) {
        const event = parse(row);
        if (event) { yield event; if (event.done) return; }
      }
      if (done) break;
    }
    if (buffer) { const event = parse(buffer); if (event) yield event; }
  } finally {
    clearTimeout(timer);
    try { reader.releaseLock(); } catch { /* stream already closed */ }
  }
}

function failedStream(error, timer) {
  clearTimeout(timer);
  return { error: String(error?.code || error?.message || error) };
}

// OpenAI-style chunk -> token event.
function openaiEvent(chunk, source) {
  const choice = Array.isArray(chunk?.choices) ? chunk.choices[0] : null;
  const usage = chunk?.usage;
  const metrics = usage ? { promptTokens: usage.prompt_tokens, generatedTokens: usage.completion_tokens } : null;
  if (!choice) return metrics ? { metrics, source } : null;
  const content = choice.logprobs?.content || [];
  const first = Array.isArray(content) ? content[0] : null;
  const top = Array.isArray(first?.top_logprobs)
    ? first.top_logprobs.slice(0, 5).map((c) => ({ token: normalize(c.token), prob: Math.exp(Number(c.logprob ?? -99)) }))
    : [];
  const text = typeof choice.delta?.content === 'string' ? choice.delta.content : (typeof choice.text === 'string' ? choice.text : null);
  const finish = normalize(choice.finish_reason);
  if (!text && !finish && !top.length && !metrics) return null;
  const chosenLogprob = first?.logprob == null ? null : Number(first.logprob);
  return { text, top, prob: chosenLogprob !== null && Number.isFinite(chosenLogprob) ? Math.exp(chosenLogprob) : null, finish, metrics, source };
}

// Ollama generate chunk -> token event.
function ollamaEvent(chunk, source) {
  if (!chunk) return null;
  const top = [];
  const lp = Array.isArray(chunk.logprobs) ? chunk.logprobs : [];
  for (const c of lp) top.push({ token: normalize(c.token), logprob: Number(c.logprob ?? -99) });
  const text = typeof chunk.response === 'string' ? chunk.response : null;
  if (!text && !chunk.done) return null;
  const promptTokens = chunk.prompt_eval_count;
  const generatedTokens = chunk.eval_count;
  const promptMs = Number(chunk.prompt_eval_duration) / 1e6;
  const decodeMs = Number(chunk.eval_duration) / 1e6;
  const metrics = chunk.done ? {
    promptTokens, generatedTokens,
    promptMs: Number.isFinite(promptMs) && promptMs > 0 ? promptMs : null,
    decodeMs: Number.isFinite(decodeMs) && decodeMs > 0 ? decodeMs : null,
    promptTps: promptMs > 0 && Number.isFinite(Number(promptTokens)) ? Number(promptTokens) * 1000 / promptMs : null,
    decodeTps: decodeMs > 0 && Number.isFinite(Number(generatedTokens)) ? Number(generatedTokens) * 1000 / decodeMs : null,
  } : null;
  return { text, top: top.map((c) => ({ token: c.token, prob: Math.exp(c.logprob) })), prob: top.length ? Math.exp(top[0].logprob) : null, finish: chunk.done ? 'stop' : '', metrics, source };
}

// llama.cpp native /completion chunk.
function llamaCppEvent(chunk, source) {
  if (!chunk) return null;
  const probabilityRows = Array.isArray(chunk.probs) ? chunk.probs : Array.isArray(chunk.completion_probabilities) ? chunk.completion_probabilities : [];
  const primary = probabilityRows[0] || null;
  const candidateRows = primary?.top_logprobs || chunk.top_probs || [];
  const top = candidateRows.slice(0, 5).map((c) => ({ token: normalize(c.token || c.tok_str || c.token_str), prob: Number(c.prob ?? (c.logprob == null ? c.p : Math.exp(Number(c.logprob)))) }));
  const text = typeof chunk.token === 'string' ? chunk.token : typeof chunk.content === 'string' ? chunk.content : null;
  const t = chunk.timings || {};
  // The final /completion object can include `tokens: []` even when
  // `timings.predicted_n` has the actual generated-token count.
  const generatedTokens = t.predicted_n != null && Number.isFinite(Number(t.predicted_n))
    ? Number(t.predicted_n)
    : Array.isArray(chunk.tokens) ? chunk.tokens.length : null;
  const metrics = (chunk.stop || chunk.stopping_word || chunk.tokens_evaluated != null) ? {
    promptTokens: chunk.tokens_evaluated ?? t.prompt_n,
    generatedTokens,
    promptMs: t.prompt_ms,
    decodeMs: t.predicted_ms,
    promptTps: t.prompt_per_second,
    decodeTps: t.predicted_per_second,
    predictedMs: t.predicted_ms,
    predictedPerSecond: t.predicted_per_second,
  } : null;
  if (!text && !chunk.stop && !top.length && !metrics) return null;
  return { text, top, prob: Number.isFinite(top[0]?.prob) ? top[0].prob : null, finish: chunk.stop ? 'stop' : '', metrics, source };
}

class BaseAdapter {
  constructor(info) {
    this.id = info.id; this.kind = info.kind; this.label = info.label;
    this.port = info.port; this.baseUrl = info.baseUrl; this.pid = info.pid;
    this.processScan = info.processScan || null;
    this.onTrigger = info.onTrigger || null;
    this.capabilities = { counters: false, logprobs: false, vram: false, params: false };
    this.params = info.params || {};
    this.apiKey = null;
    this.authRequired = !!info.authRequired;
  }
  async models() { return []; }
  async counters() { return null; }
  async generate(prompt, opts = {}) { void prompt; void opts; return []; }
  async ping() { return { ok: false, error: 'not implemented' }; }
}

// ---- Ollama -------------------------------------------------------------------
class OllamaAdapter extends BaseAdapter {
  constructor(info) {
    super(info);
    this.capabilities = { counters: false, requestUsage: true, timings: true, logprobs: true, vram: false, params: false };
  }
  async models() {
    const tags = await httpJson(`${this.baseUrl}/api/tags`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'ollama.models');
    const ps = await httpJson(`${this.baseUrl}/api/ps`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'ollama.models');
    const rows = modelRows('ollama', tags.data);
    const running = modelRows('ollama', ps.data);
    for (const r of running) {
      const hit = rows.find((x) => x.name === r.name);
      if (hit) { hit.running = true; hit.vram = r.vram || hit.vram; hit.expiresAt = r.expiresAt || hit.expiresAt; }
      else rows.push(r);
    }
    return rows;
  }
  async generate(prompt, opts = {}) {
    const body = { model: opts.model, prompt, stream: true, raw: false, add_generation_prompt: true, options: { temperature: opts.temperature, top_p: opts.topP, top_k: opts.topK, num_predict: opts.numPredict } };
    if (opts.logprobs) { body.logprobs = true; body.top_logprobs = 5; }
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 60000);
    let res;
    const url = `${this.baseUrl}/api/generate`; logOutbound(this.onTrigger, url, 'ollama.generate');
    try { res = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', ...(this.apiKey ? { authorization: `Bearer ${this.apiKey}` } : {}) }, body: JSON.stringify(body), signal: ac.signal }); }
    catch (err) { return failedStream(err, t); }
    if (!res.ok) { clearTimeout(t); return { error: `HTTP ${res.status}` }; }
    return { stream: lines(res, 'ndjson', t), event: ollamaEvent };
  }
  async ping() { const r = await httpJson(`${this.baseUrl}/api/version`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'ollama.ping'); return { ok: r.ok, version: r.data?.version, status: r.status, error: r.error }; }
}

// ---- llama.cpp / llama-server -------------------------------------------------
class LlamaCppAdapter extends BaseAdapter {
  constructor(info) {
    super(info);
    this.capabilities = { counters: true, requestUsage: true, timings: true, logprobs: true, vram: false, params: false };
  }
  async models() { return modelRows('llamacpp', (await httpJson(`${this.baseUrl}/v1/models`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'llamacpp.models')).data); }
  async props() {
    const started = Date.now();
    const query = this.model ? `?model=${encodeURIComponent(this.model)}` : '';
    const propsUrl = `${this.baseUrl}/props${query}`;
    const result = await httpJson(propsUrl, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'llamacpp.props');
    if (!result.ok) return { ok: false, status: result.status ?? null, latencyMs: Date.now() - started, error: result.error || 'GET /props failed' };
    const p = result.data || {};
    // Deliberately allowlist metadata. In particular, chat_template is never
    // retained or sent to the renderer.
    const props = {};
    for (const key of ['model_alias', 'model_path', 'model_ftype', 'total_slots', 'build_info', 'is_sleeping']) if (p[key] !== undefined) props[key] = p[key];
    return { ok: true, status: result.status, latencyMs: Date.now() - started, props };
  }
  // Prometheus counters are the passive-observer gift: they move even when
  // another process is driving the generation.
  async counters() {
    const result = await this.readMetrics();
    return result.ok ? result.metrics : null;
  }
  async readMetrics() {
    const started = Date.now();
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 5000);
    const query = this.model ? `?model=${encodeURIComponent(this.model)}` : '';
    try {
      const url = `${this.baseUrl}/metrics${query}`; logOutbound(this.onTrigger, url, 'llamacpp.metrics');
      const response = await fetch(url, { signal: ac.signal, headers: this.apiKey ? { authorization: `Bearer ${this.apiKey}` } : {} });
      const text = response.ok ? await response.text() : '';
      return { ok: response.ok, status: response.status, error: response.ok ? null : response.status === 401 ? 'API key required' : `HTTP ${response.status} ${response.statusText || ''}`.trim(), latencyMs: Date.now() - started, metrics: response.ok ? parseLlamaMetrics(text) : null };
    } catch (error) {
      return { ok: false, status: null, error: error?.name === 'AbortError' ? 'request timed out after 5000 ms' : String(error?.cause?.code || error?.code || error?.message || 'connection failed'), latencyMs: Date.now() - started, metrics: null };
    } finally { clearTimeout(t); }
  }
  async readSlots() {
    const started = Date.now();
    const url = `${this.baseUrl}/slots`;
    const result = await httpJson(url, null, 5000, this.apiKey, this.onTrigger, 'llamacpp.slots');
    return { ...result, latencyMs: Date.now() - started, slots: result.ok && Array.isArray(result.data) ? result.data : null };
  }
  async pollTelemetry() {
    const [slots, metrics] = await Promise.all([this.readSlots(), this.readMetrics()]);
    return { slots, metrics };
  }
  async generate(prompt, opts = {}) {
    const body = { prompt, stream: true, temperature: opts.temperature, top_p: opts.topP, top_k: opts.topK, n_predict: opts.numPredict, n_probs: 5, timings_per_token: true };
    if (opts.cachePrompt != null) body.cache_prompt = !!opts.cachePrompt;
    if (opts.ignoreEos != null) body.ignore_eos = !!opts.ignoreEos;
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 60000);
    let res;
    const url = `${this.baseUrl}/completion`; logOutbound(this.onTrigger, url, 'llamacpp.generate');
    try { res = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', ...(this.apiKey ? { authorization: `Bearer ${this.apiKey}` } : {}) }, body: JSON.stringify(body), signal: ac.signal }); }
    catch (err) { return failedStream(err, t); }
    if (!res.ok) { clearTimeout(t); return { error: `HTTP ${res.status}` }; }
    return { stream: lines(res, 'sse', t), event: llamaCppEvent };
  }
  async ping() { const r = await httpJson(`${this.baseUrl}/health`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'llamacpp.ping'); return { ok: r.ok, status: r.status, error: r.error }; }
}

export function parseLlamaMetrics(text = '') {
  const out = {};
  const keys = {
    'llamacpp:prompt_tokens_total': 'promptTokens',
    'llamacpp:prompt_seconds_total': 'promptSeconds',
    'llamacpp:tokens_predicted_total': 'generatedTokens',
    'llamacpp:tokens_predicted_seconds_total': 'decodeSeconds',
    'llamacpp:prompt_tokens_seconds': 'promptTps',
    'llamacpp:predicted_tokens_seconds': 'decodeTps',
    'llamacpp:requests_processing': 'requestsProcessing',
    'llamacpp:n_tokens_max': 'ctxHighWater',
    'llamacpp:prompt_tokens_cached_total': 'cachedPromptTokens',
    'llamacpp:tokens_cached_total': 'cachedPromptTokens',
  };
  for (const line of String(text).split('\n')) {
    const match = /^([a-zA-Z:_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)/.exec(line.trim());
    if (!match || !keys[match[1]]) continue;
    const value = Number(match[2]);
    if (Number.isFinite(value)) out[keys[match[1]]] = value;
  }
  return out;
}

// ---- OpenAI-compatible (LM Studio, Strata, vLLM, llama.cpp /v1, ...) ----------
class OpenAIAdapter extends BaseAdapter {
  constructor(info) {
    super(info);
    this.capabilities = { counters: false, requestUsage: true, timings: false, logprobs: true, vram: false, params: false };
  }
  async models() { return modelRows('openai', (await httpJson(`${this.baseUrl}/v1/models`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'openai.models')).data); }
  async generate(prompt, opts = {}) {
    const body = { model: opts.model, messages: [{ role: 'user', content: prompt }], stream: true, temperature: opts.temperature, top_p: opts.topP, top_k: opts.topK, max_tokens: opts.numPredict, logprobs: true, top_logprobs: 5, stream_options: { include_usage: true } };
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 60000);
    let res;
    const url = `${this.baseUrl}/v1/chat/completions`; logOutbound(this.onTrigger, url, 'openai.generate');
    try { res = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', ...(this.apiKey ? { authorization: `Bearer ${this.apiKey}` } : {}) }, body: JSON.stringify(body), signal: ac.signal }); }
    catch (err) { return failedStream(err, t); }
    if (!res.ok) { clearTimeout(t); return { error: `HTTP ${res.status}` }; }
    return { stream: lines(res, 'sse', t), event: openaiEvent };
  }
  async ping() { const r = await httpJson(`${this.baseUrl}/v1/models`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'openai.ping'); return { ok: r.ok, models: Array.isArray(r.data?.data) ? r.data.data.length : 0, status: r.status, error: r.error }; }
}

// ---- Strata -------------------------------------------------------------------
// Strata answers on an OpenAI-compatible surface plus GET /metrics (JSON by default,
// Prometheus text on Accept: text/plain) with speculative decoding and 3-tier MoE
// expert cache telemetry. Zero patches to Strata required.
class StrataAdapter extends OpenAIAdapter {
  constructor(info) {
    super(info);
    this.id = 'strata'; this.kind = 'strata'; this.label = 'Strata';
    this.capabilities = { counters: true, requestUsage: true, timings: true, logprobs: true, vram: true, params: false, specDecode: true, expertCache: true };
  }
  async metrics() {
    const url = `${this.baseUrl}/metrics`;
    logOutbound(this.onTrigger, url, 'strata.metrics');
    const started = Date.now();
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), FETCH_TIMEOUT);
    try {
      const res = await fetch(url, {
        headers: { accept: 'application/json, text/plain', ...(this.apiKey ? { authorization: `Bearer ${this.apiKey}` } : {}) },
        signal: ac.signal,
      });
      const latencyMs = Date.now() - started;
      if (!res.ok) return { ok: false, status: res.status, latencyMs, error: res.status === 401 ? 'API key required' : `HTTP ${res.status}`, metrics: null };
      const text = await res.text();
      let parsed = null;
      const trimmed = text.trim();
      if (trimmed.startsWith('{')) {
        try { parsed = parseStrataMetricsJson(JSON.parse(trimmed)); } catch { parsed = null; }
      }
      if (!parsed) parsed = parseStrataPrometheus(text);
      if (!parsed) return { ok: false, status: res.status, latencyMs, error: 'Unrecognized Strata /metrics payload', metrics: null };
      return {
        ok: true,
        status: res.status,
        latencyMs,
        error: null,
        metrics: {
          promptTokens: parsed.promptTokensTotal ?? null,
          generatedTokens: parsed.outputTokensTotal ?? null,
          promptSeconds: parsed.promptSeconds ?? null,
          decodeSeconds: parsed.decodeSeconds ?? null,
          cachedPromptTokens: parsed.promptCacheReused ?? null,
          strata: parsed,
        },
      };
    } catch (err) {
      return { ok: false, status: null, latencyMs: Date.now() - started, error: err.name === 'AbortError' ? 'timeout' : String(err.code || err.message), metrics: null };
    } finally { clearTimeout(t); }
  }
  async counters() {
    const r = await this.metrics();
    return r.ok ? r.metrics : null;
  }
  async pollTelemetry() {
    const metrics = await this.metrics();
    const strata = metrics.metrics?.strata || null;
    const rawSlots = Array.isArray(strata?.slots) ? strata.slots : [];
    const slots = rawSlots.map((s) => ({
      id: s.id,
      is_processing: !!s.processing,
      n_ctx: strata?.maxContext ?? null,
      n_decoded: s.generatedTokens ?? 0,
      n_past: s.promptProcessed ?? 0,
      next_token: [{ n_remain: s.processing ? 1 : 0, n_decoded: s.generatedTokens ?? 0, has_next_token: s.state === 'generating' }],
    }));
    return {
      slots: { ok: metrics.ok, status: metrics.status, latencyMs: metrics.latencyMs, error: metrics.error, slots },
      metrics,
    };
  }
  async ping() { const r = await httpJson(`${this.baseUrl}/v1/models`, null, FETCH_TIMEOUT, this.apiKey, this.onTrigger, 'strata.ping'); return { ok: r.ok, models: Array.isArray(r.data?.data) ? r.data.data.length : 0, status: r.status, error: r.error, via: this.via }; }
}

export const ADAPTERS = {
  ollama: OllamaAdapter,
  llamacpp: LlamaCppAdapter,
  openai: OpenAIAdapter,
  strata: StrataAdapter,
};

export { httpJson, modelRows };
