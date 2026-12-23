const TYPES = new Set(['capabilities', 'run_start', 'phase', 'prefill_progress', 'layer', 'vec_sample', 'matmul', 'lens', 'route', 'attn', 'spec_round', 'token', 'stop', 'dropped']);
const CAPTURE_MODES = new Set(['off', 'light', 'full']);
const LAYER_NODES = new Set(['l_out', 'attn_residual']);
const STOP_REASONS = new Set(['eos', 'stop', 'stop_string', 'limit', 'length', 'complete', 'cancelled', 'canceled', 'cancelled_or_error', 'abort', 'error', 'unknown']);

function numberOrNull(value) {
  if (value === null || value === undefined || value === '') return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function safeString(value, maxLen = 64) {
  if (typeof value !== 'string') return null;
  const trimmed = value.replace(/[\r\n\0]/g, '').trim();
  return trimmed ? trimmed.slice(0, maxLen) : null;
}

function sanitizeCapabilitiesList(rawList) {
  if (!Array.isArray(rawList)) return null;
  const out = [];
  for (const item of rawList.slice(0, 16)) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    const name = safeString(item.name, 32);
    if (!name) continue;
    const entry = { name, available: item.available === true };
    const reason = safeString(item.reason, 160);
    if (!entry.available && reason) entry.reason = reason;
    out.push(entry);
  }
  return out;
}

export function normalizeCaptureMode(value, fallback = 'off') {
  const mode = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return CAPTURE_MODES.has(mode) ? mode : fallback;
}

// Deliberately allowlist event types and fields. Prompt/response text, keys, and
// unknown future fields never cross the main-to-renderer IPC boundary.
export function sanitizeXrayEvent(raw, { tokenIdsEnabled = false } = {}) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return { type: 'unknown' };
  const type = TYPES.has(raw.type) ? raw.type : 'unknown';
  if (type === 'capabilities') {
    return {
      type,
      token_ids_enabled: typeof raw.token_ids_enabled === 'boolean' ? raw.token_ids_enabled : null,
      capture: CAPTURE_MODES.has(raw.capture) ? raw.capture : null,
      matmul_enabled: typeof raw.matmul_enabled === 'boolean' ? raw.matmul_enabled : null,
      attn_residual_enabled: typeof raw.attn_residual_enabled === 'boolean' ? raw.attn_residual_enabled : null,
      attn_weights_enabled: typeof raw.attn_weights_enabled === 'boolean' ? raw.attn_weights_enabled : null,
      lens_enabled: typeof raw.lens_enabled === 'boolean' ? raw.lens_enabled : null,
    };
  }
  if (type === 'unknown') return { type };
  const event = {
    type,
    seq: numberOrNull(raw.seq),
    ts_ms: numberOrNull(raw.ts_ms),
    run_id: numberOrNull(raw.run_id),
    slot: numberOrNull(raw.slot),
  };
  if (type === 'run_start') {
    event.prompt_tokens = numberOrNull(raw.prompt_tokens);
    event.capture = CAPTURE_MODES.has(raw.capture) ? raw.capture : null;
    event.probed = typeof raw.probed === 'boolean' ? raw.probed : null;
    event.n_layers = numberOrNull(raw.n_layers);
    event.hidden_size = numberOrNull(raw.hidden_size);
    event.n_experts = numberOrNull(raw.n_experts);
    event.n_experts_used = numberOrNull(raw.n_experts_used);
    event.capabilities = sanitizeCapabilitiesList(raw.capabilities);
  }
  if (type === 'phase') {
    event.phase = raw.phase === 'prefill' || raw.phase === 'decode' ? raw.phase : null;
    if (event.phase === 'decode') {
      event.cached_tokens = numberOrNull(raw.cached_tokens);
      event.prompt_tokens_processed = numberOrNull(raw.prompt_tokens_processed);
    }
  }
  if (type === 'prefill_progress') {
    event.processed = numberOrNull(raw.processed);
    event.total = numberOrNull(raw.total);
  }
  if (type === 'layer') {
    event.token_idx = numberOrNull(raw.token_idx);
    event.layer = numberOrNull(raw.layer);
    event.node = LAYER_NODES.has(raw.node) ? raw.node : null;
    event.norm = numberOrNull(raw.norm);
    event.mean = numberOrNull(raw.mean);
    event.std = numberOrNull(raw.std);
    event.max_abs = numberOrNull(raw.max_abs);
    event.ms = numberOrNull(raw.ms);
  }
  if (type === 'vec_sample') {
    event.token_idx = numberOrNull(raw.token_idx);
    event.layer = numberOrNull(raw.layer);
    event.node = LAYER_NODES.has(raw.node) ? raw.node : null;
    event.values = Array.isArray(raw.values)
      ? raw.values.slice(0, 64).map((v) => numberOrNull(v) ?? 0)
      : null;
  }
  if (type === 'matmul') {
    event.token_idx = numberOrNull(raw.token_idx);
    event.layer = numberOrNull(raw.layer);
    event.tensor = safeString(raw.tensor, 64);
    event.node = safeString(raw.node, 64);
  }
  if (type === 'lens') {
    event.token_idx = numberOrNull(raw.token_idx);
    event.layer = numberOrNull(raw.layer);
    event.top = Array.isArray(raw.top)
      ? raw.top.slice(0, 5).map((item) => ({
        token: typeof item?.token === 'string' ? item.token.slice(0, 32) : '',
        id: numberOrNull(item?.id),
        p: numberOrNull(item?.p),
      }))
      : [];
  }
  if (type === 'route') {
    event.token_idx = numberOrNull(raw.token_idx);
    event.layer = numberOrNull(raw.layer);
    event.experts = Array.isArray(raw.experts) ? raw.experts.slice(0, 16).map((v) => numberOrNull(v)).filter((v) => v !== null) : [];
    event.weights = Array.isArray(raw.weights) ? raw.weights.slice(0, 16).map((v) => numberOrNull(v) ?? 0) : [];
  }
  if (type === 'attn') {
    event.token_idx = numberOrNull(raw.token_idx);
    event.layer = numberOrNull(raw.layer);
    event.kv_len = numberOrNull(raw.kv_len);
    event.positions = Array.isArray(raw.positions) ? raw.positions.slice(0, 16).map((v) => numberOrNull(v)).filter((v) => v !== null) : [];
    event.weights = Array.isArray(raw.weights) ? raw.weights.slice(0, 16).map((v) => numberOrNull(v) ?? 0) : [];
  }
  if (type === 'spec_round') {
    event.round = numberOrNull(raw.round);
    event.source = safeString(raw.source, 24);
    event.drafted = numberOrNull(raw.drafted);
    event.accepted = numberOrNull(raw.accepted);
    event.ms = numberOrNull(raw.ms);
  }
  if (type === 'token') {
    event.token_idx = numberOrNull(raw.token_idx);
    if (tokenIdsEnabled) event.token_id = numberOrNull(raw.token_id);
  }
  if (type === 'stop') {
    event.generated_tokens = numberOrNull(raw.generated_tokens);
    event.reason = STOP_REASONS.has(raw.reason) ? raw.reason : null;
  }
  if (type === 'dropped') event.count = numberOrNull(raw.count);
  return event;
}

export function streamHttpStatus(status) {
  if (status === 401) return { state: 'auth-error', message: 'X-Ray stream rejected the API key (HTTP 401).' };
  if (status === 409) return { state: 'stream-conflict', message: 'Another X-Ray viewer is connected (HTTP 409).' };
  if (status === 503) return { state: 'stream-unavailable', message: 'X-Ray stream unavailable (HTTP 503); check model readiness and XRAY_EVENTS=1.' };
  return { state: 'stream-error', message: 'X-Ray stream request failed (HTTP ' + status + ').' };
}

export function notAvailable(value) {
  return value === null || value === undefined || value === '' ? 'not available' : String(value);
}

export async function consumeSseStream(body, onEvent, { onInvalid = () => {}, maxFrameBytes = 1024 * 1024 } = {}) {
  if (!body) throw new Error('SSE response body is unavailable.');
  const decoder = new TextDecoder();
  let buffer = '';
  let atStart = true;
  const dispatch = (frame) => {
    const data = frame.split(/\r?\n/).filter((line) => line.startsWith('data:')).map((line) => line.slice(5).replace(/^ /, '')).join('\n');
    if (!data) return;
    try { onEvent(JSON.parse(data)); } catch { onInvalid(); }
  };
  for await (const chunk of body) {
    buffer += decoder.decode(chunk, { stream: true });
    if (atStart && buffer.length) { buffer = buffer.replace(/^\uFEFF/, ''); atStart = false; }
    buffer = buffer.replace(/\r\n/g, '\n');
    if (Buffer.byteLength(buffer, 'utf8') > maxFrameBytes && !buffer.includes('\n\n')) {
      buffer = '';
      onInvalid();
      continue;
    }
    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) >= 0) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      dispatch(frame);
    }
  }
  buffer += decoder.decode();
  if (atStart) buffer = buffer.replace(/^\uFEFF/, '');
  buffer = buffer.replace(/\r\n/g, '\n');
  if (buffer.trim()) dispatch(buffer);
}
