// Strata native engine adapter (Stage C Attach-mode /metrics parser).
// Parses Strata's JSON GET /metrics (serve/server.py) or Prometheus text (serve/prometheus.py).

function numOrNull(v) {
  if (v === null || v === undefined || v === '' || typeof v === 'boolean') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

export function parseStrataMetricsJson(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const live = raw.live || {};
  const totals = raw.totals || {};
  const engine = raw.engine || {};
  const requests = Array.isArray(raw.requests) ? raw.requests : [];
  const lastReq = requests[0] || {};
  const hw = raw.hardware || {};

  const draftsOffered = numOrNull(totals.drafts_offered);
  const draftsAccepted = numOrNull(totals.drafts_accepted);
  const specAcceptRate = (draftsOffered && draftsOffered > 0 && draftsAccepted !== null)
    ? Math.max(0, Math.min(1, draftsAccepted / draftsOffered))
    : null;
  const promptMs = numOrNull(totals.prompt_ms);
  const decodeMs = numOrNull(totals.decode_ms);
  const rawSlots = Array.isArray(live.slots) ? live.slots : [];
  const slots = rawSlots.map((s, idx) => ({
    id: numOrNull(s?.id) ?? idx,
    state: typeof s?.state === 'string' ? s.state : 'idle',
    processing: s?.state === 'reading' || s?.state === 'generating',
    promptTokens: numOrNull(s?.prompt_tokens),
    promptProcessed: numOrNull(s?.prompt_read ?? s?.prompt_processed),
    generatedTokens: numOrNull(s?.generated ?? s?.output_tokens),
  }));

  return {
    engine: 'strata',
    model: typeof engine.model === 'string' ? engine.model : null,
    maxContext: numOrNull(engine.max_context),
    state: typeof live.state === 'string' ? live.state : null,
    decodeTps: numOrNull(live.tok_s),
    prefillTps: numOrNull(live.prefill_tok_s_mean),
    lastDecodeTps: numOrNull(lastReq.decode_tok_s),
    promptRead: numOrNull(live.prompt_read),
    promptTokensTotal: numOrNull(totals.prompt_tokens),
    outputTokensTotal: numOrNull(totals.output_tokens),
    promptSeconds: promptMs !== null ? promptMs / 1000 : null,
    decodeSeconds: decodeMs !== null ? decodeMs / 1000 : null,
    requestsTotal: numOrNull(totals.requests),
    promptCacheReused: numOrNull(totals.reused),
    slots,
    specDecode: {
      draftsOffered,
      draftsAccepted,
      acceptanceRate: specAcceptRate,
      lastDraftsOffered: numOrNull(lastReq.drafts_offered),
      lastDraftsAccepted: numOrNull(lastReq.drafts_accepted),
    },
    expertCache: {
      lastHitRate: numOrNull(lastReq.hit_rate),
      hits: numOrNull(lastReq.hits),
      lookups: numOrNull(lastReq.lookups),
      expertSlots: numOrNull(engine.expert_slots ?? raw.expert_slots),
      expertCacheMiB: numOrNull(engine.expert_cache_mib ?? raw.expert_cache_mib),
      expertsStreamed: numOrNull(lastReq.experts_streamed),
      ramBlobs: numOrNull(lastReq.ram_blobs),
      fileBlobs: numOrNull(lastReq.file_blobs),
      fileMiB: numOrNull(lastReq.file_mb),
      pcieShare: numOrNull(lastReq.pcie_share),
      offloaded: numOrNull(lastReq.offloaded),
    },
    hardware: {
      gpuUtil: numOrNull(hw.gpu_util),
      gpuMemUsedBytes: numOrNull(hw.gpu_mem_used),
      gpuMemTotalBytes: numOrNull(hw.gpu_mem_total),
      gpuTempC: numOrNull(hw.gpu_temp),
      gpuPowerW: numOrNull(hw.gpu_power),
      ramUsedBytes: numOrNull(hw.ram_used),
      ramTotalBytes: numOrNull(hw.ram_total),
    },
  };
}

export function parseStrataPrometheus(text) {
  if (typeof text !== 'string' || !text.trim()) return null;
  const grab = (metricName) => {
    const re = new RegExp('^' + metricName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '(?:\\{[^}]*\\})?\\s+([+-]?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)', 'm');
    const m = text.match(re);
    return m ? numOrNull(m[1]) : null;
  };
  const draftsOffered = grab('vllm:spec_decode_num_draft_tokens_total');
  const draftsAccepted = grab('vllm:spec_decode_num_accepted_tokens_total');
  const acceptanceRate = (draftsOffered && draftsOffered > 0 && draftsAccepted !== null)
    ? Math.max(0, Math.min(1, draftsAccepted / draftsOffered))
    : null;
  return {
    engine: 'strata',
    decodeTps: grab('strata:live_tok_s'),
    prefillTps: grab('strata:live_prefill_tok_s_mean'),
    promptRead: grab('strata:live_prompt_read'),
    maxContext: grab('strata:engine_max_context'),
    promptTokensTotal: grab('vllm:prompt_tokens_total'),
    outputTokensTotal: grab('vllm:generation_tokens_total'),
    promptCacheReused: grab('vllm:prefix_cache_hits_total'),
    specDecode: { draftsOffered, draftsAccepted, acceptanceRate },
    expertCache: { lastHitRate: grab('strata:last_hit_rate') },
  };
}

export const strataAdapter = {
  id: 'strata',
  name: 'Strata (Native MoE + Speculative)',
  mode: 'attach',
  capabilities: {
    layers: false,
    vec_sample: false,
    lens: false,
    matmul: false,
    route: false,
    weight_heatmap: false,
    spec_decode: true,
    expert_cache: true,
  },
  parseMetricsJson: parseStrataMetricsJson,
  parsePrometheus: parseStrataPrometheus,
};
