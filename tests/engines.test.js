import test from 'node:test';
import assert from 'node:assert/strict';
import { getEngine, listEngines, registerEngine, resolveAdapterForKind } from '../engines/registry.js';
import { parseStrataMetricsJson, parseStrataPrometheus } from '../engines/strata/adapter.js';
import { sanitizeXrayEvent } from '../src/core/xrayEvents.js';

test('engines registry lists built-in adapters and supports registering custom engines', () => {
  const builtIns = listEngines().map((e) => e.id);
  assert.ok(builtIns.includes('llamacpp-xray'));
  assert.ok(builtIns.includes('strata'));
  assert.ok(builtIns.includes('openai-generic'));
  assert.equal(resolveAdapterForKind('strata').id, 'strata');
  assert.equal(resolveAdapterForKind('llamacpp').id, 'llamacpp-xray');

  registerEngine({ id: 'basalt-custom', name: 'Basalt Custom', mode: 'attach', capabilities: { layers: false } });
  assert.equal(getEngine('basalt-custom')?.name, 'Basalt Custom');
});

test('strata adapter parses JSON and Prometheus /metrics for speculative decode and expert cache', () => {
  const parsed = parseStrataMetricsJson({
    engine: { model: 'Qwen3.8-Flash-Next', max_context: 32768, expert_slots: 128, expert_cache_mib: 9200 },
    live: { state: 'generating', tok_s: 42.5, prefill_tok_s_mean: 610.2, prompt_read: 512 },
    totals: { prompt_tokens: 1000, output_tokens: 250, reused: 400, drafts_offered: 200, drafts_accepted: 150 },
    requests: [{ hit_rate: 0.94, experts_streamed: 12 }],
    hardware: { gpu_util: 96, gpu_temp: 64, gpu_power: 280 },
  });
  assert.equal(parsed.model, 'Qwen3.8-Flash-Next');
  assert.equal(parsed.specDecode.draftsOffered, 200);
  assert.equal(parsed.specDecode.draftsAccepted, 150);
  assert.equal(parsed.specDecode.acceptanceRate, 0.75);
  assert.equal(parsed.expertCache.lastHitRate, 0.94);
  assert.equal(parsed.expertCache.expertSlots, 128);

  const prom = parseStrataPrometheus([
    'strata:live_tok_s{model_name="qwen"} 38.4',
    'strata:last_hit_rate{model_name="qwen"} 0.91',
    'vllm:spec_decode_num_draft_tokens_total{model_name="qwen"} 100',
    'vllm:spec_decode_num_accepted_tokens_total{model_name="qwen"} 80',
  ].join('\n'));
  assert.equal(prom.decodeTps, 38.4);
  assert.equal(prom.expertCache.lastHitRate, 0.91);
  assert.equal(prom.specDecode.acceptanceRate, 0.8);
});

test('sanitizeXrayEvent preserves MoE route events and run_start expert counts', () => {
  const rs = sanitizeXrayEvent({ type: 'run_start', seq: 1, ts_ms: 10, run_id: 1, slot: 0, n_layers: 48, n_experts: 64, n_experts_used: 8 });
  assert.equal(rs.n_experts, 64);
  assert.equal(rs.n_experts_used, 8);

  const r = sanitizeXrayEvent({ type: 'route', seq: 2, ts_ms: 11, run_id: 1, slot: 0, token_idx: 3, layer: 12, experts: [3, 41], weights: [0.62, 0.38], secret: 'drop' });
  assert.deepEqual(r.experts, [3, 41]);
  assert.deepEqual(r.weights, [0.62, 0.38]);
  assert.equal('secret' in r, false);
});
