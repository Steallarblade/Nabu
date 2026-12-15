// Architecture knowledge base + model-name parsing.
// The estimation engine needs layer counts, expert counts and hidden dims even when
// the inference engine never reports them (which is the normal case).
import { normalize, hash01 } from './util.js';

export const ARCHS = {
  qwen3_moe:       { label: 'Qwen3 MoE',     family: 'moe',   layers: 48, hidden: 2048, n_experts: 128, experts_per_token: 8,  head: 'lm_head', kv_heads: 4, attn_heads: 16 },
  qwen2_moe:       { label: 'Qwen2 MoE',     family: 'moe',   layers: 24, hidden: 3584, n_experts: 60,  experts_per_token: 4,  head: 'lm_head', kv_heads: 4, attn_heads: 16 },
  gpt_oss:         { label: 'gpt-oss MoE',   family: 'moe',   layers: 48, hidden: 2880, n_experts: 64,  experts_per_token: 6,  head: 'lm_head', kv_heads: 8, attn_heads: 32 },
  llama4_moe:      { label: 'Llama4 MoE',    family: 'moe',   layers: 16, hidden: 5120, n_experts: 16,  experts_per_token: 2,  head: 'lm_head', kv_heads: 2, attn_heads: 32 },
  grok_moe:        { label: 'Grok MoE',      family: 'moe',   layers: 64, hidden: 3072, n_experts: 64,  experts_per_token: 8,  head: 'lm_head', kv_heads: 8, attn_heads: 32 },
  qwen3_dense:     { label: 'Qwen3 dense',   family: 'dense', layers: 36, hidden: 2560, n_experts: 0, experts_per_token: 0, head: 'lm_head', kv_heads: 8, attn_heads: 32 },
  llama_dense:     { label: 'LLaMA dense',   family: 'dense', layers: 32, hidden: 4096, n_experts: 0, experts_per_token: 0, head: 'lm_head', kv_heads: 8, attn_heads: 32 },
  phi_dense:       { label: 'Phi dense',     family: 'dense', layers: 32, hidden: 3072, n_experts: 0, experts_per_token: 0, head: 'lm_head', kv_heads: 8, attn_heads: 32 },
  gemma_dense:     { label: 'Gemma dense',   family: 'dense', layers: 28, hidden: 3840, n_experts: 0, experts_per_token: 0, head: 'lm_head', kv_heads: 4, attn_heads: 16 },
  mistral_dense:   { label: 'Mistral dense', family: 'dense', layers: 32, hidden: 4096, n_experts: 0, experts_per_token: 0, head: 'lm_head', kv_heads: 8, attn_heads: 32 },
  smol_dense:      { label: 'Small dense',   family: 'dense', layers: 18, hidden: 1536, n_experts: 0, experts_per_token: 0, head: 'lm_head', kv_heads: 4, attn_heads: 12 },
};

// Family is decided from the *name* only; nothing here talks to the engine.
const NAME_RULES = [
  [/qwen3.*-(a\d+b|a\d+b)\b|qwen\d-?\d+b-a\d+b/i, 'qwen3_moe'],
  [/qwen3/i,                                     'qwen3_dense'],
  [/qwen2|qwen1\.5/i,                           'qwen2_moe'],
  [/gpt-oss|gpt_oss/i,                          'gpt_oss'],
  [/llama-?4|scytale/i,                          'llama4_moe'],
  [/grok|rybot/i,                                'grok_moe'],
  [/gemma/i,                                     'gemma_dense'],
  [/phi|photon/i,                                'phi_dense'],
  [/mistral|mixtral/i,                           'mistral_dense'],
  [/llama|alpaca/i,                              'llama_dense'],
];

function sizeInName(name) {
  const m = /(\d+(?:\.\d+)?)\s*[bm]\b/i.exec(String(name || ''));
  return m ? parseFloat(m[1]) : null;
}

// Pick the architecture record for a model name (+ optional engine-reported quant).
export function archFor(modelName, quant) {
  const name = String(modelName || '');
  let key = null;
  for (const [re, k] of NAME_RULES) {
    if (re.test(name)) { key = k; break; }
  }
  if (!key) key = 'smol_dense';
  const base = ARCHS[key];
  const arch = { ...base, key, label: base.label, source: 'kb' };
  // Dense families: nudge the depth when the name carries a size hint, so a 1B and a 70B
  // model do not render the identical number of rows.
  const size = sizeInName(name);
  if (arch.family === 'dense' && size) {
    const L = arch.layers;
    if (size <= 1)      arch.layers = 14;
    else if (size <= 4) arch.layers = Math.min(L, 22);
    else if (size >= 70) arch.layers = Math.max(L, 56);
    if (arch.layers !== L) arch.note = `depth adjusted (${size}B hint)`;
  }
  if (/moe/i.test(name) && arch.family === 'dense' && key === 'smol_dense') arch.family = 'dense';
  return arch;
}

// Quantization: prefer what the engine reports, then the name suffix, then footprint.
export function quantFor(quant, modelName, sizeBytes) {
  const q = String(quant || '').trim();
  if (q) return q;
  const m = /[:_-]?([bq]\d(?:\.\d)?(?:_[a-z]{1,2})?[a-z]?)$/i.exec(String(modelName || ''));
  if (m) return m[1].toUpperCase();
  if (Number.isFinite(sizeBytes) && sizeBytes > 0) {
    const gb = sizeBytes / 1e9;
    if (gb < 1.0)  return 'Q4 (inferred)';
    if (gb < 2.0)  return 'Q4_K_M (inferred)';
    if (gb < 4.0)  return 'Q5/Q6 (inferred)';
    if (gb < 7.5)  return 'Q8 (inferred)';
    return 'FP16 (inferred)';
  }
  return 'unknown';
}

// Deterministic per-token jitter source shared by the estimator and the views.
export function tokenJitter(tokenText, layerIndex) {
  return hash01(`${tokenText}|${layerIndex}`);
}
