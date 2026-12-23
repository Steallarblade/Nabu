// Anonymized numeric-only Model & Quantization Fingerprint builder + diff engine.
// Privacy guarantee: stores ONLY numeric layer statistics and hardware/model metadata
// (zero prompt text, zero generated text, zero token IDs, zero file paths).

function numOrNull(v) {
  return Number.isFinite(Number(v)) ? Number(v) : null;
}

export function buildRunFingerprint({
  label = '',
  modelName = '',
  architecture = '',
  quant = '',
  nLayers = 0,
  hiddenSize = null,
  nExperts = 0,
  nExpertsUsed = 0,
  captureMode = null,
  tps = null,
  layers = [],
  topicSepByLayer = null,
} = {}) {
  const cleanLayers = [];
  for (let i = 0; i < Math.max(nLayers, layers.length); i++) {
    const row = layers[i];
    if (!row) continue;
    const topicSep = topicSepByLayer instanceof Map
      ? numOrNull(topicSepByLayer.get(i))
      : (topicSepByLayer && typeof topicSepByLayer === 'object' ? numOrNull(topicSepByLayer[i]) : null);
    cleanLayers.push({
      layer: i,
      norm: numOrNull(row.norm),
      mean: numOrNull(row.mean),
      std: numOrNull(row.std),
      max_abs: numOrNull(row.max_abs),
      ms: numOrNull(row.ms),
      topic_sep: topicSep,
    });
  }
  const safeLabel = String(label || modelName || 'Run snapshot').replace(/[\r\n\0]/g, '').trim().slice(0, 64);
  return {
    schema: 'llm-iv-fingerprint/v1',
    createdAt: new Date().toISOString(),
    label: safeLabel,
    modelName: String(modelName || '').replace(/[\r\n\0]/g, '').trim().slice(0, 64) || null,
    architecture: String(architecture || '').replace(/[\r\n\0]/g, '').trim().slice(0, 32) || null,
    quant: String(quant || '').replace(/[\r\n\0]/g, '').trim().slice(0, 32) || null,
    nLayers: cleanLayers.length || Number(nLayers) || 0,
    hiddenSize: numOrNull(hiddenSize),
    nExperts: Number(nExperts) || 0,
    nExpertsUsed: Number(nExpertsUsed) || 0,
    captureMode: typeof captureMode === 'string' ? captureMode.slice(0, 16) : null,
    tps: numOrNull(tps),
    layers: cleanLayers,
  };
}

export function parseFingerprintJson(raw) {
  let obj = raw;
  if (typeof raw === 'string') {
    try { obj = JSON.parse(raw); } catch { return null; }
  }
  if (!obj || typeof obj !== 'object' || obj.schema !== 'llm-iv-fingerprint/v1' || !Array.isArray(obj.layers)) {
    return null;
  }
  return buildRunFingerprint({
    label: obj.label,
    modelName: obj.modelName,
    architecture: obj.architecture,
    quant: obj.quant,
    nLayers: obj.nLayers,
    hiddenSize: obj.hiddenSize,
    nExperts: obj.nExperts,
    nExpertsUsed: obj.nExpertsUsed,
    captureMode: obj.captureMode,
    tps: obj.tps,
    layers: obj.layers,
    topicSepByLayer: Object.fromEntries(obj.layers.map((l) => [l.layer, l.topic_sep])),
  });
}

// Compare Fingerprint A (baseline) vs Fingerprint B (candidate) across matching layers.
// Returns per-layer relative/absolute deltas + summary stats (mean norm drift, peak drift layer, speed delta).
export function diffFingerprints(fpA, fpB) {
  if (!fpA || !fpB || !Array.isArray(fpA.layers) || !Array.isArray(fpB.layers)) return null;
  const mapA = new Map(fpA.layers.map((l) => [l.layer, l]));
  const mapB = new Map(fpB.layers.map((l) => [l.layer, l]));
  const allLayers = [...new Set([...mapA.keys(), ...mapB.keys()])].sort((a, b) => a - b);

  const perLayer = [];
  let sumAbsNormPct = 0;
  let countNormPct = 0;
  let peakDriftLayer = -1;
  let peakDriftPct = 0;
  let sumMsDelta = 0;
  let countMs = 0;

  for (const idx of allLayers) {
    const a = mapA.get(idx);
    const b = mapB.get(idx);
    const normA = numOrNull(a?.norm);
    const normB = numOrNull(b?.norm);
    const normDelta = (normA != null && normB != null) ? (normB - normA) : null;
    const normPct = (normA != null && normB != null && Math.abs(normA) > 1e-6)
      ? ((normB - normA) / Math.abs(normA)) * 100
      : null;
    const msA = numOrNull(a?.ms);
    const msB = numOrNull(b?.ms);
    const msDelta = (msA != null && msB != null) ? (msB - msA) : null;
    const sepA = numOrNull(a?.topic_sep);
    const sepB = numOrNull(b?.topic_sep);
    const sepDelta = (sepA != null && sepB != null) ? (sepB - sepA) : null;

    if (normPct != null) {
      const absP = Math.abs(normPct);
      sumAbsNormPct += absP;
      countNormPct++;
      if (absP >= peakDriftPct) { peakDriftPct = absP; peakDriftLayer = idx; }
    }
    if (msDelta != null) { sumMsDelta += msDelta; countMs++; }

    perLayer.push({ layer: idx, normA, normB, normDelta, normPct, msA, msB, msDelta, sepA, sepB, sepDelta });
  }

  const tpsDelta = (fpA.tps != null && fpB.tps != null) ? (fpB.tps - fpA.tps) : null;
  const tpsPct = (fpA.tps != null && fpB.tps != null && fpA.tps > 0) ? ((fpB.tps - fpA.tps) / fpA.tps) * 100 : null;

  return {
    labelA: fpA.label,
    labelB: fpB.label,
    layersCompared: countNormPct,
    meanAbsNormDriftPct: countNormPct ? sumAbsNormPct / countNormPct : null,
    peakDriftLayer,
    peakDriftPct: countNormPct ? peakDriftPct : null,
    meanMsDelta: countMs ? sumMsDelta / countMs : null,
    tpsA: fpA.tps,
    tpsB: fpB.tps,
    tpsDelta,
    tpsPct,
    perLayer,
  };
}
