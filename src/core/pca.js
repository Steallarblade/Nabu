// Real 64->3 Principal Component Analysis (PCA) for 3D Topic Landmarks.
// Operates strictly on real measured vec_sample vectors collected from user-triggered anchor probes.

export const TOPIC_ANCHORS = [
  { id: 'science', label: 'Science', color: '#4fb0e8', prompt: 'Explain how cellular mitochondria produce ATP during aerobic respiration.' },
  { id: 'code', label: 'Code', color: '#6fa37f', prompt: 'Write a Python function that performs binary search on a sorted list.' },
  { id: 'fantasy', label: 'Fantasy', color: '#c788e6', prompt: 'Describe an ancient silver dragon awakening beneath a crystalline mountain.' },
  { id: 'math', label: 'Math', color: '#e6b85c', prompt: 'Prove that the square root of two is an irrational number.' },
  { id: 'history', label: 'History', color: '#d98a6f', prompt: 'Summarize the major causes of the fall of the Western Roman Empire.' },
  { id: 'chat', label: 'Chat', color: '#8ab8a8', prompt: 'Hey, how is your day going? What should we cook for dinner tonight?' },
  { id: 'music', label: 'Music', color: '#e87fa8', prompt: 'Explain how chord progressions create tension and resolution in jazz music.' },
  { id: 'medicine', label: 'Medicine', color: '#78c9c9', prompt: 'Describe how vaccines train the adaptive immune system to recognize pathogens.' },
  { id: 'finance', label: 'Finance', color: '#c4b872', prompt: 'Explain how compound interest and inflation affect long-term savings.' },
];

const CUSTOM_COLORS = ['#ff9f68', '#7dd3fc', '#a3e635', '#f472b6', '#facc15', '#c084fc'];

export function makeCustomTopic(label, index = 0) {
  const clean = String(label || '').trim().slice(0, 32);
  if (!clean) return null;
  const id = 'custom-' + clean.toLowerCase().replace(/[^a-z0-9]+/g, '-') + '-' + index;
  return {
    id,
    label: clean,
    color: CUSTOM_COLORS[index % CUSTOM_COLORS.length],
    prompt: `Give a clear, focused explanation of ${clean}.`,
    custom: true,
  };
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function normalize(v) {
  const n = Math.sqrt(dot(v, v));
  if (n < 1e-12) return v.slice();
  return v.map((x) => x / n);
}

function matVec(mat, dim, v) {
  const out = new Array(dim).fill(0);
  for (let r = 0; r < dim; r++) {
    let s = 0;
    const rowOff = r * dim;
    for (let c = 0; c < dim; c++) s += mat[rowOff + c] * v[c];
    out[r] = s;
  }
  return out;
}

export function fitPca3d(samples) {
  if (!Array.isArray(samples) || samples.length < 3) return null;
  const dim = samples[0]?.length || 0;
  if (dim < 3) return null;

  const mean = new Array(dim).fill(0);
  for (const s of samples) {
    for (let i = 0; i < dim; i++) mean[i] += Number(s[i]) || 0;
  }
  for (let i = 0; i < dim; i++) mean[i] /= samples.length;

  // Covariance matrix (dim x dim)
  const cov = new Float64Array(dim * dim);
  const centered = new Float64Array(dim);
  for (const s of samples) {
    for (let i = 0; i < dim; i++) centered[i] = (Number(s[i]) || 0) - mean[i];
    for (let r = 0; r < dim; r++) {
      const cr = centered[r];
      const off = r * dim;
      for (let c = r; c < dim; c++) cov[off + c] += cr * centered[c];
    }
  }
  const invN = 1 / samples.length;
  for (let r = 0; r < dim; r++) {
    for (let c = r; c < dim; c++) {
      const val = cov[r * dim + c] * invN;
      cov[r * dim + c] = val;
      cov[c * dim + r] = val;
    }
  }

  // Extract top 3 eigenvectors via power iteration + Hotelling deflation
  const components = [];
  for (let k = 0; k < 3; k++) {
    let v = new Array(dim);
    for (let i = 0; i < dim; i++) v[i] = Math.sin((i + 1) * (k + 1) * 1.37) + 0.1;
    v = normalize(v);
    for (let iter = 0; iter < 60; iter++) {
      let next = matVec(cov, dim, v);
      for (const prev of components) {
        const proj = dot(next, prev);
        for (let i = 0; i < dim; i++) next[i] -= proj * prev[i];
      }
      const norm = Math.sqrt(dot(next, next));
      if (norm < 1e-12) break;
      v = next.map((x) => x / norm);
    }
    const mv = matVec(cov, dim, v);
    const eigenvalue = Math.max(0, dot(v, mv));
    components.push(v);
    for (let r = 0; r < dim; r++) {
      const off = r * dim;
      const vr = eigenvalue * v[r];
      for (let c = 0; c < dim; c++) cov[off + c] -= vr * v[c];
    }
  }

  return { dim, mean, components };
}

export function projectPca3d(pca, vec) {
  if (!pca || !Array.isArray(vec) || vec.length < pca.dim) {
    return [Number(vec?.[0]) || 0, Number(vec?.[1]) || 0, Number(vec?.[2]) || 0];
  }
  const out = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const comp = pca.components[k];
    let s = 0;
    for (let i = 0; i < pca.dim; i++) s += ((Number(vec[i]) || 0) - pca.mean[i]) * comp[i];
    out[k] = s;
  }
  return out;
}

function meanVector(vectors) {
  if (!vectors?.length) return null;
  const dim = vectors[0].length;
  const out = new Array(dim).fill(0);
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) out[i] += Number(v[i]) || 0;
  }
  for (let i = 0; i < dim; i++) out[i] /= vectors.length;
  return out;
}

export function cosineDistance(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  const denom = Math.sqrt(aa) * Math.sqrt(bb);
  if (denom < 1e-12) return 0;
  return Math.max(0, Math.min(2, 1 - ab / denom));
}

export function l2Distance(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

// Measures pure directional separation (mean pairwise cosine distance between topic centroids) at each layer.
export function computeTopicSeparationByLayer(bucketsByLayer) {
  const result = new Map();
  for (const [layer, topicMap] of bucketsByLayer.entries()) {
    const centroids = [];
    for (const vecs of topicMap.values()) {
      const m = meanVector(vecs);
      if (m) centroids.push(m);
    }
    if (centroids.length < 2) continue;
    let sum = 0;
    let pairs = 0;
    for (let i = 0; i < centroids.length; i++) {
      for (let j = i + 1; j < centroids.length; j++) {
        sum += cosineDistance(centroids[i], centroids[j]);
        pairs++;
      }
    }
    if (pairs > 0) result.set(layer, sum / pairs);
  }
  return result;
}

// Measures per-layer divergence between two prompt sets (Prompt A vs Prompt B).
export function computeContrastDivergence(byLayerA, byLayerB) {
  const byLayer = new Map();
  let peakLayer = -1;
  let peakCosine = -1;
  for (const [layer, vecsA] of byLayerA.entries()) {
    const vecsB = byLayerB.get(layer);
    if (!vecsA?.length || !vecsB?.length) continue;
    const mA = meanVector(vecsA);
    const mB = meanVector(vecsB);
    const cos = cosineDistance(mA, mB);
    const l2 = l2Distance(mA, mB);
    byLayer.set(layer, { cosineDist: cos, l2Dist: l2, meanA: mA, meanB: mB });
    if (cos > peakCosine) {
      peakCosine = cos;
      peakLayer = layer;
    }
  }
  return { byLayer, peakLayer, peakCosine: peakCosine < 0 ? 0 : peakCosine };
}
