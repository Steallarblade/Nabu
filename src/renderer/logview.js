// Operations tab: a terminal-style live log, one block per generated token.
// Each block carries the token + its probability, the top-5 candidates, the
// expert-selection lines, attention entropy, KV-cache utilization and per-token
// latency, plus tool-call / special-token lines when they happen.
// Left rule colour: green = normal, yellow = high attention entropy,
// red = low probability / uncertain. Source tags drive the labels.
import { num, pct } from '../core/util.js';

const MAX_BLOCKS = 420;
const MONO = 'IBM Plex Mono, JetBrains Mono, Cascadia Code, Consolas, monospace';

// `rows` is a rolling view of the log for text mode (the same blocks as DOM).
export function mountLogView(el, onRows, opts = {}) {
  const state = { max: Number(opts.max) || MAX_BLOCKS, rows: [], nodes: [], scrollLock: false };
  const rows = {
    push(row) {
      if (!row) return row;
      state.rows.push(row);
      const flag = row.tokenFlag === 'low' ? 'bad' : row.entropyFlag === 'high' ? 'warn' : 'norm';
      const node = document.createElement('div');
      node.className = 'l ' + flag;
      const top5 = (row.top5 || []).map((t) => `${String(t.token).replace(/\s+/g, '␣')} ${pct(t.prob, 3)}`);
      const label = String(row.text ?? '').replace(/\s+/g, '␣') || '∅';
      const src = String(row.source || 'estimated');
      const lines = [];
      lines.push(`[${String(row.n).padStart(4, ' ')}] "${label}"  p=${pct(row.prob, 3)}${row.probSource ? ` (${row.probSource})` : ''}${row.latencyMs ? `  ${Math.round(row.latencyMs)}ms` : ''}`);
      if (top5.length) lines.push(`  top5  ${top5.join('  ')}`);
      for (const [layer, experts] of Object.entries(row.expertsByLayer || {})) {
        const list = (Array.isArray(experts) ? experts : []).map((e) => String(e)).join(', ');
        lines.push(`  Layer ${String(layer).padStart(2, '0')}: experts [${list}] activated`);
      }
      const expertLines = Object.entries(row.expertsByLayer || {});
      if (!expertLines.length) {
        // Dense model: no routing to show, so report mean activation per layer.
        // Full 48-line dumps would bury the log, so we sample to 8 layers.
        const mags = row.layerMagnitudes || [];
        const idx = [];
        for (let l = 0; l < mags.length; l++) if (l % Math.max(1, Math.ceil(mags.length / 8)) === 0) idx.push(l);
        for (const l of idx) lines.push(`  Layer ${String(l).padStart(2, '0')}: mean activation ${pct(mags[l], 1)}`);
        if (idx.length) lines.push(`  ${idx.length} of ${mags.length} layers shown`);
      } else for (const [layer, experts] of expertLines) {
        const list = (Array.isArray(experts) ? experts : []).map((e) => String(e)).join(', ');
        lines.push(`  Layer ${String(layer).padStart(2, '0')}: experts [${list}] activated`);
      }
      if (row.attentionEntropy != null || row.kv || row.latencyMs) {
        const bits = [];
        if (row.attentionEntropy != null) bits.push(`attention entropy ${pct(row.attentionEntropy, 2)}`);
        if (row.kv) {
          const frac = row.kv.fraction == null ? '—' : pct(row.kv.fraction, 0);
          bits.push(`kv ${num(row.kv.used)} / ${num(row.kv.max)} tokens (${frac})`);
        }
        if (row.latencyMs) bits.push(`${Math.round(row.latencyMs)}ms`);
        if (bits.length) lines.push(`  ${bits.join('  ')}`);
      }
      if (row.toolCall) lines.push(`  tool call  ${String(row.toolCall)}`);
      if (row.special) lines.push(`  special token`);
      lines.push(`  ${src}${row.source === 'estimated' ? ' (est)' : ''}`);
      node.textContent = lines.join('\n') + '\n';
      el.appendChild(node);
      state.nodes.push(node);
      while (state.nodes.length > state.max) { const old = state.nodes.shift(); if (old) el.removeChild(old); }
      if (onRows) onRows(state.rows);
      return row;
    },
    get rows() { return state.rows; },
    clear() { state.rows = []; state.nodes = []; el.replaceChildren(); },
  };
  return rows;
}
export default mountLogView;
