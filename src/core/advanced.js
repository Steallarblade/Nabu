// Advanced mode: ground truth. Only a specific llama.cpp build gives us real
// per-layer activation and expert-routing data — the one run with `--verbose`
// (or built with the llama_context debug hooks), where the server prints one line
// per layer per token on stderr. Every other engine in this app reports estimates
// (see estimate.js); this module is the single place that can produce truth.
//
// How to use it: point the app at your llama-server binary and command line in
// `advanced.json` next to the project root (see README), or set LLAMA_SERVER_BIN.
// The app spawns it, tails its stderr, and switches the rows it can to
// `ground-truth`. Anything it cannot parse stays `estimated`.
import { existsSync, readFileSync } from 'node:fs';
import { hash01 } from './util.js';
import { spawnSafe } from './actions.js';

const PATTERNS = [
  // "L07: experts=[12, 45, 89, 203, 156, 7, 331, 198]" style per-layer routing lines.
  { name: 'routing', re: /(?:^|\s)L\s*(\d{1,3})\s*[:=]\s*experts?[\s:=\[]+([0-9,\s]+)/i, layer: 1, list: 2 },
  // "layer 7 act=0.62" style activation lines.
  { name: 'activation', re: /(?:^|\s)(?:L|layer)\s*(\d{1,3})\s*[:=]\s*(?:act|activation|mag)\s*[=:]?\s*([0-9.]+)/i, layer: 1, value: 2 },
  // "tok=hello p=0.83 ent=1.24" style per-token summary lines.
  { name: 'token', re: /(?:^|\s)tok[=\s]+(\S+)\s+p\s*=\s*([0-9.]+)/i, token: 1, prob: 2 },
  { name: 'attention', re: /(?:^|\s)(?:attn|attention)[=\s]+entrop\w*\s*=\s*([0-9.]+)/i, entropy: 1 },
  { name: 'kv', re: /(?:^|\s)(kv|cache)[=\s]+(\d+)\s*\/\s*(\d+)/i, used: 2, max: 3 },
];

function findBinary(cfg) {
  const candidates = [cfg?.bin, process.env.LLAMA_SERVER_BIN, cfg?.bin];
  for (const c of candidates) {
    if (!c) continue;
    if (existsSync(c)) return c;
  }
  return null;
}

function loadConfig(root) {
  for (const p of [`${root}/advanced.json`, `${root}/advanced.local.json`]) {
    try { if (existsSync(p)) return { path: p, data: JSON.parse(readFileSync(p, 'utf8')) }; } catch { /* ignore */ }
  }
  return null;
}

class AdvancedMonitor {
  constructor(root, emit = () => {}, onTrigger = null) {
    this.root = root; this.emit = emit; this.onTrigger = onTrigger; this.cfg = loadConfig(root);
    this.bin = findBinary(this.cfg?.data);
    this.proc = null; this.running = false; this.buffer = '';
    this.status = { available: false, reason: null, parsed: { routing: 0, activation: 0, token: 0, attention: 0, kv: 0 } };
    if (!this.bin) this.status.reason = this.cfg ? `configured binary not found: ${this.cfg.data?.bin}` : 'no advanced.json and no LLAMA_SERVER_BIN';
    else this.status.available = true;
  }
  start() {
    if (!this.status.available) return { ok: false, reason: this.status.reason };
    const args = [...(this.cfg?.data?.args || ['--verbose'])];
    try {
      this.proc = spawnSafe(this.bin, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, shell: false, onTrigger: this.onTrigger, caller: 'advanced.start' });
    } catch (err) { return { ok: false, reason: String(err.message) }; }
    this.running = true;
    this.status.available = true;
    const onData = (chunk) => {
      this.buffer += String(chunk);
      let i;
      while ((i = this.buffer.indexOf('\n')) >= 0) {
        const line = this.buffer.slice(0, i).trim();
        this.buffer = this.buffer.slice(i + 1);
        if (line) this.consume(line);
      }
    };
    this.proc.stderr.on('data', onData);
    this.proc.stdout.on('data', onData);
    this.proc.on('exit', (code) => { this.running = false; this.emit({ type: 'advanced-exit', code }); });
    return { ok: true, bin: this.bin, args };
  }
  consume(line) {
    for (const p of PATTERNS) {
      const m = p.re.exec(line);
      if (!m) continue;
      const out = { type: `gt-${p.name}`, line, source: 'ground-truth' };
      if (p.name === 'routing') {
        out.layer = Number(m[p.layer]);
        out.experts = String(m[p.list]).split(/[,\s]+/).filter((x) => /^\d+$/.test(x)).map(Number);
      } else if (p.name === 'activation') { out.layer = Number(m[p.layer]); out.magnitude = Number(m[p.value]); }
      else if (p.name === 'token') { out.token = m[p.token]; out.prob = Number(m[p.prob]); }
      else if (p.name === 'attention') out.entropy = Number(m[p.entropy]);
      else if (p.name === 'kv') { out.used = Number(m[p.used]); out.max = Number(m[p.max]); }
      this.status.parsed[p.name]++;
      this.emit(out);
      return;
    }
  }
  stop() { if (this.proc && !this.proc.killed) { try { this.proc.kill(); } catch { /* ignore */ } } this.running = false; }
}

export { AdvancedMonitor, loadConfig, PATTERNS, hash01 };
