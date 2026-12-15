// Built-in simulation engine. It is a real engine from the UI's point of view (same
// adapter interface, real token stream, real logprob math from a real softmax), it
// just runs inside this app. Two reasons it exists:
//   1. Nothing is running -> the app can still show a live "brain" instead of a blank screen.
//   2. It is the reference data set for the estimation heuristics (the architecture is known
//      exactly, so estimated-vs-true can be compared).
// Everything the simulation infers is labelled `simulated` in the UI.
import { ARCHS } from './arch.js';
import { hash01, clamp, normalize } from './util.js';

// Small, hand-kept vocabulary so the softmax (and therefore the logprob numbers in
// the operations log) is genuine arithmetic rather than invented percentages.
const VOCAB = ['the', ' a', ' and', ' of', ' to', ' in', ' is', ' that', ' for', ' with',
  ' model', ' layer', ' token', ' attention', ' expert', ' router', ' hidden', ' quant',
  ' system', ' user', ' you', ' I', ' it', ' was', ' on', ' are', ' as', ' what', ' think',
  ' answer', ' compute', ' memory', ' cache', ' score', ' weights', ' sampling', ' entropy',
  ' temperature', ' top', ' logit', ' newline', '.', ',', '!', '?', '\n', ' ', ' the'];

const PROMPTS = [
  'Explain what happens inside a mixture-of-experts layer when a token is routed.',
  'Summarise the difference between attention entropy and logits in one short paragraph.',
  'List three reasons a local model run would stall between tokens.',
  'Write a short, plain answer about how a KV cache grows during generation.',
];

const SIM_ARCH_KEY = 'qwen3_moe';

// Deterministic RNG stream seeded by the running token text: reproducible runs,
// so the visual pattern is stable enough to eyeball and screenshot.
function randFrom(seed, salt) {
  let h = hash01(`${seed}#${salt}`) + hash01(`${salt}#${seed}`) * 0.5;
  return h - Math.floor(h);
}

class SimAdapter {
  constructor(opts = {}) {
    this.id = 'sim'; this.kind = 'sim'; this.label = 'Built-in simulation';
    this.port = null; this.baseUrl = null; this.pid = process.pid;
    this.modelName = opts.model || 'Qwen3-30B-A3B (simulated)';
    this.capabilities = { counters: true, logprobs: true, vram: true, params: true };
    this.params = { temperature: 0.7, topP: 0.9, topK: 40 };
    this.arch = { ...ARCHS[SIM_ARCH_KEY], key: SIM_ARCH_KEY, label: ARCHS[SIM_ARCH_KEY].label, source: 'kb', simulated: true };
    this.targetTps = opts.targetTps || 22;
    this.state = { tokens: 0, startedAt: Date.now(), lastAt: Date.now(), promptIndex: 0, promptChars: 0 };
    this.counts = [];
  }
  async models() {
    return [{ name: this.modelName, size: 19.4e9, vram: 19.4e9, quant: 'IQ3_XXS (simulated)', family: 'qwen3moe', params: '30B (A3B)', running: true, simulated: true }];
  }
  async counters() {
    const s = this.state;
    const elapsed = (Date.now() - s.startedAt) / 1000;
    const tps = elapsed > 0 ? s.tokens / elapsed : 0;
    return { tokensTotal: s.tokens, tokPerSec: tps, ctxUsed: Math.min(32768, 64 + s.tokens * 2), ctxMax: 32768, busySeconds: elapsed, prompts: s.promptIndex + 1 };
  }
  async ping() { return { ok: true, simulated: true }; }
  // One simulated generation run: yields token events with real logprob math.
  async* generate(prompt, opts = {}) {
    const p = prompt || PROMPTS[this.state.promptIndex % PROMPTS.length];
    // Simulated prompt tokens (4 chars/token is the usual rough rule).
    this.state.promptChars = Math.max(1, Math.round(p.length / 4));
    const seedText = p;
    let last = Date.now();
    // A tiny Markov-ish chain: context makes the token sequence look like sentences.
    const context = [seedText.split(' ')[0].toLowerCase()];
    const temp = Number(this.params.temperature) || 0.7;
    const topK = Math.min(this.params.topK, VOCAB.length);
    const totalTarget = 40 + Math.floor(randFrom(seedText, 'len') * 60);
    for (let step = 0; step < totalTarget; step++) {
      const logits = VOCAB.map((tok, i) => {
        const affinity = randFrom(`${context[context.length - 1]}|${tok}`, step) * 2.2;
        const bias = (tok.length > 3 ? 0.6 : 0.2) + (i < 40 ? 0.3 : 0);
        return (affinity + bias + randFrom(`${seedText}|${step}|${tok}`, 7)) / temp;
      });
      const mx = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(l - mx));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      let probs = exps.map((e) => e / sum);
      let ranked = probs.map((p2, i) => ({ token: VOCAB[i], prob: p2, i })).sort((a, b) => b.prob - a.prob).slice(0, topK);
      let pick = ranked[0];
      if (randFrom(seedText, step * 3 + 1) > 0.55) pick = ranked[1 + Math.floor(randFrom(step, seedText) * Math.min(5, ranked.length - 1))];
      const top5 = ranked.slice(0, 5);
      const now = Date.now();
      const jitter = (0.6 + randFrom(step, 'ms') * 1.4) * (1000 / this.targetTps);
      const wait = Math.max(0, last + jitter - now);
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      last = Date.now();
      this.state.tokens++;
      context.push(pick.token.trim().toLowerCase());
      const special = pick.token === '\n' || pick.token === ' ' || pick.token === '.' || pick.token === '?';
      yield { text: pick.token, top: top5.map((c) => ({ token: c.token, prob: c.prob })), prob: pick.prob, finish: '', source: 'simulated', latencyMs: jitter, special, index: this.state.tokens, simulated: true };
      void opts; void step;
    }
    this.state.promptIndex++;
    yield { text: '', top: [], prob: null, finish: 'stop', source: 'simulated', latencyMs: 0, index: this.state.tokens };
  }
}

export { SimAdapter, PROMPTS, SIM_ARCH_KEY };
export default SimAdapter;
