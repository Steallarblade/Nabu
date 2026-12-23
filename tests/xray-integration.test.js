import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { consumeSseStream, notAvailable, sanitizeXrayEvent, streamHttpStatus } from '../src/core/xrayEvents.js';
import { XraySession } from '../src/core/xrayRuntime.js';
import { computeContrastDivergence, computeTopicSeparationByLayer, fitPca3d, makeCustomTopic, projectPca3d, TOPIC_ANCHORS } from '../src/core/pca.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const fixturePath = path.join(here, 'fixtures', 'events-sample.utf8.txt');

async function replayRecording() {
  const recording = await fs.readFile(fixturePath);
  const frames = [];
  const server = createServer((_request, response) => {
    response.writeHead(200, { 'Content-Type': 'text/event-stream' });
    response.write(Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), recording.subarray(0, 173)]));
    response.write(recording.subarray(173));
    response.write('data: {"type":"token","seq":999,"token_idx":130,"prompt":"private prompt","api_key":"private key","future_field":"ignored"}\n\n');
    response.end();
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const response = await fetch(`http://127.0.0.1:${server.address().port}/xray/events`);
    assert.equal(response.status, 200);
    await consumeSseStream(response.body, (row) => frames.push(row));
  } finally { await new Promise((resolve) => server.close(resolve)); }
  return frames;
}

test('real recording replays over local SSE; BOM and unknown fields are handled', async () => {
  const frames = await replayRecording();
  const safe = frames.map((row) => sanitizeXrayEvent(row));
  assert.equal(safe[0].type, 'capabilities');
  assert.equal(safe.filter((row) => row.type === 'token').length, 130);
  assert.equal(safe.at(-1).token_idx, 130);
  assert.ok(safe.every((row) => !('prompt' in row) && !('api_key' in row) && !('future_field' in row) && !('token_id' in row)));
  const incomplete = sanitizeXrayEvent({ type: 'token', prompt: 'private' });
  assert.equal(incomplete.token_idx, null);
  assert.equal(notAvailable(incomplete.token_idx), 'not available');
});

test('stream HTTP auth/conflict/unavailable states are distinct', () => {
  assert.equal(streamHttpStatus(401).state, 'auth-error');
  assert.equal(streamHttpStatus(409).state, 'stream-conflict');
  assert.equal(streamHttpStatus(503).state, 'stream-unavailable');
  assert.notEqual(streamHttpStatus(401).message, streamHttpStatus(409).message);
  assert.notEqual(streamHttpStatus(409).message, streamHttpStatus(503).message);
});

test('server launch keeps key and test prompt out of status/log/event payloads', async (t) => {
  for (const status of [401, 409, 503]) {
    const dir = await fs.mkdtemp(path.join(here, '.tmp-xray-session-'));
    t.after(() => fs.rm(dir, { recursive: true, force: true }));
    const modelPath = path.join(dir, 'model.gguf');
    const serverPath = path.join(dir, 'llama-server.exe');
    await fs.writeFile(modelPath, 'fixture');
    await fs.writeFile(serverPath, 'fixture');

    const { EventEmitter } = await import('node:events');
    const { PassThrough } = await import('node:stream');
    const child = new EventEmitter();
    child.pid = 12345;
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.kill = () => { child.emit('close', 0, null); return true; };
    const statuses = [];
    const events = [];
    let launchOptions;
    const session = new XraySession({
      userDataPath: dir, guardianEnabled: false, freePort: async () => 32123,
      randomBytes: () => Buffer.alloc(32, 0x41), randomUUID: () => '00000000-0000-4000-8000-000000000001',
      sleep: async (_ms, signal) => { if (signal?.aborted) return; await new Promise((resolve) => setTimeout(resolve, 5)); },
      spawnImpl: (_exe, args, options) => { launchOptions = { args, options }; queueMicrotask(() => child.emit('spawn')); return child; },
      killTree: async () => { child.exitCode = 0; child.emit('close', 0, null); return { ok: true }; },
      fetchImpl: async (url) => {
        if (url.endsWith('/health')) return { status: 200, ok: true, body: null };
        return { status, ok: false, body: null };
      },
      onStatus: (row) => statuses.push(row), onEvent: (row) => events.push(row),
    });
    t.after(async () => { await session.stop(); child.stdout.destroy(); child.stderr.destroy(); });
    const started = await session.start({ modelPath, serverPath, contextSize: 2048, gpuLayers: 10 });
    assert.equal(started.ok, true);
    assert.equal(launchOptions.options.shell, false);
    assert.equal(launchOptions.options.windowsHide, true);
    assert.equal(launchOptions.options.env.XRAY_EVENTS, '1');
    assert.equal(launchOptions.options.env.XRAY_EVENTS_TOKEN_IDS, undefined);
    const key = (await fs.readFile(session.keyFile, 'utf8')).trim();
    child.stderr.write(`Authorization: Bearer ${key}\nReply with a brief greeting.\n`);
    const expectedState = streamHttpStatus(status).state;
    for (let tries = 0; tries < 50 && !statuses.some((row) => row.state === expectedState); tries++) await new Promise((resolve) => setTimeout(resolve, 10));
    assert.ok(statuses.some((row) => row.state === expectedState));
    const serialized = JSON.stringify({ statuses, events });
    assert.equal(serialized.includes(key), false);
    assert.equal(serialized.includes('Reply with a brief greeting.'), false);
    const logLines = statuses.flatMap((row) => row.logs || []);
    assert.ok(logLines.some((line) => line.includes('[REDACTED]')));
    assert.ok(logLines.some((line) => line.includes('[TEST PROMPT REDACTED]')));
    assert.deepEqual(events, []);
    await session.stop();
    assert.equal(await fs.stat(path.join(dir, 'xray-session-00000000-0000-4000-8000-000000000001.key')).then(() => true, () => false), false);
  }
});

test('guardian kills the launched child tree and removes its per-launch key file on parent exit', async (t) => {
  if (process.platform !== 'win32') { t.skip('Windows process-tree cleanup is specific to the target app platform.'); return; }
  const dir = await fs.mkdtemp(path.join(here, '.tmp-xray-guardian-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const keyFile = path.join(dir, 'xray-session-00000000-0000-4000-8000-000000000001.key');
  await fs.writeFile(keyFile, 'secret');
  const target = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore', windowsHide: true, shell: false });
  await once(target, 'spawn');
  const guardianPath = path.resolve(here, '../src/core/xrayGuardian.js');
  const guardian = spawn(process.execPath, [guardianPath], { stdio: ['pipe', 'ignore', 'ignore'], windowsHide: true, shell: false });
  await once(guardian, 'spawn');
  guardian.stdin.write(JSON.stringify({ pid: target.pid, keyFile }) + '\n');
  guardian.stdin.end();
  let timeout;
  const exit = await Promise.race([once(target, 'close'), new Promise((_, reject) => { timeout = setTimeout(() => reject(new Error('Guardian did not stop child within 15 seconds.')), 15000); timeout.unref(); })]);
  clearTimeout(timeout);
  assert.ok(exit);
  await once(guardian, 'close');
  await assert.rejects(fs.stat(keyFile), { code: 'ENOENT' });
});

test('sanitizeXrayEvent preserves A1/A2 layer, vec_sample, matmul, prefill_progress, and capabilities fields while stripping secrets', () => {
  const cap = sanitizeXrayEvent({ type: 'capabilities', token_ids_enabled: false, capture: 'full', lens_enabled: true, matmul_enabled: false, attn_residual_enabled: false, attn_weights_enabled: false, api_key: 'secret' });
  assert.deepEqual(cap, { type: 'capabilities', token_ids_enabled: false, capture: 'full', matmul_enabled: false, attn_residual_enabled: false, attn_weights_enabled: false, lens_enabled: true });

  const rs = sanitizeXrayEvent({
    type: 'run_start', seq: 1, ts_ms: 100, run_id: 7, slot: 0, prompt_tokens: 512,
    capture: 'light', probed: true, n_layers: 64, hidden_size: 5120,
    capabilities: [{ name: 'l_out', available: true }, { name: 'moe_route', available: false, reason: 'dense model', secret: 'nope' }],
    prompt: 'private',
  });
  assert.equal(rs.capture, 'light');
  assert.equal(rs.n_layers, 64);
  assert.equal(rs.hidden_size, 5120);
  assert.equal(rs.capabilities.length, 2);
  assert.equal(rs.capabilities[1].reason, 'dense model');
  assert.equal('prompt' in rs, false);
  assert.equal('secret' in rs.capabilities[1], false);

  const ph = sanitizeXrayEvent({ type: 'phase', seq: 2, ts_ms: 120, run_id: 7, slot: 0, phase: 'decode', cached_tokens: 400, prompt_tokens_processed: 112 });
  assert.equal(ph.cached_tokens, 400);
  assert.equal(ph.prompt_tokens_processed, 112);

  const pp = sanitizeXrayEvent({ type: 'prefill_progress', seq: 3, ts_ms: 110, run_id: 7, slot: 0, processed: 256, total: 512 });
  assert.equal(pp.processed, 256);
  assert.equal(pp.total, 512);

  const lay = sanitizeXrayEvent({ type: 'layer', seq: 4, ts_ms: 130, run_id: 7, slot: 0, token_idx: 2, layer: 0, node: 'l_out', norm: 15.1, mean: 0.002, std: 0.21, max_abs: 14.8, ms: 0.4, prompt: 'hidden' });
  assert.equal(lay.layer, 0);
  assert.equal(lay.node, 'l_out');
  assert.equal(lay.norm, 15.1);
  assert.equal('prompt' in lay, false);

  const vec = sanitizeXrayEvent({ type: 'vec_sample', seq: 5, ts_ms: 131, run_id: 7, slot: 0, token_idx: 2, layer: 0, node: 'attn_residual', values: [0.1, 0.2, 0.3] });
  assert.deepEqual(vec.values, [0.1, 0.2, 0.3]);
  assert.equal(vec.node, 'attn_residual');

  const mm = sanitizeXrayEvent({ type: 'matmul', seq: 6, ts_ms: 132, run_id: 7, slot: 0, token_idx: 2, layer: 0, tensor: 'blk.0.ffn_down.weight', node: 'ffn_out-0' });
  assert.equal(mm.tensor, 'blk.0.ffn_down.weight');
  assert.equal(mm.node, 'ffn_out-0');

  const lens = sanitizeXrayEvent({
    type: 'lens', seq: 7, ts_ms: 133, run_id: 7, slot: 0, token_idx: 2, layer: 63,
    top: [{ token: ' Paris', id: 1234, p: 0.88, secret: 'drop' }],
  });
  assert.equal(lens.layer, 63);
  assert.equal(lens.top.length, 1);
  assert.equal(lens.top[0].token, ' Paris');
  assert.equal('secret' in lens.top[0], false);
});

test('XraySession passes XRAY_CAPTURE mode to llama-server env', async (t) => {
  const dir = await fs.mkdtemp(path.join(here, '.tmp-xray-capture-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const modelPath = path.join(dir, 'model.gguf');
  const serverPath = path.join(dir, 'llama-server.exe');
  await fs.writeFile(modelPath, 'fixture');
  await fs.writeFile(serverPath, 'fixture');

  const { EventEmitter } = await import('node:events');
  const { PassThrough } = await import('node:stream');
  const child = new EventEmitter();
  child.pid = 54321;
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  child.kill = () => { child.emit('close', 0, null); return true; };
  let capturedEnv;
  const session = new XraySession({
    userDataPath: dir, guardianEnabled: false, freePort: async () => 32124,
    spawnImpl: (_exe, _args, options) => { capturedEnv = options.env; queueMicrotask(() => child.emit('spawn')); return child; },
    killTree: async () => { child.exitCode = 0; child.emit('close', 0, null); return { ok: true }; },
    fetchImpl: async (url) => (url.endsWith('/health') ? { status: 200, ok: true, body: null } : { status: 503, ok: false, body: null }),
  });
  t.after(async () => { await session.stop(); child.stdout.destroy(); child.stderr.destroy(); });
  const started = await session.start({ modelPath, serverPath, contextSize: 2048, gpuLayers: 10, captureMode: 'full' });
  assert.equal(started.ok, true);
  assert.equal(capturedEnv.XRAY_CAPTURE, 'full');
  await session.stop();
});

test('fitPca3d separates distinct 64-dim clusters into 3D coordinates', () => {
  assert.equal(TOPIC_ANCHORS.length, 9);
  const custom = makeCustomTopic('Cooking', 0);
  assert.equal(custom.label, 'Cooking');
  assert.equal(custom.custom, true);
  const samples = [];
  for (let i = 0; i < 6; i++) {
    const a = new Array(64).fill(0); a[0] = 10 + i * 0.1; a[1] = 1 + i * 0.05;
    const b = new Array(64).fill(0); b[0] = -10 + i * 0.1; b[1] = 2 + i * 0.05;
    const c = new Array(64).fill(0); c[2] = 8 + i * 0.1; c[3] = -3 + i * 0.05;
    samples.push(a, b, c);
  }
  const pca = fitPca3d(samples);
  assert.ok(pca);
  assert.equal(pca.components.length, 3);
  const pa = projectPca3d(pca, samples[0]);
  const pb = projectPca3d(pca, samples[1]);
  const dist = Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
  assert.ok(dist > 15, `expected clusters to remain well separated in 3D, got ${dist}`);

  // Per-layer topic separation (cosine distance) and contrast divergence
  const byLayer = new Map([
    [0, new Map([['a', [[1, 0, 0]]], ['b', [[1, 0.05, 0]]]])],
    [30, new Map([['a', [[1, 0, 0]]], ['b', [[-1, 0, 0]]]])],
  ]);
  const sep = computeTopicSeparationByLayer(byLayer);
  assert.ok(sep.get(30) > sep.get(0) + 1.5);

  const div = computeContrastDivergence(
    new Map([[0, [[1, 0, 0]]], [24, [[1, 0, 0]]]]),
    new Map([[0, [[1, 0.1, 0]]], [24, [[0, 1, 0]]]])
  );
  assert.equal(div.peakLayer, 24);
  assert.ok(div.peakCosine > 0.99);
});

test('XraySession sendPrompt supports autoTokens (-1) and cancelPrompt', async (t) => {
  const dir = await fs.mkdtemp(path.join(here, '.tmp-xray-prompt-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const modelPath = path.join(dir, 'model.gguf');
  const serverPath = path.join(dir, 'llama-server.exe');
  await fs.writeFile(modelPath, 'fixture');
  await fs.writeFile(serverPath, 'fixture');

  const { EventEmitter } = await import('node:events');
  const { PassThrough } = await import('node:stream');
  const child = new EventEmitter();
  child.pid = 54322;
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  child.kill = () => { child.emit('close', 0, null); return true; };

  let lastBody = null;
  let stallNext = false;
  const session = new XraySession({
    userDataPath: dir, guardianEnabled: false, freePort: async () => 32125,
    spawnImpl: () => { queueMicrotask(() => child.emit('spawn')); return child; },
    killTree: async () => { child.exitCode = 0; child.emit('close', 0, null); return { ok: true }; },
    fetchImpl: async (url, opts) => {
      if (url.endsWith('/health')) return { status: 200, ok: true, body: null };
      if (url.endsWith('/v1/chat/completions')) {
        lastBody = JSON.parse(opts.body);
        if (stallNext) {
          return await new Promise((_resolve, reject) => {
            opts.signal.addEventListener('abort', () => reject(new Error('aborted')));
          });
        }
        return {
          status: 200, ok: true, body: true,
          text: async () => JSON.stringify({ choices: [{ message: { reasoning_content: 'step 1 think', content: 'hello world' } }] }),
        };
      }
      return { status: 503, ok: false, body: null };
    },
  });
  t.after(async () => { await session.stop(); child.stdout.destroy(); child.stderr.destroy(); });
  await session.start({ modelPath, serverPath, contextSize: 2048, gpuLayers: 10 });

  const autoRes = await session.sendPrompt('finish thought', { maxTokens: 96, autoTokens: true, thinkingEnabled: false });
  assert.equal(autoRes.ok, true);
  assert.equal(autoRes.responseText, 'hello world');
  assert.equal(autoRes.thinkingText, 'step 1 think');
  assert.equal('max_tokens' in lastBody, false);
  assert.equal(lastBody.chat_template_kwargs.enable_thinking, false);

  stallNext = true;
  const pending = session.sendPrompt('slow prompt', { autoTokens: true });
  await new Promise((r) => setTimeout(r, 15));
  const cancelRes = session.cancelPrompt();
  assert.equal(cancelRes.cancelled, true);
  const cancelled = await pending;
  assert.equal(cancelled.ok, false);
  assert.equal(cancelled.cancelled, true);
  await session.stop();
});
