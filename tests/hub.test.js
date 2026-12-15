import test from 'node:test';
import assert from 'node:assert/strict';
import { Hub, evaluateSelfTest } from '../src/core/hub.js';

test('records request flow and exact API usage without retaining prompt or generated text', async () => {
  const hub = new Hub();
  hub.emitStats = async () => {};
  hub.active = {
    model: 'fixture-model',
    adapter: {
      label: 'Fixture API',
      generate: async () => ({
        stream: (async function* () {
          yield { text: 'hello', prob: null, top: [] };
          yield { text: null, metrics: { promptTokens: 9, generatedTokens: 1, promptTps: 90, decodeTps: 20 }, finish: 'stop' };
        })(),
        event: (chunk) => chunk,
      }),
    },
  };
  const tokens = [];
  const flows = [];
  hub.on('token', (row) => tokens.push(row));
  hub.on('flow', (row) => flows.push(row));
  const result = await hub.runGeneration('test prompt');
  assert.equal(result.ok, true);
  assert.equal(result.metrics.promptTokens, 9);
  assert.equal(result.metrics.generatedTokens, 1);
  assert.equal(hub.sessionUsage.generatedTokens, 1);
  assert.equal(tokens.length, 0);
  assert.equal(JSON.stringify(flows).includes('test prompt'), false);
  assert.equal(flows.at(-1).state, 'done');
});

test('selecting an engine does not stop automatic scan or process-change polling', async () => {
  const hub = new Hub();
  hub.running = true;
  hub.engines = [{ id: 'llamacpp:71:53219', kind: 'llamacpp', label: 'llama.cpp', port: 53219, baseUrl: 'http://127.0.0.1:53219', pid: 71, settings: {}, endpoints: [] }];
  const scanTimer = setInterval(() => {}, 60_000);
  const processWatchTimer = setInterval(() => {}, 60_000);
  hub.timers.scan = scanTimer;
  hub.timers.processWatch = processWatchTimer;
  try {
    const result = await hub.connect('llamacpp:71:53219', 'manual');
    assert.equal(result.ok, true);
    assert.equal(hub.timers.scan, scanTimer);
    assert.equal(hub.timers.processWatch, processWatchTimer);
    assert.equal(hub.running, true);
  } finally {
    clearInterval(scanTimer);
    clearInterval(processWatchTimer);
  }
});

test('slot telemetry logs a completed request from observed slot counters', () => {
  const hub = new Hub();
  const requests = [];
  hub.on('request-flow', (row) => requests.push(row));
  hub.updateSlots([{ id: 0, id_task: 12, is_processing: true, n_prompt_tokens: 30, n_prompt_tokens_processed: 3, next_token: { n_decoded: 0 } }], 1000);
  hub.updateSlots([{ id: 0, id_task: 12, is_processing: true, n_prompt_tokens: 30, n_prompt_tokens_processed: 30, next_token: { n_decoded: 4 } }], 2000);
  hub.updateSlots([{ id: 0, id_task: 12, is_processing: false, n_prompt_tokens: 30, n_prompt_tokens_processed: 30, n_prompt_tokens_cache: 8, next_token: { n_decoded: 4 } }], 3000);
  const completed = requests.find((row) => row.type === 'completed');
  assert.equal(completed.promptTokens, 30);
  assert.equal(completed.generatedTokens, 4);
  assert.equal(completed.cacheTokens, 8);
  assert.equal(completed.durationMs, 2000);
  assert.equal(requests.find((row) => row.type === 'progress' && row.phase === 'prefill').progress, 0.1);
  assert.equal(requests.find((row) => row.type === 'progress' && row.phase === 'decode').decodeTps, 4);
  assert.equal(hub.flow.state, 'done');
  hub.updateSlots([{ id: 0, id_task: 12, is_processing: false }], 4000);
  assert.equal(hub.flow.state, 'done', 'completed summary remains after the slot returns idle');
});

test('slot request falls back to engine token counter delta when n_decoded is absent', () => {
  const hub = new Hub();
  const requests = [];
  hub.on('request-flow', (row) => requests.push(row));
  hub.updateSlots([{ id: 1, id_task: 41, is_processing: true, n_prompt_tokens: 8, n_prompt_tokens_processed: 0 }], 1000, 200);
  hub.updateSlots([{ id: 1, id_task: 41, is_processing: false, n_prompt_tokens: 8, n_prompt_tokens_processed: 8 }], 2000, 213);
  const completed = requests.find((row) => row.type === 'completed');
  assert.equal(completed.generatedTokens, 13);
  assert.equal(completed.generatedSource, 'exact, from counter');
});

test('slot speeds use polling deltas live and final speeds use request counter/time deltas', () => {
  const hub = new Hub();
  const baseline = { promptTokens: 100, generatedTokens: 200, promptSeconds: 10, decodeSeconds: 20 };
  hub.updateSlots([{ id: 3, id_task: 9, is_processing: true, n_prompt_tokens: 20, n_prompt_tokens_processed: 0, next_token: { n_decoded: 0 } }], 1000, 200, baseline, baseline);
  const live = hub.updateSlots([{ id: 3, id_task: 9, is_processing: true, n_prompt_tokens: 20, n_prompt_tokens_processed: 20, next_token: { n_decoded: 6 } }], 3000, 206, { promptTokens: 110, generatedTokens: 206, promptSeconds: 10.5, decodeSeconds: 20.5 }, baseline)[0];
  assert.equal(live.prefillTps, 10);
  assert.equal(live.decodeTps, 3);
  assert.equal(live.speedSource, 'live, from polling');
  const requests = [];
  hub.on('request-flow', (row) => requests.push(row));
  hub.updateSlots([{ id: 3, id_task: 9, is_processing: false, n_prompt_tokens: 20, n_prompt_tokens_processed: 20, next_token: { n_decoded: 6 } }], 4000, 210, { promptTokens: 110, generatedTokens: 210, promptSeconds: 10.5, decodeSeconds: 20.5 }, baseline);
  const final = requests.find((row) => row.type === 'completed');
  assert.equal(final.generatedTokens, 10);
  assert.equal(final.generatedSource, 'exact, from counter');
  assert.equal(final.prefillTps, 20);
  assert.equal(final.decodeTps, 20);
  assert.equal(final.speedSource, 'final');
});

test('Decode remains active through transient missing n_decoded and another slot prefill', () => {
  const hub = new Hub();
  hub.updateSlots([
    { id: 0, id_task: 10, is_processing: true, n_prompt_tokens: 20, n_prompt_tokens_processed: 20, next_token: { n_decoded: 4 } },
    { id: 1, id_task: 11, is_processing: true, n_prompt_tokens: 20, n_prompt_tokens_processed: 1, next_token: { n_decoded: 0 } },
  ], 1000);
  const output = hub.updateSlots([
    { id: 0, id_task: 10, is_processing: true, n_prompt_tokens: 20, n_prompt_tokens_processed: 20 },
    { id: 1, id_task: 11, is_processing: true, n_prompt_tokens: 20, n_prompt_tokens_processed: 5, next_token: { n_decoded: 0 } },
  ], 1250);
  assert.equal(output.find((slot) => slot.id === 0).phase, 'decode');
  assert.equal(hub.flow.state, 'decode');
});

test('slot telemetry reads array-form next_token and records only busy-slot field types', () => {
  const hub = new Hub();
  hub.selfTestRun = { id: 'fixture', requestStartedMs: 1000, baselineBusySlots: new Set(), polls: [], phases: [], lastPhase: 'idle', lastPollMs: 1000, pollIntervalMs: 0 };
  const raw = { id: 2, is_processing: true, n_prompt_tokens: 800, n_prompt_tokens_processed: 800, prompt: 'never copy this value', next_token: [{ n_decoded: 0 }] };
  hub.recordSelfTestPoll([raw], 1250, { status: 200 });
  assert.equal(hub.selfTestRun.polls[0].slots[0].n_decoded, 0);
  assert.equal(hub.selfTestRun.busySlotSchema.fields['$.next_token'], 'array');
  assert.equal(hub.selfTestRun.busySlotSchema.fields['$.next_token[0].n_decoded'], 'number');
  assert.equal(JSON.stringify(hub.selfTestRun).includes('never copy this value'), false);
});

test('fully processed busy slot falls back to Decode with an explicit unseen label', () => {
  const hub = new Hub();
  const output = hub.updateSlots([{ id: 1, id_task: 7, is_processing: true, n_prompt_tokens: 800, n_prompt_tokens_processed: 800, next_token: null }], 1000);
  assert.equal(output[0].phase, 'decode');
  assert.equal(output[0].phaseLabel, 'Decode (n_decoded unseen)');
  assert.equal(hub.flow.state, 'decode');
  assert.equal(hub.flow.phaseLabel, 'Decode (n_decoded unseen)');
});

test('self-test evaluator reports each requested check independently', () => {
  const timeline = {
    requestStartedAt: '2026-01-01T00:00:00.000Z', requestFinishedAt: '2026-01-01T00:00:02.000Z',
    phases: [
      { phase: 'prefill', at: '2026-01-01T00:00:00.100Z' },
      { phase: 'decode', at: '2026-01-01T00:00:01.000Z' },
      { phase: 'complete', at: '2026-01-01T00:00:02.100Z' },
    ], renderedPhases: [
      { phase: 'prefill', at: '2026-01-01T00:00:00.150Z' },
      { phase: 'decode', at: '2026-01-01T00:00:01.050Z' },
      { phase: 'complete', at: '2026-01-01T00:00:02.150Z' },
    ], chunks: [{ at: '2026-01-01T00:00:00.900Z' }], observedDecodeMs: 1050,
    engineTimings: { promptMs: 80, predictedMs: 1000, predictedPerSecond: 10, generatedTokens: 10 },
    observedGeneratedTokens: 10, counterDelta: 11, pollIntervalMs: 250, redrawAllowanceMs: 250, generatedSource: 'slot n_decoded',
  };
  const checks = evaluateSelfTest(timeline);
  assert.equal(checks.length, 5);
  assert.ok(checks.every((check) => check.status === 'PASS'));
  const failed = evaluateSelfTest({ ...timeline, generatedSource: 'from counter change' });
  assert.equal(failed.find((check) => check.id === 'observed-log').status, 'FAIL');
  const exact = evaluateSelfTest({ ...timeline, generatedSource: 'exact, from counter' });
  assert.equal(exact.find((check) => check.id === 'observed-log').status, 'PASS');
  const delayed = evaluateSelfTest({ ...timeline, observedGeneratedTokens: 13, engineTimings: { ...timeline.engineTimings, predictedPerSecond: 8 } });
  assert.equal(delayed.find((check) => check.id === 'token-counts').status, 'PASS', 'observed count may lag by one poll interval plus one token');
  const counterMismatch = evaluateSelfTest({ ...timeline, counterDelta: 12 });
  assert.equal(counterMismatch.find((check) => check.id === 'token-counts').status, 'FAIL', 'engine count and counter delta remain strict within one token');
});

test('self-test sends one uncached long streamed llama request at temperature zero and a 200-token cap', async () => {
  const hub = new Hub();
  hub.pollLlamaTelemetry = async () => {};
  hub.scheduleTelemetryPoll = () => {};
  let calls = 0;
  let captured = null;
  hub.active = {
    info: { kind: 'llamacpp', apiResponding: true }, model: 'fixture',
    adapter: {
      kind: 'llamacpp', apiKey: 'fixture-key', authRequired: false,
      generate: async (prompt, options) => {
        calls++; captured = { prompt, options };
        return { stream: (async function* () { yield { event: 1 }; yield { event: 2 }; })(), event: (row) => row.event === 2 ? { metrics: { promptTokens: 5, generatedTokens: 2, promptMs: 20, predictedMs: 15, predictedPerSecond: 100 } } : { text: 'ready' } };
      },
    },
  };
  const result = await hub.runSelfTest();
  assert.equal(calls, 1);
  assert.ok(captured.prompt.trim().split(/\s+/).length >= 800);
  assert.equal(captured.options.temperature, 0);
  assert.equal(captured.options.numPredict, 200);
  assert.equal(captured.options.cachePrompt, false);
  assert.equal(captured.options.ignoreEos, true);
  assert.equal(result.report.timeline.chunks.length, 2);
  assert.ok(result.report.timelineText.includes('"promptMs": 20'));
});

test('successful authenticated props clears the loading-model state', async () => {
  const hub = new Hub();
  hub.scheduleTelemetryPoll = () => {};
  hub.pollLlamaTelemetry = async () => ({ slots: { status: 200 }, metrics: { status: 200 } });
  const info = { id: 'llama', kind: 'llamacpp', label: 'llama.cpp', port: 53219, pid: 1, loadingModel: true, apiResponding: true, settings: {}, models: [] };
  hub.engines = [info];
  hub.active = { info, model: null, models: [], adapter: { apiKey: 'test-key', authRequired: false, props: async () => ({ ok: true, status: 200, props: {} }), pollTelemetry: async () => ({ slots: { status: 200 }, metrics: { status: 200 } }) } };
  const accepted = await hub.enableAuthenticatedTelemetry();
  assert.equal(accepted, true);
  assert.equal(info.loadingModel, false);
  assert.equal(info.ready, true);
});

test('successful slots poll clears loading-model state even before props responds', async () => {
  const hub = new Hub();
  hub.emitStats = async () => {};
  const info = { id: 'llama', kind: 'llamacpp', label: 'llama.cpp', port: 53219, pid: 1, loadingModel: true, apiResponding: true };
  hub.engines = [info];
  hub.active = { info, adapter: { apiKey: 'test-key', authRequired: false, pollTelemetry: async () => ({ slots: { ok: true, status: 200, slots: [] }, metrics: { ok: false, status: 401, error: 'API key required' } }) } };
  await hub.performLlamaTelemetry();
  assert.equal(info.loadingModel, false);
  assert.equal(info.ready, true);
});

test('diagnostics emit only when an endpoint changes state', () => {
  const hub = new Hub();
  const changes = [];
  hub.on('diagnostic-endpoints', (rows) => changes.push(...rows));
  const endpoint = { endpoint: '127.0.0.1:1/slots', status: 200, latencyMs: 2, error: null };
  hub.emitDiagnosticChanges([endpoint, endpoint]);
  hub.emitDiagnosticChanges([endpoint]);
  hub.emitDiagnosticChanges([{ ...endpoint, status: 401 }]);
  assert.equal(changes.length, 2);
  assert.equal(changes[1].status, 401);
  assert.equal(hub.probeLog.length, 4, 'authenticated polls are retained for diagnostics export even if state is unchanged');
});

test('accepted key marks prior unauthenticated 401 diagnostics as expected without changing status', () => {
  const hub = new Hub();
  const changed = [];
  hub.on('diagnostic-endpoints', (rows) => changed.push(...rows));
  const unauth = { endpoint: '127.0.0.1:53219/props', path: '/props', status: 401, error: 'API key required', authenticated: false };
  hub.diagnosticStates.set(unauth.endpoint, unauth);
  hub.active = { adapter: { apiKey: 'test-key' } };
  hub.markUnauthenticated401Expected(true);
  assert.equal(changed[0].status, 401);
  assert.equal(changed[0].needsKeyExpected, true);
  assert.equal(changed[0].authenticated, false);
});

test('main timer measurements record callback duration without overlapping calls', async () => {
  const hub = new Hub();
  let active = 0, maxActive = 0;
  const timer = hub.every('fixture', 5, async () => {
    active++; maxActive = Math.max(maxActive, active);
    await new Promise((resolve) => setTimeout(resolve, 18));
    active--;
  });
  await new Promise((resolve) => setTimeout(resolve, 45));
  clearInterval(timer);
  assert.equal(maxActive, 1);
  assert.ok(hub.timerCosts.fixture.calls >= 1);
  assert.ok(hub.timerCosts.fixture.maxMs >= 15);
});

test('scans are single-flight and throttled', async () => {
  let calls = 0;
  const hub = new Hub({ scan: async () => { calls++; await new Promise((resolve) => setTimeout(resolve, 25)); return { engines: [], processes: [], diagnostics: [] }; } });
  const [one, two] = await Promise.all([hub.scanNow('manual'), hub.scanNow('manual')]);
  assert.equal(calls, 1);
  assert.equal(one, two);
  const third = await hub.scanNow('manual');
  assert.equal(calls, 1);
  assert.equal(third.throttled, true);
});

test('safe mode turns off every collector and prevents scans', async () => {
  let calls = 0;
  const hub = new Hub({ safeMode: true, scan: async () => { calls++; return { engines: [], processes: [], diagnostics: [] }; } });
  const result = await hub.start();
  assert.equal(calls, 0);
  assert.equal(result.disabled, undefined);
  assert.ok(Object.values(hub.collectors).every((enabled) => enabled === false));
  assert.equal(hub.setCollector('ram', true).collectors.ram, false);
  hub.stop();
});
