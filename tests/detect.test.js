import test from 'node:test';
import assert from 'node:assert/strict';
import { parseEngineArgs, scan, groupEngineProcesses, sanitizeProcess } from '../src/core/detect.js';

test('discovers llama-server from its process-owned non-default listener ports', async () => {
  const seen = [];
  const result = await scan({
    processes: [{ name: 'llama-server.exe', pid: 7342, workingSet: 1234, executablePath: 'C:\\llama.cpp\\llama-server.exe', commandLine: 'llama-server -m "C:\\models\\qwen.gguf" --port 53219', ports: [53219], settings: { modelPath: 'C:\\models\\qwen.gguf', metrics: true } }],
    probe: async (port, path) => {
      seen.push(`${port}${path}`);
      if (path === '/props') return { endpoint: `127.0.0.1:${port}${path}`, host: '127.0.0.1', port, path, status: 401, latencyMs: 3, ok: false, error: 'HTTP 401 Unauthorized', data: null };
      if (path === '/v1/models') return { endpoint: `127.0.0.1:${port}${path}`, host: '127.0.0.1', port, path, status: 200, latencyMs: 2, ok: true, error: null, data: { data: [{ id: 'qwen-local' }] } };
      return { endpoint: `127.0.0.1:${port}${path}`, host: '127.0.0.1', port, path, status: 200, latencyMs: 1, ok: true, error: null, data: { status: 'ok' } };
    },
  });
  assert.deepEqual(seen.sort(), ['53219/health', '53219/props', '53219/v1/models']);
  assert.equal(result.engines.length, 1);
  assert.equal(result.engines[0].port, 53219);
  assert.equal(result.engines[0].authRequired, true);
  assert.equal(result.engines[0].models[0].name, 'qwen-local');
  assert.equal(result.diagnostics.length, 3);
  assert.equal(result.diagnostics.find((row) => row.path === '/props').status, 401);
});

test('reuses cached endpoints for an already-identified engine during an automatic rescan', async () => {
  const processes = [{ name: 'llama-server.exe', pid: 7342, executablePath: 'C:\\llama.cpp\\llama-server.exe', commandLine: 'llama-server -m model.gguf', ports: [53219], settings: { modelPath: 'model.gguf' } }];
  const initial = await scan({ processes, probe: async (port, path) => ({ endpoint: `127.0.0.1:${port}${path}`, host: '127.0.0.1', port, path, status: 200, latencyMs: 1, ok: true, data: path === '/v1/models' ? { data: [] } : null }) });
  let probeCalls = 0;
  const rescanned = await scan({ processes, knownEngines: initial.engines, probe: async () => { probeCalls++; throw new Error('known engine must not be probed'); } });
  assert.equal(probeCalls, 0);
  assert.equal(rescanned.engines.length, 1);
  assert.ok(rescanned.diagnostics.every((row) => row.cached));
});

test('does not send unauthenticated discovery probes after authenticated readiness', async () => {
  const processes = [{ name: 'llama-server.exe', pid: 7342, executablePath: 'C:\\llama.cpp\\llama-server.exe', commandLine: 'llama-server -m model.gguf', ports: [53219], settings: { modelPath: 'model.gguf' } }];
  const initial = await scan({ processes, probe: async (port, path) => ({ endpoint: `127.0.0.1:${port}${path}`, host: '127.0.0.1', port, path, status: path === '/health' ? 503 : 401, latencyMs: 1, ok: false, error: 'not ready', data: null }) });
  initial.engines[0].ready = true;
  let probeCalls = 0;
  const rescanned = await scan({ processes, knownEngines: initial.engines, probe: async () => { probeCalls++; throw new Error('ready engine must not get unauthenticated probes'); } });
  assert.equal(probeCalls, 0);
  assert.equal(rescanned.engines[0].ready, true);
  assert.equal(rescanned.engines[0].apiResponding, true);
  assert.equal(rescanned.engines[0].loadingModel, false);
});

test('marks HTTP 503 from /health as engine loading model', async () => {
  const result = await scan({
    processes: [{ name: 'llama-server.exe', pid: 1, executablePath: 'C:\\llama.cpp\\llama-server.exe', commandLine: 'llama-server -m model.gguf', ports: [53219] }],
    probe: async (port, pathname) => ({ endpoint: `127.0.0.1:${port}${pathname}`, host: '127.0.0.1', port, path: pathname, status: pathname === '/health' ? 503 : 404, ok: false, error: 'HTTP 503 Service Unavailable', latencyMs: 1 }),
  });
  assert.equal(result.engines[0].loadingModel, true);
  assert.equal(result.engines[0].apiResponding, true);
});

test('recognizes an unknown process only when its listener returns an OpenAI model list', async () => {
  const result = await scan({
    processes: [{ name: 'LocalRuntime.exe', pid: 52, executablePath: 'C:\\LocalRuntime\\server.exe', commandLine: 'server --model local.gguf', ports: [62173], settings: {} }],
    probe: async (port, path) => path === '/v1/models'
      ? { endpoint: `127.0.0.1:${port}${path}`, host: '127.0.0.1', port, path, status: 200, latencyMs: 2, ok: true, error: null, data: { data: [{ id: 'model-a' }] } }
      : { endpoint: `127.0.0.1:${port}${path}`, host: '127.0.0.1', port, path, status: 404, latencyMs: 1, ok: false, error: 'HTTP 404 Not Found', data: null },
  });
  assert.equal(result.engines.length, 1);
  assert.equal(result.engines[0].kind, 'openai');
  assert.equal(result.engines[0].port, 62173);
  assert.equal(result.engines[0].models[0].name, 'model-a');
});

test('never probes a non-engine listener even when it shares the process snapshot', async () => {
  const seen = [];
  const result = await scan({
    processes: [
      { name: 'llama-server.exe', pid: 1, executablePath: 'C:\\llama.cpp\\llama-server.exe', commandLine: 'llama-server -m model.gguf', ports: [53219] },
      { name: 'svchost.exe', pid: 2, executablePath: 'C:\\Windows\\System32\\svchost.exe', commandLine: 'svchost.exe', ports: [135, 139, 5357] },
    ],
    probe: async (port, pathname) => { seen.push(port); return { status: pathname === '/v1/models' ? 200 : 404, ok: pathname === '/v1/models', data: { data: [] }, latencyMs: 1 }; },
  });
  assert.equal(seen.length, 3);
  assert.ok(seen.every((port) => port === 53219));
  assert.ok(!seen.some((port) => [135, 139, 5357].includes(port)));
  assert.equal(result.engines.length, 1);
});

test('groups generic node components by Strata install path and excludes portless helpers', () => {
  const groups = groupEngineProcesses([
    { name: 'Strata.exe', pid: 10, parentPid: 1, executablePath: 'E:\\Stratus AI LLM\\Strata\\Strata.exe', commandLine: 'Strata.exe', ports: [] },
    { name: 'node.exe', pid: 11, parentPid: 10, executablePath: 'E:\\Stratus AI LLM\\Strata\\node\\node.exe', commandLine: 'node.exe server.js', ports: [19001] },
    { name: 'python.exe', pid: 12, parentPid: 10, executablePath: 'E:\\Stratus AI LLM\\Strata\\python\\python.exe', commandLine: 'python.exe worker.py', ports: [] },
  ]);
  assert.equal(groups.length, 1);
  assert.equal(groups[0].kind, 'strata');
  assert.deepEqual(groups[0].components.map((c) => c.pid), [11]);
});

test('reachable empty model list is explicit', async () => {
  const result = await scan({
    processes: [{ pid: 1, name: 'server.exe', executablePath: 'C:\\llama.cpp\\llama-server.exe', commandLine: 'llama-server -m model.gguf', ports: [53219] }],
    probe: async (port, pathname) => ({ status: pathname === '/v1/models' ? 200 : 404, ok: pathname === '/v1/models', data: pathname === '/v1/models' ? { data: [] } : null, latencyMs: 1 }),
  });
  assert.equal(result.engines[0].modelListState, 'reachable, no models listed');
});

test('parses engine settings and never returns an inline API key value', () => {
  const parsed = parseEngineArgs('llama-server -m "C:\\models\\qwen.gguf" --port 53219 --parallel 4 -c 8192 --flash-attn --metrics --alias local --spec-type draft --api-key top-secret --api-key-file "C:\\keys\\server key.txt"');
  assert.equal(parsed.modelPath, 'C:\\models\\qwen.gguf');
  assert.equal(parsed.port, '53219');
  assert.equal(parsed.parallel, '4');
  assert.equal(parsed.context, '8192');
  assert.equal(parsed['--flash-attn'], true);
  assert.equal(parsed['--metrics'], true);
  assert.equal(parsed.alias, 'local');
  assert.equal(parsed.specType, 'draft');
  assert.equal(parsed.apiKeyFile, 'C:\\keys\\server key.txt');
  assert.equal(parsed.inlineApiKeyProvided, true);
  assert.equal(JSON.stringify(parsed).includes('top-secret'), false);
});

test('process scan fields retain the key-file path but redact key and prompt text', () => {
  const safe = sanitizeProcess({ pid: 5, commandLine: 'server --api-key inline-secret --api-key-file "C:\\keys\\server key.txt" --prompt "do not retain this prompt"' });
  assert.equal(safe.settings.apiKeyFile, 'C:\\keys\\server key.txt');
  assert.equal(safe.settings.inlineApiKeyProvided, true);
  assert.equal(JSON.stringify(safe).includes('inline-secret'), false);
  assert.equal(JSON.stringify(safe).includes('do not retain this prompt'), false);
});
