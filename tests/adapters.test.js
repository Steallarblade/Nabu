import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { ADAPTERS, parseLlamaMetrics } from '../src/core/adapters.js';

const selfTestRegression = JSON.parse(readFileSync(new URL('./fixtures/self-test-v2-real-regression.json', import.meta.url), 'utf8'));

function responseFromChunks(chunks, contentType) {
  const encoder = new TextEncoder();
  return new Response(new ReadableStream({
    start(controller) { for (const chunk of chunks) controller.enqueue(encoder.encode(chunk)); controller.close(); },
  }), { status: 200, headers: { 'content-type': contentType } });
}

test('Ollama stream surfaces final measured prompt and generation usage', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => responseFromChunks([
    '{"response":"Hello","done":false}\n',
    '{"response":" world","done":false}\n',
    '{"response":"","done":true,"prompt_eval_count":11,"eval_count":2,"prompt_eval_duration":1000000000,"eval_duration":500000000}\n',
  ], 'application/x-ndjson');
  try {
    const adapter = new ADAPTERS.ollama({ id: 'ollama', kind: 'ollama', label: 'Ollama', baseUrl: 'http://127.0.0.1:11434' });
    const gen = await adapter.generate('test', { model: 'fixture', numPredict: 4 });
    const events = [];
    for await (const chunk of gen.stream) events.push(gen.event(chunk, 'engine-api'));
    assert.equal(events.filter(Boolean).length, 3);
    assert.equal(events.at(-1).metrics.promptTokens, 11);
    assert.equal(events.at(-1).metrics.generatedTokens, 2);
    assert.equal(events.at(-1).metrics.decodeTps, 4);
  } finally { globalThis.fetch = originalFetch; }
});

test('OpenAI-compatible stream captures final usage even when the final chunk has no choices', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => responseFromChunks([
    'data: {"choices":[{"delta":{"content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.1,"top_logprobs":[{"token":"Hi","logprob":-0.1}]}]}}]}\n\n',
    'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":1,"total_tokens":8}}\n\n',
    'data: [DONE]\n\n',
  ], 'text/event-stream');
  try {
    const adapter = new ADAPTERS.openai({ id: 'local', kind: 'openai', label: 'Local API', baseUrl: 'http://127.0.0.1:1234' });
    const gen = await adapter.generate('test', { model: 'fixture' });
    const events = [];
    for await (const chunk of gen.stream) events.push(gen.event(chunk, 'engine-api'));
    assert.equal(events[0].text, 'Hi');
    assert.equal(events[0].prob < 1, true);
    assert.equal(events[1].metrics.promptTokens, 7);
    assert.equal(events[1].metrics.generatedTokens, 1);
  } finally { globalThis.fetch = originalFetch; }
});

test('llama.cpp metrics preserve cumulative counters and exact rates', () => {
  const metrics = parseLlamaMetrics([
    'llamacpp:prompt_tokens_total 120',
    'llamacpp:prompt_seconds_total 4',
    'llamacpp:tokens_predicted_total 60',
    'llamacpp:tokens_predicted_seconds_total 3',
    'llamacpp:prompt_tokens_seconds 30.5',
    'llamacpp:predicted_tokens_seconds 20',
    'llamacpp:requests_processing 1',
  ].join('\n'));
  assert.equal(metrics.promptTokens, 120);
  assert.equal(metrics.generatedTokens, 60);
  assert.equal(metrics.promptTps, 30.5);
  assert.equal(metrics.decodeTps, 20);
  assert.equal(metrics.cachedPromptTokens, undefined);
});

test('llama.cpp /completion self-test fields and final predicted_n override an empty tokens array', async () => {
  const originalFetch = globalThis.fetch;
  let requestBody;
  const final = selfTestRegression.finalResponse;
  globalThis.fetch = async (_url, options) => {
    requestBody = JSON.parse(options.body);
    return responseFromChunks([`data: ${JSON.stringify({ ...final, stop: true })}\n\n`], 'text/event-stream');
  };
  try {
    const adapter = new ADAPTERS.llamacpp({ id: 'fixture', kind: 'llamacpp', label: 'llama.cpp', baseUrl: 'http://127.0.0.1:53219' });
    const gen = await adapter.generate('roughly 800 words', { temperature: 0, numPredict: 200, cachePrompt: false, ignoreEos: true });
    const events = [];
    for await (const chunk of gen.stream) events.push(gen.event(chunk, 'self-test'));
    assert.equal(requestBody.cache_prompt, false);
    assert.equal(requestBody.ignore_eos, true);
    assert.equal(requestBody.n_predict, 200);
    assert.equal(requestBody.temperature, 0);
    assert.equal(requestBody.stream, true);
    assert.equal(events.at(-1).metrics.generatedTokens, selfTestRegression.tokensPredictedTotalDelta);
    assert.equal(events.at(-1).metrics.predictedMs, 52.55);
  } finally { globalThis.fetch = originalFetch; }
});

test('authenticated llama props uses the bearer key but discards chat_template', async () => {
  const originalFetch = globalThis.fetch;
  let authorization = null;
  const triggers = [];
  globalThis.fetch = async (_url, options) => {
    authorization = options.headers.authorization;
    return new Response(JSON.stringify({ model_alias: 'fixture', model_path: 'C:/models/model.gguf', model_ftype: 2, total_slots: 4, build_info: 'build', is_sleeping: false, chat_template: 'secret template' }), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  try {
    const adapter = new ADAPTERS.llamacpp({ id: 'fixture', kind: 'llamacpp', label: 'llama.cpp', baseUrl: 'http://127.0.0.1:53219', onTrigger: (row) => triggers.push(row) });
    adapter.apiKey = 'key-for-test';
    const result = await adapter.props();
    assert.equal(authorization, 'Bearer key-for-test');
    assert.equal(result.props.model_alias, 'fixture');
    assert.equal('chat_template' in result.props, false);
    assert.equal(JSON.stringify(result).includes('key-for-test'), false);
    assert.equal(triggers[0].target, '127.0.0.1:53219/props');
    assert.equal(JSON.stringify(triggers).includes('key-for-test'), false);
  } finally { globalThis.fetch = originalFetch; }
});
