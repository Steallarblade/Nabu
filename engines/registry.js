// Central registry for modular inference engine adapters under engines/.
import { llamacppXrayAdapter } from './llamacpp-xray/adapter.js';
import { strataAdapter } from './strata/adapter.js';
import { openaiGenericAdapter } from './openai-generic/adapter.js';

const ADAPTERS = new Map([
  [llamacppXrayAdapter.id, llamacppXrayAdapter],
  [strataAdapter.id, strataAdapter],
  [openaiGenericAdapter.id, openaiGenericAdapter],
]);

export function listEngines() {
  return [...ADAPTERS.values()].map((adapter) => ({
    id: adapter.id,
    name: adapter.name,
    mode: adapter.mode,
    capabilities: { ...adapter.capabilities },
  }));
}

export function getEngine(id) {
  return ADAPTERS.get(String(id || '')) || null;
}

export function registerEngine(adapter) {
  if (!adapter || typeof adapter.id !== 'string' || !adapter.id.trim()) {
    throw new Error('Engine adapter requires a non-empty string id.');
  }
  ADAPTERS.set(adapter.id, adapter);
  return adapter;
}

export function resolveAdapterForKind(kind) {
  const k = String(kind || '').toLowerCase();
  if (k === 'llamacpp' || k === 'llamacpp-xray') return llamacppXrayAdapter;
  if (k === 'strata') return strataAdapter;
  return openaiGenericAdapter;
}
