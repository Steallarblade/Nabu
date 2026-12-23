// Preload bridge. Runs in the main world with Node available (contextIsolation is
// off so the ESM preload can import the core modules it needs); the renderer only
// ever touches window.iv below.
import { contextBridge, ipcRenderer } from 'electron';

const CHANNELS = ['detected', 'status', 'stats', 'token', 'connected', 'model', 'run', 'run-end', 'params', 'advanced', 'gguf', 'flow', 'diagnostics', 'diagnostic-endpoint', 'diagnostic-endpoints', 'engine-settings', 'model-info', 'telemetry', 'request-flow', 'trigger', 'collectors', 'xray-status', 'xray-event', 'xray-vram', 'xray-prompt-stream', 'xray-update-log', 'heretic-log', 'heretic-status'];

contextBridge.exposeInMainWorld('iv', {
  async invoke(name, arg = {}) {
    return await ipcRenderer.invoke('iv:invoke', name, arg);
  },
  on(channel, cb) {
    if (!CHANNELS.includes(channel)) return () => {};
    const listener = (_e, payload) => cb(payload);
    ipcRenderer.on('iv:' + channel, listener);
    return () => ipcRenderer.removeListener('iv:' + channel, listener);
  },
  channels: CHANNELS,
  mode: 'electron',
});
