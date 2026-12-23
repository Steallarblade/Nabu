import { app, BrowserWindow, dialog, ipcMain, safeStorage, shell } from 'electron';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Hub } from '../core/hub.js';
import { readGguf } from '../core/gguf.js';
import { DEFAULT_XRAY_SERVER_EXE, XraySession, findMatchingXrayServers, readGpuPreflight, terminateProcessTree } from '../core/xrayRuntime.js';
import { consentMatches, maskPathSuffix, readKeyFile, stableEngineIdentity } from '../core/keyFile.js';
import { getEngine, listEngines } from '../../engines/registry.js';
import { checkLlamaCppUpdate, rebuildLocalLlamaCpp, updateAndRebuildLlamaCpp } from '../../engines/llamacpp-xray/updater.js';
import { HereticRunner, checkHereticAvailable } from '../core/hereticRunner.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const SAFE_MODE = process.argv.includes('--safe-mode');
const windows = [];
const closingWindows = new WeakSet();
const secrets = new Map();
const keyConsents = new Map();
const consentReads = new Set();
const hub = new Hub({ root: ROOT, safeMode: SAFE_MODE, keyProvider: (keyRef, info, reason) => provideEngineKey(keyRef, info, reason) });
let xraySession = null;
let hereticRunner = null;
let xraySettings = { serverPath: DEFAULT_XRAY_SERVER_EXE };
let lastXrayStatus = { state: 'stopped', message: 'X-Ray is stopped.', logs: [] };
let lastXrayVram = { available: false, reason: 'VRAM preflight has not run yet.' };
let quitAfterXrayStop = false;
const CHANNELS = ['detected', 'status', 'stats', 'token', 'connected', 'model', 'run', 'run-end', 'params', 'advanced', 'gguf', 'flow', 'diagnostics', 'diagnostic-endpoint', 'diagnostic-endpoints', 'engine-settings', 'model-info', 'telemetry', 'request-flow', 'trigger', 'collectors', 'xray-status', 'xray-event', 'xray-vram', 'xray-prompt-stream', 'xray-update-log'];

function send(channel, payload) {
  for (const window of windows) {
    try { if (!window.isDestroyed()) window.webContents.send('iv:' + channel, payload); } catch { /* Window already closed. */ }
  }
}
for (const channel of CHANNELS) hub.on(channel, (payload) => send(channel, payload));

function secretPath() { return path.join(app.getPath('userData'), 'engine-secrets.json'); }
function consentPath() { return path.join(app.getPath('userData'), 'key-file-consents.json'); }
function xraySettingsPath() { return path.join(app.getPath('userData'), 'xray-settings.json'); }
async function loadXraySettings() {
  try {
    const saved = JSON.parse(await fs.readFile(xraySettingsPath(), 'utf8'));
    if (typeof saved.serverPath === 'string' && saved.serverPath.trim()) xraySettings.serverPath = path.resolve(saved.serverPath);
  } catch { /* Use the built-in default server path. */ }
}
async function saveXraySettings(serverPath) {
  const value = String(serverPath || '').trim();
  if (!path.isAbsolute(value) || path.extname(value).toLowerCase() !== '.exe') return { ok: false, error: 'Choose an absolute path to a .exe server.' };
  xraySettings = { serverPath: path.resolve(value) };
  try {
    await fs.mkdir(path.dirname(xraySettingsPath()), { recursive: true });
    await fs.writeFile(xraySettingsPath(), JSON.stringify(xraySettings), { encoding: 'utf8', mode: 0o600 });
    return { ok: true, serverPath: xraySettings.serverPath };
  } catch { return { ok: false, error: 'X-Ray server setting could not be saved.' }; }
}
function publishXrayStatus(payload) { lastXrayStatus = payload; send('xray-status', payload); }
async function offerLeftoverXrayServers(window) {
  const result = await findMatchingXrayServers(xraySettings.serverPath, { onTrigger: (row) => hub.recordTrigger(row) });
  if (!result.processes.length) {
    if (result.reason) publishXrayStatus({ state: 'leftovers-checked', message: result.reason, logs: [] });
    return;
  }
  const pids = result.processes.map((row) => row.pid).join(', ');
  const choice = await dialog.showMessageBox(window, {
    type: 'warning', buttons: ['Stop matching servers', 'Leave running'], defaultId: 1, cancelId: 1,
    title: 'Leftover X-Ray server found',
    message: result.processes.length + ' process(es) use the configured llama-server executable.',
    detail: xraySettings.serverPath + '\nPID(s): ' + pids + '\nStopping them will release their model VRAM.',
  });
  if (choice.response !== 0) {
    publishXrayStatus({ state: 'leftover-declined', message: 'Matching server processes were left running by choice; they may keep model VRAM allocated.', logs: [] });
    return;
  }
  let stopped = 0;
  for (const row of result.processes) {
    const result = await terminateProcessTree(row.pid, { onTrigger: (trigger) => hub.recordTrigger(trigger) });
    if (result.ok) stopped++;
  }
  publishXrayStatus({ state: 'leftovers-stopped', message: 'Stopped ' + stopped + ' of ' + result.processes.length + ' matching server process trees.', logs: [] });
}
async function loadSecrets() {
  if (!safeStorage.isEncryptionAvailable()) return;
  try {
    const rows = JSON.parse(await fs.readFile(secretPath(), 'utf8'));
    for (const [ref, encrypted] of Object.entries(rows)) {
      try { secrets.set(ref, safeStorage.decryptString(Buffer.from(encrypted, 'base64'))); } catch { /* Ignore entries this OS cannot decrypt. */ }
    }
  } catch { /* No saved keys yet. */ }
}
async function loadKeyConsents() {
  try {
    const rows = JSON.parse(await fs.readFile(consentPath(), 'utf8'));
    for (const [id, record] of Object.entries(rows)) if (record && typeof record === 'object') keyConsents.set(id, record);
  } catch { /* No remembered key-file consents yet. */ }
}
async function saveKeyConsent(record) {
  try {
    const rows = {};
    try { Object.assign(rows, JSON.parse(await fs.readFile(consentPath(), 'utf8'))); } catch { /* Start a new consent store. */ }
    rows[record.id] = { engineType: record.engineType, executablePath: record.executablePath, keyFilePath: record.keyFilePath };
    await fs.mkdir(path.dirname(consentPath()), { recursive: true });
    await fs.writeFile(consentPath(), JSON.stringify(rows), { encoding: 'utf8', mode: 0o600 });
    keyConsents.set(record.id, rows[record.id]);
    return { ok: true };
  } catch { return { ok: false, error: 'Key-file consent could not be saved.' }; }
}
async function saveSecret(keyRef, value) {
  if (!safeStorage.isEncryptionAvailable()) return { ok: false, error: 'Electron safeStorage encryption is unavailable on this Windows account.' };
  try {
    secrets.set(keyRef, value);
    const rows = {};
    try { Object.assign(rows, JSON.parse(await fs.readFile(secretPath(), 'utf8'))); } catch { /* Start a new store. */ }
    rows[keyRef] = safeStorage.encryptString(value).toString('base64');
    await fs.mkdir(path.dirname(secretPath()), { recursive: true });
    await fs.writeFile(secretPath(), JSON.stringify(rows), { encoding: 'utf8', mode: 0o600 });
    return { ok: true };
  } catch {
    secrets.delete(keyRef);
    return { ok: false, error: 'The encrypted API key could not be saved.' };
  }
}
async function applyKey(key, source) {
  const active = hub.active;
  if (!active?.info?.keyRef) return { ok: false, error: 'Select a detected engine first.' };
  const applied = await hub.setApiKey(key, { source });
  if (!applied.ok) return applied;
  const stored = await saveSecret(active.info.keyRef, key);
  if (!stored.ok) { hub.clearApiKey(); return stored; }
  return { ok: true, source };
}

function findConsent(info) {
  const matches = [...keyConsents.entries()].filter(([, record]) => consentMatches(record, info));
  if (matches.length !== 1) return null;
  const [id, record] = matches[0];
  return { id, ...record };
}

async function provideEngineKey(keyRef, info, reason = 'launch') {
  if (!info || SAFE_MODE) return null;
  const consent = findConsent(info);
  if (!consent) return secrets.get(keyRef) || null;
  const attempt = `${consent.id}:${reason === 'unauthorized' ? 'unauthorized' : 'launch'}`;
  if (consentReads.has(attempt)) return null;
  consentReads.add(attempt);
  try {
    const key = await readKeyFile(consent.keyFilePath, { onTrigger: (row) => hub.recordTrigger(row) });
    const saved = await saveSecret(consent.id, key);
    return saved.ok ? key : null;
  } catch { return null; }
}

function makeConsent(info, keyFilePath) {
  const engineType = String(info.kind || 'unknown');
  const executablePath = String(info.executablePath || '');
  const id = stableEngineIdentity(engineType, executablePath, keyFilePath);
  return { id, engineType, executablePath, keyFilePath };
}

async function useKeyFile(window) {
  const info = hub.active?.info;
  if (!info) return { ok: false, error: 'Select an engine first.' };
  if (!safeStorage.isEncryptionAvailable()) return { ok: false, error: 'Electron safeStorage encryption is unavailable on this Windows account.' };
  let keyFilePath = info.settings?.apiKeyFile || null;
  if (!keyFilePath) {
    const defaultPath = info.settings?.authFolder || info.authFolder;
    const chosen = await dialog.showOpenDialog(window, {
      title: 'Choose API key file', properties: ['openFile'], defaultPath: defaultPath || undefined,
      filters: [{ name: 'Key files', extensions: ['key', 'txt', 'token', '*'] }],
    });
    if (chosen.canceled || !chosen.filePaths[0]) return { ok: false, canceled: true };
    keyFilePath = chosen.filePaths[0];
  }
  const confirmation = await dialog.showMessageBox(window, {
    type: 'warning', buttons: ['Allow and remember', 'Cancel'], defaultId: 1, cancelId: 1,
    title: 'Allow this key file?',
    message: 'Read this key file and remember consent for this engine?',
    detail: maskPathSuffix(keyFilePath),
  });
  if (confirmation.response !== 0) return { ok: false, canceled: true };
  let key;
  try { key = await readKeyFile(keyFilePath, { onTrigger: (row) => hub.recordTrigger(row) }); }
  catch (error) { return { ok: false, error: error.message || 'Key file could not be safely read.' }; }
  const consent = makeConsent(info, keyFilePath);
  const saved = await saveSecret(consent.id, key);
  if (!saved.ok) return saved;
  const remembered = await saveKeyConsent(consent);
  if (!remembered.ok) return remembered;
  const applied = await hub.setApiKey(key, { source: 'key-file' });
  if (!applied.ok) return applied;
  return { ok: true, source: 'key-file' };
}

app.whenReady().then(async () => {
  if (!SAFE_MODE) { await loadSecrets(); await loadKeyConsents(); }
  await loadXraySettings();
  xraySession = new XraySession({
    userDataPath: app.getPath('userData'),
    onTrigger: (row) => hub.recordTrigger(row),
    onStatus: (payload) => publishXrayStatus(payload),
    onEvent: (event) => send('xray-event', event),
    onPromptStream: (payload) => send('xray-prompt-stream', payload),
  });
  hereticRunner = new HereticRunner({
    onTrigger: (row) => hub.recordTrigger(row),
    onLog: (line, logs) => send('heretic-log', { line, logs }),
    onStatus: (payload) => send('heretic-status', payload),
  });
  const window = new BrowserWindow({
    width: 1280, height: 900, minWidth: 980,
    backgroundColor: '#101719', autoHideMenuBar: true,
    webPreferences: { preload: path.join(ROOT, 'src', 'preload', 'preload.js'), contextIsolation: true, nodeIntegration: false, sandbox: false },
  });
  window.on('close', (event) => {
    if (hereticRunner?.child) void hereticRunner.stop();
    if ((xraySession?.child || xraySession?.keyFile) && !closingWindows.has(window)) {
      event.preventDefault();
      closingWindows.add(window);
      void xraySession.stop().finally(() => { closingWindows.delete(window); window.close(); });
    }
  });
  window.on('closed', () => { const index = windows.indexOf(window); if (index >= 0) windows.splice(index, 1); });
  window.on('unresponsive', () => { if (xraySession?.child || xraySession?.keyFile) void xraySession.stop(); });
  window.webContents.on('render-process-gone', () => { if (xraySession?.child || xraySession?.keyFile) void xraySession.stop(); });
  window.webContents.setWindowOpenHandler(({ url }) => {
    try {
      const parsed = new URL(url);
      if (parsed.protocol === 'https:' && ['arxiv.org', 'transformer-circuits.pub', 'www.nature.com', 'www.lesswrong.com'].includes(parsed.hostname)) {
        void shell.openExternal(url);
      }
    } catch { /* ignore invalid URLs */ }
    return { action: 'deny' };
  });
  windows.push(window);
  ipcMain.handle('iv:invoke', async (_event, name, arg = {}) => {
    switch (name) {
      case 'scan': return await hub.scanNow(arg.reason || 'manual');
      case 'collector': return hub.setCollector(arg.name, arg.enabled);
      case 'connect': return await hub.connect(arg.id, arg.via || 'manual');
      case 'model': return await hub.selectModel(arg.name);
      case 'params': return hub.setParams(arg);
      case 'observation-mode': return hub.setObservationMode(arg.mode);
      case 'measure': return await hub.runGeneration(arg.prompt, arg, 'app-request');
      case 'self-test': return await hub.runSelfTest();
      case 'self-test-rendered': return { ok: hub.recordSelfTestRendered(arg.id, arg.phase, Number(arg.at) || Date.now()) };
      case 'save-self-test-timeline': {
        const timeline = String(arg.text || '');
        if (!timeline || Buffer.byteLength(timeline, 'utf8') > 10 * 1024 * 1024) return { ok: false, error: 'Self-test timeline is empty or exceeds the 10 MB save limit.' };
        const result = await dialog.showSaveDialog(window, {
          title: 'Save self-test timeline', defaultPath: path.join(app.getPath('documents'), 'llm-inference-visualizer-self-test.txt'),
          filters: [{ name: 'Text files', extensions: ['txt'] }],
        });
        if (result.canceled || !result.filePath) return { ok: false, canceled: true };
        await fs.writeFile(result.filePath, timeline, 'utf8');
        return { ok: true, filePath: result.filePath };
      }
      case 'set-api-key': return await applyKey(arg.key, 'manual');
      case 'use-key-file': return await useKeyFile(window);
      case 'choose-gguf': {
        const chosen = await dialog.showOpenDialog(window, { title: 'Choose a GGUF model file', properties: ['openFile'], filters: [{ name: 'GGUF model', extensions: ['gguf'] }, { name: 'All files', extensions: ['*'] }] });
        if (chosen.canceled || !chosen.filePaths[0]) return { ok: false, canceled: true };
        try { return await hub.loadModelFile(chosen.filePaths[0]); } catch (error) { return { ok: false, error: error.message }; }
      }
      case 'load-gguf':
        try { return await hub.loadModelFile(arg.path); } catch (error) { return { ok: false, error: error.message }; }
      case 'scan-model-files': return await hub.scanModelFiles();
      case 'view': return await hub.viewState();
      case 'stats': return await hub.emitStats();
      case 'renderer-performance':
        hub.rendererPerformance = arg;
        return { ok: true };
      case 'xray-state': return { settings: { ...xraySettings }, status: lastXrayStatus, vram: lastXrayVram };
      case 'xray-save-settings': return await saveXraySettings(arg.serverPath);
      case 'xray-pick-model': {
        const chosen = await dialog.showOpenDialog(window, { title: 'Choose a GGUF model for X-Ray', properties: ['openFile'], filters: [{ name: 'GGUF model', extensions: ['gguf'] }] });
        if (chosen.canceled || !chosen.filePaths[0]) return { ok: false, canceled: true };
        let gguf = null;
        try {
          const inv = await readGguf(chosen.filePaths[0]);
          gguf = {
            name: inv.name,
            fileName: inv.fileName,
            architecture: inv.architecture,
            fileType: inv.fileType,
            layerCount: inv.layerCount,
            expertCount: inv.expertCount,
            expertsPerToken: inv.expertsPerToken,
            sizeBytes: inv.sizeBytes,
            memoryBreakdown: inv.memoryBreakdown,
          };
        } catch { gguf = null; }
        return { ok: true, path: chosen.filePaths[0], gguf };
      }
      case 'xray-pick-server': {
        const chosen = await dialog.showOpenDialog(window, { title: 'Choose llama-server executable', properties: ['openFile'], defaultPath: xraySettings.serverPath, filters: [{ name: 'Windows executable', extensions: ['exe'] }] });
        if (chosen.canceled || !chosen.filePaths[0]) return { ok: false, canceled: true };
        return await saveXraySettings(chosen.filePaths[0]);
      }
      case 'xray-preflight': {
        lastXrayVram = await readGpuPreflight({ enabled: !SAFE_MODE && !!hub.collectors.vram, onTrigger: (row) => hub.recordTrigger(row) });
        send('xray-vram', lastXrayVram);
        return lastXrayVram;
      }
      case 'xray-start': {
        if (!xraySession) return { ok: false, error: 'X-Ray session manager is unavailable.' };
        const result = await xraySession.start({ ...arg, serverPath: xraySettings.serverPath });
        return { ok: !!result.ok, port: result.port ?? null, error: result.error || null };
      }
      case 'xray-stop': return xraySession ? await xraySession.stop() : { ok: true };
      case 'xray-test-message': return xraySession ? await xraySession.testMessage() : { ok: false, error: 'X-Ray session is unavailable.' };
      case 'xray-send-prompt': return xraySession ? await xraySession.sendPrompt(arg.prompt, { maxTokens: arg.maxTokens, autoTokens: arg.autoTokens === true, thinkingEnabled: arg.thinkingEnabled !== false }) : { ok: false, error: 'X-Ray session is unavailable.' };
      case 'xray-cancel-prompt': return xraySession ? xraySession.cancelPrompt() : { ok: true };
      case 'xray-weight-heatmap': return xraySession ? await xraySession.getWeightHeatmap(arg.name, arg.size) : { ok: false, error: 'X-Ray session is unavailable.' };
      case 'xray-steer': return xraySession ? await xraySession.steer(arg) : { ok: false, error: 'X-Ray session is unavailable.' };
      case 'heretic-check': return await checkHereticAvailable({ hereticBin: arg.hereticBin, onTrigger: (row) => hub.recordTrigger(row) });
      case 'heretic-pick-dir': {
        const chosen = await dialog.showOpenDialog(window, { title: 'Choose folder for Heretic', properties: ['openDirectory', 'createDirectory'] });
        if (chosen.canceled || !chosen.filePaths[0]) return { ok: false, canceled: true };
        return { ok: true, path: chosen.filePaths[0] };
      }
      case 'heretic-start': return hereticRunner ? hereticRunner.start(arg) : { ok: false, error: 'Heretic runner is unavailable.' };
      case 'heretic-stop': return hereticRunner ? await hereticRunner.stop() : { ok: true };
      case 'list-engines': return { ok: true, engines: listEngines() };
      case 'engine-build-status': {
        const adapter = getEngine(arg.id || 'llamacpp-xray');
        if (!adapter?.checkBuildStatus) return { ok: true, built: null, canRebuild: false, reason: 'No X-Ray build recipe for this engine.' };
        return { ok: true, ...(await adapter.checkBuildStatus(arg.binaryPath || xraySettings.serverPath)) };
      }
      case 'xray-check-update': return await checkLlamaCppUpdate();
      case 'xray-update-rebuild': {
        if (xraySession?.child && !xraySession.childExited) {
          return { ok: false, error: 'Stop the running X-Ray server before updating and rebuilding llama.cpp.' };
        }
        const check = await checkLlamaCppUpdate();
        if (!check.ok) return check;
        const confirm = await dialog.showMessageBox(window, {
          type: 'question',
          buttons: ['Update & Rebuild with CUDA', 'Cancel'],
          defaultId: 1,
          cancelId: 1,
          title: 'Update & Rebuild llama.cpp',
          message: check.upToDate
            ? `llama.cpp is already at latest master (${check.currentCommit.slice(0, 9)}). Rebuild anyway?`
            : `Update llama.cpp by ${check.behind} commit(s) (${check.currentCommit.slice(0, 9)} → ${check.latestCommit.slice(0, 9)}) and rebuild with CUDA?`,
          detail: 'Your current working llama-server.exe will be backed up to llama-server.exe.bak before updating. If xray.patch conflicts, the repo is automatically rolled back.',
        });
        if (confirm.response !== 0) return { ok: false, canceled: true };
        return await updateAndRebuildLlamaCpp({
          binaryPath: xraySettings.serverPath,
          onLog: (line) => send('xray-update-log', { line }),
        });
      }
      case 'xray-rebuild-local': {
        if (xraySession?.child && !xraySession.childExited) {
          return { ok: false, error: 'Stop the running X-Ray server before rebuilding llama.cpp.' };
        }
        const confirm = await dialog.showMessageBox(window, {
          type: 'question',
          buttons: ['Rebuild Local Checkout', 'Cancel'],
          defaultId: 1,
          cancelId: 1,
          title: 'Rebuild Local llama.cpp',
          message: 'Rebuild the local llama.cpp folder with CUDA (without fetching from GitHub)?',
          detail: 'Use this when you drop in your own llama.cpp fork or local edits. Existing llama-server.exe is backed up to .bak.',
        });
        if (confirm.response !== 0) return { ok: false, canceled: true };
        return await rebuildLocalLlamaCpp({
          binaryPath: xraySettings.serverPath,
          onLog: (line) => send('xray-update-log', { line }),
        });
      }
      case 'export-diagnostics': {
        const active = hub.active?.info;
        if (!active) return { ok: false, error: 'Select an engine before exporting diagnostics.' };
        const ports = new Set((active.processPorts || []).map((item) => Number(item.port)));
        const rows = hub.probeLog.filter((row) => ports.has(Number(row.port)));
        const result = await dialog.showSaveDialog(window, {
          title: 'Export diagnostics', defaultPath: path.join(app.getPath('documents'), 'llm-inference-visualizer-diagnostics.txt'),
          filters: [{ name: 'Text files', extensions: ['txt'] }],
        });
        if (result.canceled || !result.filePath) return { ok: false, canceled: true };
        const body = rows.map((row) => `${row.probedAt || 'time unavailable'} ${row.endpoint || `${row.host || ''}:${row.port || ''}${row.path || ''}`} ${row.status == null ? 'no HTTP status' : `HTTP ${row.status}`} ${row.latencyMs == null ? 'latency unavailable' : `${row.latencyMs} ms`} ${row.error || ''}`.trim()).join('\n');
        await fs.writeFile(result.filePath, `${body}\n`, 'utf8');
        return { ok: true, count: rows.length };
      }
      default: return { ok: false, error: `unknown invoke: ${name}` };
    }
  });
  window.loadFile(path.join(ROOT, 'src', 'renderer', 'index.html'));
  void offerLeftoverXrayServers(window);
  void hub.start();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length) BrowserWindow.getAllWindows()[0].focus(); });
});

app.on('before-quit', (event) => {
  if ((xraySession?.child || xraySession?.keyFile) && !quitAfterXrayStop) {
    event.preventDefault();
    quitAfterXrayStop = true;
    void xraySession.stop().finally(() => app.quit());
    return;
  }
  hub.stop();
});
process.on('uncaughtException', () => { void xraySession?.stop().finally(() => app.exit(1)); });
process.on('unhandledRejection', () => { void xraySession?.stop().finally(() => app.exit(1)); });
