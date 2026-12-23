import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { emitAction, logOutbound, safeChildOptions, spawnAsyncSafe } from './actions.js';
import { gpuInfo } from './usage.js';
import { consumeSseStream, normalizeCaptureMode, sanitizeXrayEvent, streamHttpStatus } from './xrayEvents.js';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
export function resolveDefaultXrayServerExe({
  resourcesPath = process.resourcesPath || null,
  repoRoot = REPO_ROOT,
  existsSync = fsSync.existsSync,
} = {}) {
  if (resourcesPath) {
    const bundled = path.join(resourcesPath, 'xray', 'llama-server.exe');
    if (existsSync(bundled)) return bundled;
  }
  return path.resolve(repoRoot, '..', 'llama.cpp', 'build-xray', 'bin', 'Release', 'llama-server.exe');
}
export const DEFAULT_XRAY_SERVER_EXE = resolveDefaultXrayServerExe();
const GUARDIAN_PATH = fileURLToPath(new URL('./xrayGuardian.js', import.meta.url));
const HEALTH_TIMEOUT_MS = 10 * 60 * 1000;
const HEALTH_INTERVAL_MS = 500;
const REQUEST_TIMEOUT_MS = 2500;
const RETRY_MS = [500, 1000, 2000, 4000, 8000, 15000];
const TEST_MESSAGE_PROMPT = 'Reply with a brief greeting.';

function emitTrigger(onTrigger, command, caller) {
  emitAction(onTrigger, { type: 'spawn', command: path.basename(command), caller });
}
function spawnHidden(command, args, options, onTrigger, caller) {
  emitTrigger(onTrigger, command, caller);
  return spawn(command, args, safeChildOptions(options));
}
function waitSpawn(child, timeoutMs = 8000) {
  return new Promise((resolve, reject) => {
    let timer;
    const cleanup = () => { clearTimeout(timer); child.removeListener('spawn', onSpawn); child.removeListener('error', onError); };
    const onSpawn = () => { cleanup(); resolve(); };
    const onError = (error) => { cleanup(); reject(error); };
    child.once('spawn', onSpawn);
    child.once('error', onError);
    timer = setTimeout(() => { cleanup(); reject(new Error('Child process startup timed out.')); }, timeoutMs);
  });
}
function delay(ms, signal) {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const timer = setTimeout(done, ms);
    function done() { clearTimeout(timer); signal?.removeEventListener('abort', done); resolve(); }
    signal?.addEventListener('abort', done, { once: true });
  });
}
async function fetchWithTimeout(fetchImpl, url, options, lifetimeSignal, timeoutMs = REQUEST_TIMEOUT_MS) {
  const request = new AbortController();
  const timer = setTimeout(() => request.abort(), timeoutMs);
  const abort = () => request.abort();
  lifetimeSignal?.addEventListener('abort', abort, { once: true });
  try { return await fetchImpl(url, { ...options, signal: request.signal }); }
  finally { clearTimeout(timer); lifetimeSignal?.removeEventListener('abort', abort); }
}
function redactText(text, secret) {
  let result = String(text || '');
  if (secret) result = result.split(secret).join('[REDACTED]');
  result = result.split(TEST_MESSAGE_PROMPT).join('[TEST PROMPT REDACTED]');
  return result
    .replace(/(authorization\s*:\s*bearer\s+)\S+/gi, '$1[REDACTED]')
    .replace(/(--api-key(?:=|\s+))\S+/gi, '$1[REDACTED]');
}
function normalizeLogLine(line, secret) {
  const safe = redactText(line, secret).replace(/\0/g, '').slice(0, 2048);
  return safe.trimEnd();
}
async function regularFile(filePath, extension) {
  if (typeof filePath !== 'string' || !path.isAbsolute(filePath)) throw new Error('Choose a valid absolute file path.');
  if (extension && path.extname(filePath).toLowerCase() !== extension) throw new Error('Choose a ' + extension + ' file.');
  const info = await fs.lstat(filePath);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error('Selected path must be a regular file.');
}
async function chooseFreePort() {
  const server = net.createServer();
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  const port = server.address().port;
  await new Promise((resolve) => server.close(resolve));
  return port;
}
function waitForClose(child, timeoutMs) {
  if (!child || child.exitCode != null || child.signalCode != null) return Promise.resolve(true);
  return new Promise((resolve) => {
    let timer = setTimeout(() => { child.removeListener('close', onClose); resolve(false); }, timeoutMs);
    const onClose = () => { clearTimeout(timer); timer = null; resolve(true); };
    child.once('close', onClose);
  });
}

export async function terminateProcessTree(pid, { onTrigger, platform = process.platform } = {}) {
  const numeric = Number(pid);
  if (!Number.isInteger(numeric) || numeric <= 0) return { ok: false, error: 'Process ID is unavailable.' };
  if (platform === 'win32') {
    const result = await spawnAsyncSafe('taskkill.exe', ['/PID', String(numeric), '/T', '/F'], {
      timeout: 10000, maxBuffer: 64 * 1024, windowsHide: true, shell: false,
      onTrigger, caller: 'xray.process-tree-stop',
    });
    return { ok: result.status === 0, status: result.status };
  }
  try { process.kill(numeric, 'SIGTERM'); return { ok: true }; }
  catch (error) { return { ok: false, error: error.message }; }
}

export async function findMatchingXrayServers(executablePath, { onTrigger } = {}) {
  if (process.platform !== 'win32') return { processes: [], reason: 'Leftover process discovery is only implemented on Windows.' };
  if (!executablePath) return { processes: [], reason: 'Server executable path is unavailable.' };
  const script = "$ErrorActionPreference='Stop'; $target=$env:IV_XRAY_TARGET_EXE; " +
    "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and [String]::Equals($_.ExecutablePath,$target,[StringComparison]::OrdinalIgnoreCase) } | " +
    "Select-Object @{n='pid';e={$_.ProcessId}},@{n='parentPid';e={$_.ParentProcessId}},@{n='exe';e={$_.ExecutablePath}} | ConvertTo-Json -Compress";
  const result = await spawnAsyncSafe('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], {
    timeout: 12000, maxBuffer: 1024 * 1024, windowsHide: true, shell: false,
    env: { ...process.env, IV_XRAY_TARGET_EXE: executablePath }, onTrigger, caller: 'xray.leftover-scan',
  });
  if (result.error || result.status !== 0) return { processes: [], reason: 'Windows process query failed.' };
  try {
    const rows = JSON.parse(String(result.stdout || 'null'));
    const processes = (Array.isArray(rows) ? rows : rows ? [rows] : [])
      .map((row) => ({ pid: Number(row.pid), parentPid: Number(row.parentPid), exe: String(row.exe || '') }))
      .filter((row) => Number.isInteger(row.pid) && row.pid > 0 && row.exe.toLowerCase() === executablePath.toLowerCase());
    return { processes, reason: processes.length ? null : 'No leftover server matches this exact executable path.' };
  } catch { return { processes: [], reason: 'Windows process query returned unreadable data.' }; }
}

export async function readGpuPreflight({ enabled = true, onTrigger } = {}) {
  if (!enabled) return { available: false, reason: 'VRAM collection is disabled.' };
  const freeResult = await spawnAsyncSafe('nvidia-smi', ['--query-gpu=index,name,uuid,memory.free,memory.total', '--format=csv,noheader,nounits'], {
    timeout: 3000, maxBuffer: 256 * 1024, windowsHide: true, shell: false, onTrigger, caller: 'xray.vram-preflight',
  });
  if (!freeResult.error && freeResult.status === 0) {
    const gpus = String(freeResult.stdout || '').split(/\r?\n/).map((line) => line.trim()).filter(Boolean).map((line) => {
      const parts = line.split(',').map((part) => part.trim());
      return parts.length >= 5 ? { index: parts[0], name: parts[1], uuid: parts[2], freeMiB: Number(parts[3]), totalMiB: Number(parts[4]) } : null;
    }).filter((row) => row && Number.isFinite(row.freeMiB) && Number.isFinite(row.totalMiB));
    if (gpus.length) {
      const appResult = await spawnAsyncSafe('nvidia-smi', ['--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader,nounits'], {
        timeout: 3000, maxBuffer: 512 * 1024, windowsHide: true, shell: false, onTrigger, caller: 'xray.vram-processes',
      });
      const processes = [];
      if (!appResult.error && appResult.status === 0) {
        for (const line of String(appResult.stdout || '').split(/\r?\n/).map((item) => item.trim()).filter(Boolean)) {
          const parts = line.split(',').map((item) => item.trim());
          if (parts.length >= 4) processes.push({ gpu: parts[0], pid: Number(parts[1]) || null, name: path.basename(parts[2]), usedMiB: Number.parseInt(parts[3], 10) || 0 });
        }
      }
      const attributed = processes.map((proc) => ({ ...proc, gpuTotalMiB: gpus.find((gpu) => gpu.uuid === proc.gpu)?.totalMiB || 0 }));
      const largest = attributed.slice().sort((a, b) => (b.gpuTotalMiB ? b.usedMiB / b.gpuTotalMiB : 0) - (a.gpuTotalMiB ? a.usedMiB / a.gpuTotalMiB : 0))[0] || null;
      const matchedProcesses = attributed.filter((proc) => proc.gpuTotalMiB > 0);
      const warning = largest && largest.gpuTotalMiB > 0 && largest.usedMiB >= largest.gpuTotalMiB / 2
        ? 'Another GPU process (' + largest.name + ', PID ' + (largest.pid ?? 'not available') + ') holds ' + largest.usedMiB + ' MiB, at least half of that GPU’s VRAM.'
        : matchedProcesses.length ? 'No single attributed process is reported to hold half of its GPU’s VRAM.'
          : processes.length ? 'Per-process GPU usage was returned but could not be matched to a GPU.' : 'Per-process VRAM attribution is not available from nvidia-smi.';
      return { available: true, source: 'nvidia-smi', gpus, processes, warning };
    }
  }

  const fallback = await gpuInfo(true, { enabled: true, onTrigger });
  if (fallback?.length) {
    const gpus = fallback.map((gpu) => ({ index: gpu.index, name: gpu.name, freeMiB: Number(gpu.totalMiB) - Number(gpu.usedMiB), totalMiB: Number(gpu.totalMiB) }));
    return { available: gpus.every((gpu) => Number.isFinite(gpu.freeMiB)), source: 'GPU used/total counters', gpus, processes: null, warning: null, reason: 'Free VRAM is derived from total minus used; per-process attribution is unavailable.' };
  }
  return { available: false, gpus: null, processes: null, warning: null, reason: 'No supported GPU utility returned VRAM data.' };
}

export class XraySession {
  constructor(options = {}) {
    this.userDataPath = options.userDataPath;
    this.fetchImpl = options.fetchImpl || globalThis.fetch;
    this.spawnImpl = options.spawnImpl || spawnHidden;
    this.killTree = options.killTree || terminateProcessTree;
    this.freePort = options.freePort || chooseFreePort;
    this.healthTimeoutMs = options.healthTimeoutMs ?? HEALTH_TIMEOUT_MS;
    this.healthIntervalMs = options.healthIntervalMs ?? HEALTH_INTERVAL_MS;
    this.requestTimeoutMs = options.requestTimeoutMs ?? REQUEST_TIMEOUT_MS;
    this.sleep = options.sleep || delay;
    this.randomBytes = options.randomBytes || crypto.randomBytes;
    this.randomUUID = options.randomUUID || crypto.randomUUID;
    this.execPath = options.execPath || process.execPath;
    this.guardianPath = options.guardianPath || GUARDIAN_PATH;
    this.guardianEnabled = options.guardianEnabled !== false;
    this.onTrigger = options.onTrigger || null;
    this.onStatus = options.onStatus || (() => {});
    this.onEvent = options.onEvent || (() => {});
    this.onPromptStream = options.onPromptStream || (() => {});
    this.state = 'stopped';
    this.port = null;
    this.child = null;
    this.guardian = null;
    this.key = '';
    this.keyFile = '';
    this.logs = [];
    this.pendingLog = { stdout: '', stderr: '' };
    this.tokenIdsRequested = false;
    this.serverTokenIdsEnabled = false;
    this.captureModeRequested = 'off';
    this.serverCaptureMode = null;
    this.matmulRequested = false;
    this.attnResidualRequested = false;
    this.lensRequested = false;
    this.stopRequested = false;
    this.childExited = false;
    this.abortController = null;
    this.activePromptAbort = null;
    this.streamTask = null;
    this.childClosePromise = null;
    this.resolveChildClose = null;
    this.serverPath = '';
  }

  report(state, message, extra = {}) {
    this.state = state;
    const safe = redactText(message, this.key);
    try {
      this.onStatus({
        state, message: safe, port: this.port,
        tokenIdsRequested: this.tokenIdsRequested,
        tokenIdsEnabled: state === 'stream-connected' ? this.serverTokenIdsEnabled : null,
        captureMode: this.serverCaptureMode || this.captureModeRequested,
        matmulEnabled: this.matmulRequested,
        attnResidualEnabled: this.attnResidualRequested,
        lensEnabled: this.lensRequested,
        logs: this.logs.slice(-60),
        ...extra,
      });
    } catch { /* UI reporting must not interrupt the server. */ }
  }

  appendLog(source, line) {
    const safe = normalizeLogLine('[' + source + '] ' + line, this.key);
    if (!safe) return;
    this.logs.push(safe);
    if (this.logs.length > 100) this.logs.splice(0, this.logs.length - 100);
    try { this.onStatus({ state: this.state, message: 'X-Ray server log updated.', port: this.port, tokenIdsRequested: this.tokenIdsRequested, tokenIdsEnabled: null, logs: this.logs.slice(-60) }); } catch {}
  }

  collectOutput(source, chunk) {
    let text = this.pendingLog[source] + String(chunk || '');
    const lines = text.split(/\r?\n/);
    this.pendingLog[source] = lines.pop().slice(-8192);
    for (const line of lines) this.appendLog(source, line);
    if (this.pendingLog[source].length >= 8192) {
      this.appendLog(source, this.pendingLog[source]);
      this.pendingLog[source] = '';
    }
  }

  async verifyConfig(config) {
    const modelPath = path.resolve(String(config.modelPath || ''));
    const serverPath = path.resolve(String(config.serverPath || DEFAULT_XRAY_SERVER_EXE));
    await regularFile(modelPath, '.gguf');
    await regularFile(serverPath, '.exe');
    const contextSize = Number(config.contextSize);
    const gpuLayers = Number(config.gpuLayers);
    if (!Number.isInteger(contextSize) || contextSize < 128 || contextSize > 1048576) throw new Error('Context size must be an integer from 128 to 1048576.');
    if (!Number.isInteger(gpuLayers) || gpuLayers < -1 || gpuLayers > 4096) throw new Error('GPU layers must be an integer from -1 to 4096.');
    const captureMode = normalizeCaptureMode(config.captureMode, 'off');
    const isFull = captureMode === 'full';
    const matmulEnabled = isFull && config.matmulEnabled === true;
    const attnResidualEnabled = isFull && config.attnResidualEnabled === true;
    const attnWeightsEnabled = captureMode !== 'off' && config.attnWeightsEnabled === true;
    const lensEnabled = isFull && config.lensEnabled !== false;
    const fitMode = config.fitMode === 'manual' ? 'manual' : 'auto';
    const cpuMoeLayersRaw = config.cpuMoeLayers == null || config.cpuMoeLayers === '' ? 0 : Number(config.cpuMoeLayers);
    if (!Number.isInteger(cpuMoeLayersRaw) || cpuMoeLayersRaw < 0 || cpuMoeLayersRaw > 4096) throw new Error('CPU MoE layers must be an integer from 0 to 4096.');
    const cpuMoeAll = config.cpuMoeAll === true;
    return { modelPath, serverPath, contextSize, gpuLayers, fitMode, cpuMoeLayers: cpuMoeLayersRaw, cpuMoeAll, tokenIdsEnabled: config.tokenIdsEnabled === true, captureMode, matmulEnabled, attnResidualEnabled, attnWeightsEnabled, lensEnabled };
  }

  async start(config) {
    if (this.child && !this.childExited) return { ok: false, error: 'An X-Ray server is already running.' };
    this.stopRequested = false;
    this.childExited = false;
    this.serverTokenIdsEnabled = false;
    this.tokenIdsRequested = config?.tokenIdsEnabled === true;
    this.captureModeRequested = normalizeCaptureMode(config?.captureMode, 'off');
    this.serverCaptureMode = null;
    this.logs = [];
    this.pendingLog = { stdout: '', stderr: '' };
    this.abortController = new AbortController();
    try {
      if (!this.userDataPath) throw new Error('Application data folder is unavailable.');
      const clean = await this.verifyConfig(config || {});
      this.serverPath = clean.serverPath;
      this.tokenIdsRequested = clean.tokenIdsEnabled;
      this.captureModeRequested = clean.captureMode;
      this.matmulRequested = clean.matmulEnabled;
      this.attnResidualRequested = clean.attnResidualEnabled;
      this.lensRequested = clean.lensEnabled;
      const port = await this.freePort();
      this.port = port;
      await fs.mkdir(this.userDataPath, { recursive: true });
      this.key = this.randomBytes(32).toString('base64url');
      this.keyFile = path.join(this.userDataPath, 'xray-session-' + this.randomUUID() + '.key');
      await fs.writeFile(this.keyFile, this.key + '\n', { encoding: 'utf8', flag: 'wx', mode: 0o600 });

      const args = [
        '--host', '127.0.0.1',
        '--port', String(port),
        '-m', clean.modelPath,
        '-c', String(clean.contextSize),
        '-ngl', String(clean.gpuLayers),
        '--fit', clean.fitMode === 'manual' ? 'off' : 'on',
      ];
      if (clean.fitMode === 'manual') {
        if (clean.cpuMoeAll) args.push('-ot', '.ffn_.*_exps.=CPU');
        else if (clean.cpuMoeLayers > 0) args.push('--n-cpu-moe', String(clean.cpuMoeLayers));
      }
      if (clean.attnWeightsEnabled) args.push('-fa', 'off');
      args.push('--jinja', '--api-key-file', this.keyFile);
      const env = {
        ...process.env,
        XRAY_EVENTS: '1',
        XRAY_CAPTURE: clean.captureMode,
        XRAY_MATMUL: clean.matmulEnabled ? '1' : '0',
        XRAY_ATTN_RESIDUAL: clean.attnResidualEnabled ? '1' : '0',
        XRAY_ATTN_WEIGHTS: clean.attnWeightsEnabled ? '1' : '0',
        XRAY_LENS: clean.lensEnabled ? '1' : '0',
      };
      if (clean.tokenIdsEnabled) env.XRAY_EVENTS_TOKEN_IDS = '1';
      else delete env.XRAY_EVENTS_TOKEN_IDS;

      this.report('starting', 'Starting X-Ray server on loopback.');
      this.child = this.spawnImpl(clean.serverPath, args, {
        env, windowsHide: true, shell: false, stdio: ['ignore', 'pipe', 'pipe'], cwd: path.dirname(clean.serverPath),
      }, this.onTrigger, 'xray.server.start');
      this.child.once?.('error', () => {});
      this.childClosePromise = new Promise((resolve) => { this.resolveChildClose = resolve; });
      this.child.stdout?.on('data', (chunk) => this.collectOutput('stdout', chunk));
      this.child.stderr?.on('data', (chunk) => this.collectOutput('stderr', chunk));
      this.child.once?.('close', (code, signal) => {
        this.childExited = true;
        this.resolveChildClose?.({ code, signal });
        for (const source of ['stdout', 'stderr']) if (this.pendingLog[source]) { this.appendLog(source, this.pendingLog[source]); this.pendingLog[source] = ''; }
        if (!this.stopRequested) {
          this.abortController?.abort();
          this.report('child-exited', 'X-Ray server exited unexpectedly (code ' + (code ?? 'not available') + ').');
          void this.deleteKeyFile();
          this.key = '';
        }
      });
      await waitSpawn(this.child);

      if (this.guardianEnabled) {
        this.guardian = this.spawnImpl(this.execPath, [this.guardianPath], {
          env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
          windowsHide: true, shell: false, stdio: ['pipe', 'ignore', 'ignore'],
        }, this.onTrigger, 'xray.guardian.start');
        await waitSpawn(this.guardian);
        this.guardian.stdin?.write(JSON.stringify({ pid: this.child.pid, keyFile: this.keyFile }) + '\n');
        this.guardian.once?.('error', () => {
          if (!this.stopRequested) this.report('guardian-error', 'X-Ray crash guardian failed; stopping the model server.');
          void this.stop();
        });
      }

      const health = await this.waitForHealth();
      if (!health) throw new Error('Stopped while waiting for model readiness.');
      this.report('ready', 'X-Ray engine ready on 127.0.0.1:' + port + '.');
      this.streamTask = this.streamLoop();
      return { ok: true, port, tokenIdsEnabled: clean.tokenIdsEnabled };
    } catch (error) {
      const message = redactText(error?.message || 'X-Ray server could not start.', this.key);
      await this.stop();
      this.report('error', message);
      return { ok: false, error: message };
    }
  }

  async waitForHealth() {
    const deadline = Date.now() + this.healthTimeoutMs;
    const url = 'http://127.0.0.1:' + this.port + '/health';
    while (!this.stopRequested && Date.now() < deadline) {
      if (this.childExited) throw new Error('X-Ray server exited before /health returned HTTP 200.');
      logOutbound(this.onTrigger, url, 'xray.health');
      try {
        const response = await fetchWithTimeout(this.fetchImpl, url, { method: 'GET', redirect: 'error', cache: 'no-store' }, this.abortController.signal, this.requestTimeoutMs);
        if (response.status === 200) return true;
        if (response.status === 503) this.report('loading', 'engine loading model');
        else this.report('health-wait', 'GET /health returned HTTP ' + response.status + '; waiting for HTTP 200.');
        try { await response.body?.cancel(); } catch {}
      } catch (error) {
        if (this.stopRequested || this.abortController.signal.aborted) return false;
        this.report('health-wait', 'Waiting for /health 200; server is not ready yet.');
      }
      await this.sleep(this.healthIntervalMs, this.abortController.signal);
    }
    if (!this.stopRequested) throw new Error('Timed out waiting for /health 200. See the last server log lines in Diagnostics.');
    return false;
  }

  async streamLoop() {
    let attempt = 0;
    const signal = this.abortController.signal;
    const url = 'http://127.0.0.1:' + this.port + '/xray/events';
    while (!signal.aborted && !this.childExited) {
      try {
        logOutbound(this.onTrigger, url, 'xray.events');
        const response = await fetchWithTimeout(this.fetchImpl, url, {
          method: 'GET', headers: { Accept: 'text/event-stream', Authorization: 'Bearer ' + this.key }, redirect: 'error', cache: 'no-store',
        }, signal, 15000);
        if (!response.ok) {
          const mapped = streamHttpStatus(response.status);
          this.report(mapped.state, mapped.message);
          try { await response.body?.cancel(); } catch {}
        } else if (!response.body) {
          this.report('stream-error', 'X-Ray event response body is unavailable.');
        } else {
          attempt = 0;
          this.report('stream-connected', 'X-Ray event stream connected.');
          await consumeSseStream(response.body, (raw) => {
            const isCapability = raw?.type === 'capabilities';
            if (isCapability) {
              this.serverTokenIdsEnabled = raw.token_ids_enabled === true;
              this.serverCaptureMode = normalizeCaptureMode(raw.capture, this.captureModeRequested);
            }
            const safe = sanitizeXrayEvent(raw, { tokenIdsEnabled: this.tokenIdsRequested && this.serverTokenIdsEnabled });
            try { this.onEvent(safe); } catch { /* UI event delivery must not interrupt parsing. */ }
          }, { onInvalid: () => this.report('stream-error', 'Invalid SSE record; record contents omitted.') });
          if (!signal.aborted) this.report('stream-reconnecting', 'X-Ray event stream closed; reconnecting.');
        }
      } catch (error) {
        if (signal.aborted) break;
        this.report('stream-reconnecting', 'X-Ray stream connection failed; reconnecting.');
      }
      attempt = Math.min(attempt + 1, RETRY_MS.length - 1);
      await this.sleep(RETRY_MS[attempt], signal);
    }
  }

  cancelPrompt() {
    if (this.activePromptAbort) {
      this.activePromptAbort.abort();
      this.activePromptAbort = null;
      return { ok: true, cancelled: true };
    }
    return { ok: true, cancelled: false };
  }

  async sendPrompt(promptText, { maxTokens = 64, autoTokens = false, thinkingEnabled = true } = {}) {
    if (this.state !== 'ready' && this.state !== 'stream-connected' && this.state !== 'stream-reconnecting' && this.state !== 'auth-error' && this.state !== 'stream-conflict' && this.state !== 'stream-unavailable') {
      return { ok: false, error: 'Start an X-Ray server and wait for readiness first.' };
    }
    const text = String(promptText || '').trim();
    if (!text) return { ok: false, error: 'Enter a prompt first.' };
    const unlimited = autoTokens === true || Number(maxTokens) === -1;
    const nPredict = unlimited ? -1 : Math.max(1, Math.min(4096, Math.trunc(Number(maxTokens) || 64)));
    const url = 'http://127.0.0.1:' + this.port + '/v1/chat/completions';
    logOutbound(this.onTrigger, url, 'xray.send-prompt');

    if (this.activePromptAbort) this.activePromptAbort.abort();
    const promptAbort = new AbortController();
    this.activePromptAbort = promptAbort;
    const onServerAbort = () => promptAbort.abort();
    this.abortController?.signal?.addEventListener('abort', onServerAbort, { once: true });

    const payload = {
      messages: [{ role: 'user', content: text }],
      temperature: 0,
      stream: true,
      chat_template_kwargs: { enable_thinking: thinkingEnabled !== false },
    };
    if (!unlimited) payload.max_tokens = nPredict;

    try {
      const response = await fetchWithTimeout(this.fetchImpl, url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + this.key },
        body: JSON.stringify(payload),
        redirect: 'error',
      }, promptAbort.signal, unlimited ? 600000 : 180000);
      if (!response.ok) {
        try { await response.body?.cancel(); } catch {}
        return { ok: false, error: 'X-Ray prompt failed with HTTP ' + response.status + '.' };
      }
      let responseText = '';
      let thinkingText = '';
      let subphase = null;
      let thinkingStartMs = null;
      let thinkingEndMs = null;
      let answerStartMs = null;
      let thinkingChunks = 0;
      let answerChunks = 0;
      let inInlineThink = false;

      const emitStream = (done = false) => {
        try {
          this.onPromptStream({
            subphase,
            done,
            thinkingChunks,
            answerChunks,
            thinkingMs: thinkingStartMs != null ? Math.max(0, (thinkingEndMs ?? Date.now()) - thinkingStartMs) : null,
            answerMs: answerStartMs != null ? Math.max(0, Date.now() - answerStartMs) : null,
            thinkingText,
            responseText,
          });
        } catch {}
      };

      const contentType = response.headers?.get?.('content-type') || '';
      if (response.body && (contentType.includes('text/event-stream') || typeof response.body[Symbol.asyncIterator] === 'function')) {
        await consumeSseStream(response.body, (chunk) => {
          const delta = chunk?.choices?.[0]?.delta;
          if (!delta) return;
          const now = Date.now();
          if (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length) {
            thinkingText += delta.reasoning_content;
            thinkingChunks++;
            if (thinkingStartMs === null) thinkingStartMs = now;
            thinkingEndMs = now;
            subphase = 'thinking';
            emitStream(false);
          }
          if (typeof delta.content === 'string' && delta.content.length) {
            let piece = delta.content;
            if (piece.includes('<think>')) { inInlineThink = true; piece = piece.replace('<think>', ''); }
            if (inInlineThink) {
              const endIdx = piece.indexOf('</think>');
              if (endIdx >= 0) {
                const before = piece.slice(0, endIdx);
                const after = piece.slice(endIdx + 8);
                if (before) { thinkingText += before; thinkingChunks++; if (thinkingStartMs === null) thinkingStartMs = now; thinkingEndMs = now; }
                inInlineThink = false;
                if (after) { responseText += after; answerChunks++; if (answerStartMs === null) answerStartMs = now; subphase = 'answering'; }
              } else {
                thinkingText += piece; thinkingChunks++; if (thinkingStartMs === null) thinkingStartMs = now; thinkingEndMs = now; subphase = 'thinking';
              }
            } else {
              responseText += piece;
              answerChunks++;
              if (answerStartMs === null) answerStartMs = now;
              subphase = 'answering';
            }
            emitStream(false);
          }
        });
        emitStream(true);
      } else if (response.body) {
        const raw = await response.text();
        try {
          const parsed = JSON.parse(raw);
          const msg = parsed?.choices?.[0]?.message;
          if (msg) {
            if (typeof msg.reasoning_content === 'string') thinkingText = msg.reasoning_content;
            if (typeof msg.content === 'string') responseText = msg.content;
          } else if (typeof parsed?.content === 'string') {
            responseText = parsed.content;
          }
          if (!thinkingText && responseText.includes('<think>')) {
            const match = responseText.match(/<think>([\s\S]*?)(?:<\/think>|$)([\s\S]*)/);
            if (match) { thinkingText = match[1].trim(); responseText = match[2].trim(); }
          }
        } catch { /* Non-JSON response ignored. */ }
        emitStream(true);
      }
      return {
        ok: true,
        responseText,
        thinkingText,
        thinkingChunks,
        answerChunks,
        thinkingMs: thinkingStartMs != null ? Math.max(0, (thinkingEndMs ?? Date.now()) - thinkingStartMs) : null,
        answerMs: answerStartMs != null ? Math.max(0, Date.now() - answerStartMs) : null,
      };
    } catch {
      if (promptAbort.signal.aborted && !this.abortController?.signal?.aborted) {
        return { ok: false, cancelled: true, error: 'Generation cancelled.' };
      }
      return { ok: false, error: 'X-Ray prompt failed; response details were omitted.' };
    } finally {
      this.abortController?.signal?.removeEventListener('abort', onServerAbort);
      if (this.activePromptAbort === promptAbort) this.activePromptAbort = null;
    }
  }

  async testMessage() {
    if (this.state !== 'ready' && this.state !== 'stream-connected' && this.state !== 'stream-reconnecting' && this.state !== 'auth-error' && this.state !== 'stream-conflict' && this.state !== 'stream-unavailable') {
      return { ok: false, error: 'Start an X-Ray server and wait for readiness first.' };
    }
    const url = 'http://127.0.0.1:' + this.port + '/completion';
    logOutbound(this.onTrigger, url, 'xray.test-message');
    try {
      const response = await fetchWithTimeout(this.fetchImpl, url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + this.key },
        body: JSON.stringify({ prompt: TEST_MESSAGE_PROMPT, n_predict: 48, temperature: 0, stream: false }),
        redirect: 'error',
      }, this.abortController.signal, 120000);
      if (!response.ok) {
        try { await response.body?.cancel(); } catch {}
        return { ok: false, error: 'Test message failed with HTTP ' + response.status + '.' };
      }
      if (response.body) {
        const reader = response.body.getReader();
        while (!(await reader.read()).done) { /* Response chunks are discarded, never logged or sent over IPC. */ }
      }
      return { ok: true };
    } catch {
      return { ok: false, error: 'Test message failed; response details were omitted.' };
    }
  }

  async getWeightHeatmap(tensorName, size = 64) {
    if (!this.port || !this.key) {
      return { ok: false, error: 'Start an X-Ray server first to inspect quantized weight heatmaps.' };
    }
    const clean = String(tensorName || '').trim().slice(0, 96);
    if (!clean) return { ok: false, error: 'Provide a weight tensor name.' };
    const grid = Math.max(8, Math.min(128, Math.trunc(Number(size) || 64)));
    const url = `http://127.0.0.1:${this.port}/xray/weight-heatmap?name=${encodeURIComponent(clean)}&size=${grid}`;
    logOutbound(this.onTrigger, url, 'xray.weight-heatmap');
    try {
      const response = await fetchWithTimeout(this.fetchImpl, url, {
        method: 'GET',
        headers: { Authorization: 'Bearer ' + this.key },
        redirect: 'error',
        cache: 'no-store',
      }, this.abortController.signal, 15000);
      if (!response.ok) {
        let err = 'Weight heatmap failed with HTTP ' + response.status + '.';
        try {
          const parsed = await response.json();
          if (parsed?.error) err = parsed.error;
        } catch {}
        return { ok: false, error: err };
      }
      const data = await response.json();
      return { ok: true, ...data };
    } catch {
      return { ok: false, error: 'Weight heatmap request failed.' };
    }
  }

  async steer(payload = {}) {
    if (!this.port || !this.key || !this.child || this.childExited) {
      return { ok: false, error: 'X-Ray server is not running.' };
    }
    const url = 'http://127.0.0.1:' + this.port + '/xray/steer';
    logOutbound(this.onTrigger, url, 'xray.steer');
    try {
      const response = await fetchWithTimeout(this.fetchImpl, url, {
        method: 'POST',
        headers: {
          authorization: 'Bearer ' + this.key,
          'content-type': 'application/json',
          accept: 'application/json',
        },
        body: JSON.stringify(payload || {}),
        redirect: 'error',
        cache: 'no-store',
      }, this.abortController?.signal, 10000);
      if (!response.ok) {
        let err = 'HTTP ' + response.status;
        try { const parsed = await response.json(); if (parsed?.error) err = parsed.error; } catch {}
        return { ok: false, error: err };
      }
      const data = await response.json();
      return { ok: true, ...data };
    } catch {
      return { ok: false, error: 'X-Ray steer request failed.' };
    }
  }

  async deleteKeyFile() {
    const file = this.keyFile;
    this.keyFile = '';
    if (file) { try { await fs.unlink(file); } catch (error) { if (error.code !== 'ENOENT') {} } }
  }

  async stop() {
    if (this.stopPromise) return this.stopPromise;
    this.stopRequested = true;
    this.abortController?.abort();
    this.report('stopping', 'Stopping X-Ray server and removing its temporary key file.');
    this.stopPromise = (async () => {
      if (this.child && !this.childExited && this.child.pid) {
        try { await this.killTree(this.child.pid, { onTrigger: this.onTrigger }); } catch {}
        if (!(await waitForClose(this.child, 5000))) {
          try { this.child.kill?.(); } catch {}
          await waitForClose(this.child, 1500);
        }
      }
      if (this.streamTask) { try { await Promise.race([this.streamTask, delay(1000)]); } catch {} }
      if (this.guardian && !this.guardian.killed) {
        try { this.guardian.stdin?.end('STOP\n'); } catch {}
        if (!(await waitForClose(this.guardian, 4000))) { try { this.guardian.kill?.(); } catch {} }
      }
      await this.deleteKeyFile();
      this.key = '';
      this.child = null;
      this.guardian = null;
      this.port = null;
      this.report('stopped', 'X-Ray server stopped; temporary key file removed.');
      this.stopPromise = null;
      return { ok: true };
    })();
    return this.stopPromise;
  }
}
