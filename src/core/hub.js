import { EventEmitter } from 'node:events';
import path from 'node:path';
import { scan, processList } from './detect.js';
import { ADAPTERS } from './adapters.js';
import { readGguf } from './gguf.js';
import { discoverGgufFiles } from './modelFiles.js';
import { gpuInfo, systemMemory, processMemory, batteryPowerInfo, deviceInfo } from './usage.js';

const GGUF_FILE_TYPES = new Map([
  [0, 'F32'], [1, 'F16'], [2, 'Q4_0'], [3, 'Q4_1'], [4, 'Q4_1 (F16 embeddings/output)'],
  [5, 'Q4_2 (removed)'], [6, 'Q4_3 (removed)'], [7, 'Q8_0'], [8, 'Q5_0'], [9, 'Q5_1'],
  [10, 'Q2_K'], [11, 'Q3_K_S'], [12, 'Q3_K_M'], [13, 'Q3_K_L'], [14, 'Q4_K_S'], [15, 'Q4_K_M'],
  [16, 'Q5_K_S'], [17, 'Q5_K_M'], [18, 'Q6_K'], [19, 'IQ2_XXS'], [20, 'IQ2_XS'], [21, 'Q2_K_S'],
  [22, 'IQ3_XS'], [23, 'IQ3_XXS'], [24, 'IQ1_S'], [25, 'IQ4_NL'], [26, 'IQ3_S'], [27, 'IQ3_M'],
  [28, 'IQ2_S'], [29, 'IQ2_M'], [30, 'IQ4_XS'], [31, 'IQ1_M'], [32, 'BF16'],
  [36, 'TQ1_0'], [37, 'TQ2_0'], [38, 'MXFP4 MoE'], [39, 'NVFP4'], [40, 'Q1_0'], [41, 'Q2_0'], [42, 'F8_E4M3'],
]);

const SELF_TEST_WORDS = 'amber apple river quiet stone cloud garden silver willow morning paper lantern meadow copper ocean gentle forest window silver spring green mountain candle breeze meadow'.split(' ');
function buildSelfTestPrompt() {
  const context = Array.from({ length: 800 }, (_, index) => SELF_TEST_WORDS[(index * 17 + Math.floor(index / SELF_TEST_WORDS.length)) % SELF_TEST_WORDS.length]);
  return `Use this context to write a detailed continuation until the output limit.\n${context.join(' ')}\nContinue the sequence in clear prose.`;
}

function valueTypeSchema(value, prefix = '$', output = {}) {
  const type = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
  output[prefix] = type;
  if (Array.isArray(value) && value.length) valueTypeSchema(value[0], `${prefix}[0]`, output);
  else if (value && typeof value === 'object') {
    for (const [key, child] of Object.entries(value)) valueTypeSchema(child, `${prefix}.${key}`, output);
  }
  return output;
}

function nextTokenState(slot) {
  return Array.isArray(slot?.next_token) ? slot.next_token[0] : slot?.next_token;
}

class Hub extends EventEmitter {
  constructor(opts = {}) {
    super();
    this.root = opts.root || process.cwd();
    this.params = { temperature: 0.7, topP: 0.9, topK: 40 };
    this.observationMode = 'light';
    this.engines = [];
    this.active = null;
    this.modelInventory = null;
    this.sessionUsage = { promptTokens: 0, generatedTokens: 0 };
    this.latestRequestMetrics = null;
    this.flow = { state: 'idle', source: 'waiting-for-engine' };
    this.timers = {};
    this.running = false;
    this.startedAt = Date.now();
    this.lastScan = null;
    this.lastProcessFingerprint = '';
    this.lastMetrics = null;
    this.slotStates = new Map();
    this.keyProvider = opts.keyProvider || null;
    this.scanImpl = opts.scan || scan;
    this.processListImpl = opts.processList || processList;
    this.safeMode = !!opts.safeMode;
    this.collectors = Object.fromEntries(['vram', 'ram', 'battery', 'devices', 'processScan'].map((name) => [name, !this.safeMode]));
    this.triggerLog = [];
    this.systemProcesses = [];
    this.keyRecoveryAttempted = new Set();
    this.scanPromise = null;
    this.lastScanStarted = 0;
    this.minScanIntervalMs = 1500;
    this.timerCosts = Object.create(null);
    this.probeLog = [];
    this.diagnosticStates = new Map();
    this.rendererPerformance = null;
    this.selfTestRun = null;
    this.lastSelfTest = null;
    this.lastSlotSummary = [];
  }

  async start() {
    this.running = true;
    const first = this.collectors.processScan ? await this.scanNow('startup') : { engines: [], processes: [], diagnostics: [] };
    this.timers.stats = this.every('stats', 3000, () => this.emitStats());
    if (this.collectors.processScan) this.timers.processWatch = this.every('processWatch', 5000, () => this.checkProcessChanges());
    return first;
  }

  every(name, ms, fn) {
    let busy = false;
    return setInterval(async () => {
      if (busy) return;
      busy = true;
      const started = performance.now();
      try { await fn(); }
      catch { /* A periodic collector must not stop the other timers. */ }
      finally {
        const durationMs = performance.now() - started;
        const cost = this.timerCosts[name] || (this.timerCosts[name] = { calls: 0, totalMs: 0, maxMs: 0, lastMs: 0 });
        cost.calls++;
        cost.totalMs += durationMs;
        cost.maxMs = Math.max(cost.maxMs, durationMs);
        cost.lastMs = durationMs;
        busy = false;
      }
    }, ms);
  }

  processFingerprint(processes) {
    return processes.map((p) => `${p.pid}:${p.parentPid}:${p.executablePath}:${p.commandLine}:${JSON.stringify(p.settings || {})}:${[...(p.ports || [])].sort((a, b) => a - b).join(',')}`).sort().join('|');
  }

  async checkProcessChanges() {
    if (!this.running || this.processCheckRunning || this.scanPromise) return;
    this.processCheckRunning = true;
    try {
      if (!this.collectors.processScan) return;
      const processes = await this.processListImpl({ onTrigger: (row) => this.recordTrigger(row) });
      const fingerprint = this.processFingerprint(processes);
      if (fingerprint !== this.lastProcessFingerprint) await this.scanNow('process-change', processes);
    } finally { this.processCheckRunning = false; }
  }

  async scanNow(reason = 'manual', processSnapshot = undefined) {
    if (!this.collectors.processScan) return { engines: this.engines, processes: [], diagnostics: [], disabled: true };
    if (this.scanPromise) return this.scanPromise;
    const since = Date.now() - this.lastScanStarted;
    if (since < this.minScanIntervalMs && this.lastScan) return { engines: this.engines, processes: [], diagnostics: this.lastScan.diagnostics || [], throttled: true };
    this.lastScanStarted = Date.now();
    this.scanPromise = this.scanImpl({ processes: processSnapshot, knownEngines: this.engines, onTrigger: (row) => this.recordTrigger(row) }).then(async (found) => {
    this.lastProcessFingerprint = this.processFingerprint(found.processes || []);
    this.engines = found.engines;
      this.systemProcesses = found.processes || [];
    this.probeLog.push(...(found.diagnostics || []).filter((row) => !row.cached).map((row) => ({ ...row, probedAt: Date.now(), source: 'process-scan' })));
    this.lastScan = { reason, at: Date.now(), diagnostics: found.diagnostics || [] };
    this.emit('detected', { reason, engines: found.engines, processes: found.processes, diagnostics: found.diagnostics || [] });
    const selected = this.active && found.engines.find((engine) => engine.id === this.active.info.id);
    if (selected) this.emitDiagnosticChanges(selected.endpoints || []);
    if (this.active && !found.engines.some((e) => e.id === this.active.info.id)) {
      this.stopPoller();
      this.active = null;
      this.modelInventory = null;
    }
    if (!this.active && found.engines.length) await this.connect(found.engines[0].id, 'auto');
    if (!found.engines.length) this.emitStatus();
      return { engines: found.engines, processes: found.processes, diagnostics: found.diagnostics || [] };
    }).finally(() => { this.scanPromise = null; });
    return this.scanPromise;
  }

  recordTrigger(row) {
    const safe = { ...row, timestamp: row?.timestamp || new Date().toISOString() };
    this.triggerLog.push(safe);
    if (this.triggerLog.length > 500) this.triggerLog.splice(0, this.triggerLog.length - 500);
    this.emit('trigger', safe);
  }

  setCollector(name, enabled) {
    if (!(name in this.collectors)) return { ok: false, error: 'Unknown system collector.' };
    this.collectors[name] = this.safeMode ? false : !!enabled;
    if (name === 'processScan') {
      if (this.collectors.processScan) {
        if (!this.timers.processWatch && this.running) this.timers.processWatch = this.every('processWatch', 5000, () => this.checkProcessChanges());
        void this.scanNow('collector-enabled');
      } else {
        clearInterval(this.timers.processWatch); delete this.timers.processWatch;
        clearInterval(this.timers.scan); delete this.timers.scan;
      }
    }
    this.emit('collectors', { safeMode: this.safeMode, collectors: { ...this.collectors } });
    return { ok: true, safeMode: this.safeMode, collectors: { ...this.collectors } };
  }

  async connect(idOrPort, via = 'manual') {
    const info = this.engines.find((e) => e.id === idOrPort || String(e.port) === String(idOrPort));
    if (!info) return { ok: false, error: `engine not detected: ${idOrPort} (scan again)` };
    this.stopPoller();
    const Cls = ADAPTERS[info.kind] || ADAPTERS.openai;
    const adapter = new Cls({ ...info, onTrigger: (row) => this.recordTrigger(row) });
    adapter.via = info.via || via;
    adapter.authRequired = !!info.authRequired;
    this.keyRecoveryAttempted.delete(info.keyRef);
    if (info.keyRef && this.keyProvider) adapter.apiKey = await this.keyProvider(info.keyRef, info, 'launch');
    if (adapter.apiKey) adapter.authRequired = false;
    // Reuse the last scan's /health and /v1/models responses. Selecting a row
    // must not start a second scan or probe loop, which fixes the selection bug.
    const ping = { ok: !!info.apiResponding && !info.authRequired, status: info.authRequired ? 401 : null, error: info.authRequired ? 'API key required' : null };
    const rows = info.models || [];
    const selected = rows.find((row) => row.running) || rows[0] || null;
    const commandModel = info.settings?.alias || (info.settings?.modelPath ? path.basename(info.settings.modelPath) : null);
    this.active = { info, adapter, model: selected?.name || commandModel, models: rows, props: null, keyAccepted: false };
    adapter.model = selected?.name || info.settings?.alias || null;
    this.slotStates.clear();
    this.lastMetrics = null;
    this.emit('engine-settings', { settings: info.settings || {}, settingsReason: info.settingsUnavailable || null, processPorts: info.processPorts || [], pid: info.pid, props: null, propsReason: info.settings?.modelPath ? null : 'No -m/--model path was reported by this engine process.' });
    this.diagnosticStates.clear();
    for (const row of info.endpoints || []) this.diagnosticStates.set(row.endpoint || row.path, row);
    this.emit('diagnostics', { endpoints: info.endpoints || [], updatedAt: Date.now() });

    if (info.settings?.modelPath) {
      try { await this.loadModelFile(info.settings.modelPath, 'engine-command-line'); }
      catch (error) { this.emit('model-info', { source: 'engine-command-line', reason: `Could not read GGUF metadata from the -m path: ${error.message}` }); }
    } else this.emit('model-info', { source: 'engine-command-line', reason: info.settingsUnavailable || 'Engine command line did not expose -m/--model, so GGUF model metadata is unavailable.' });
    this.emit('connected', this.connectionView({ via, ping }));
    this.emitStatus();
    if (adapter.apiKey && !(await this.enableAuthenticatedTelemetry())) {
      adapter.apiKey = null;
      adapter.authRequired = true;
      this.stopPoller();
    } else if (!adapter.apiKey && !adapter.authRequired && adapter.kind === 'strata' && typeof adapter.pollTelemetry === 'function') {
      await this.pollLlamaTelemetry();
      this.scheduleTelemetryPoll(this.lastTelemetryBusy ? 250 : 1000);
    }
    return { ok: true, engine: info.id, authRequired: !!adapter.authRequired && !adapter.apiKey };
  }

  markEngineReady() {
    if (!this.active) return false;
    this.active.info.loadingModel = false;
    this.active.info.ready = true;
    if (this.active.adapter.apiKey) this.active.keyAccepted = true;
    for (const engine of this.engines) if (engine.id === this.active.info.id) engine.ready = true;
    if (this.active.adapter.apiKey) this.markUnauthenticated401Expected(true);
    this.emit('connected', this.connectionView({ via: 'authenticated-readiness', ping: { ok: true } }));
    this.emitStatus();
    return true;
  }

  connectionView({ via, ping } = {}) {
    const a = this.active;
    const row = a?.models?.find((x) => x.name === a.model);
    const propsQuant = a?.props?.model_ftype;
    const quant = this.modelInventory?.quant || (Number.isFinite(Number(propsQuant)) ? GGUF_FILE_TYPES.get(Number(propsQuant)) : propsQuant) || row?.quant || null;
    return {
      engine: a?.info.label, id: a?.info.id, port: a?.info.port, pid: a?.info.pid,
      model: a?.model, models: a?.models || [], quant,
      via, kind: a?.info.kind, loadingModel: !!a?.info.loadingModel, authed: ping?.ok ?? !!a?.adapter.apiKey, keyAccepted: !!a?.keyAccepted, authRequired: !!a?.adapter.authRequired,
      apiResponding: a?.info.apiResponding !== false, processPorts: a?.info.processPorts || [], settingsUnavailable: a?.info.settingsUnavailable || null, capabilities: a?.adapter.capabilities || {}, settings: a?.info.settings || {},
    };
  }

  async selectModel(name) {
    if (!this.active) return { ok: false, error: 'No engine is connected.' };
    this.active.model = name;
    this.active.adapter.model = name;
    this.emit('model', { engine: this.active.info.label, id: this.active.info.id, model: name });
    return { model: name };
  }

  async loadModelFile(filePath, source = 'user-selected-GGUF') {
    const inventory = await readGguf(filePath);
    inventory.quant = GGUF_FILE_TYPES.get(inventory.fileType) || (inventory.fileType == null ? null : `GGUF file type ${inventory.fileType}`);
    inventory.source = source;
    inventory.verifiedEngineModel = source === 'engine-command-line' || source === 'engine-props';
    this.modelInventory = inventory;
    if (this.active && !this.active.adapter.apiKey) {
      this.active.model = inventory.name;
      this.active.adapter.model = null;
    }
    this.emit('gguf', inventory);
    this.emit('model-info', { source: `GGUF header (${source})`, name: inventory.name, quant: inventory.quant, layerCount: inventory.layerCount, path: inventory.filePath });
    return { ok: true, inventory };
  }

  async scanModelFiles() { return discoverGgufFiles(); }

  async setApiKey(key, metadata = {}) {
    if (!this.active) return { ok: false, error: 'Select an engine first.' };
    if (!this.active.info.apiResponding) return { ok: false, error: 'No HTTP API answered for this engine process.' };
    const clean = String(key ?? '').trim();
    if (!clean) return { ok: false, error: 'The API key was empty.' };
    this.active.adapter.apiKey = clean;
    this.active.adapter.authRequired = false;
    this.active.keySource = metadata.source || 'manual';
    const accepted = await this.enableAuthenticatedTelemetry();
    if (!accepted) {
      this.active.adapter.apiKey = null;
      this.active.adapter.authRequired = true;
      this.stopPoller();
      return { ok: false, error: 'The key could not be verified. Check GET /props, /slots, and /metrics in Diagnostics.' };
    }
    this.active.keyAccepted = true;
    this.emit('connected', this.connectionView({ via: 'authenticated', ping: { ok: true } }));
    this.markUnauthenticated401Expected(true);
    this.emitStatus();
    return { ok: true };
  }

  clearApiKey() {
    if (!this.active) return;
    this.active.adapter.apiKey = null;
    this.active.adapter.authRequired = true;
    this.active.keyAccepted = false;
    this.stopPoller();
    this.markUnauthenticated401Expected(false);
    this.emit('connected', this.connectionView({ via: 'key-cleared', ping: { ok: false } }));
    this.emitStatus();
  }

  async enableAuthenticatedTelemetry() {
    if (!this.active?.adapter.apiKey) return false;
    const adapter = this.active.adapter;
    let propsAccepted = false;
    let propsRejected = false;
    if (typeof adapter.props !== 'function') {
      const started = Date.now();
      let result = await adapter.ping();
      if (result.status === 401 && await this.restoreKeyAfterUnauthorized()) result = await adapter.ping();
      const endpoint = adapter.kind === 'ollama' ? '/api/version' : '/v1/models';
      this.emitDiagnosticChanges([this.endpointDiagnostic(endpoint, { status: result.status, latencyMs: Date.now() - started, error: result.error }, 'authenticated engine check')]);
      if (result.ok) { this.active.keyAccepted = true; this.markUnauthenticated401Expected(true); }
      return !!result.ok;
    }
    if (typeof adapter.props === 'function') {
      let result = await adapter.props();
      if (result.status === 401 && await this.restoreKeyAfterUnauthorized()) result = await adapter.props();
      this.emitDiagnosticChanges([this.endpointDiagnostic('/props', result, 'authenticated model properties')]);
      if (result.ok) {
        propsAccepted = true;
        this.active.keyAccepted = true;
        this.markEngineReady();
        this.active.props = result.props;
        this.emit('engine-settings', { settings: this.active.info.settings || {}, settingsReason: this.active.info.settingsUnavailable || null, processPorts: this.active.info.processPorts || [], pid: this.active.info.pid, props: result.props, propsReason: null });
        if (result.props.model_alias) {
          this.active.model = result.props.model_alias;
          adapter.model = result.props.model_alias;
          if (!this.active.models.some((row) => row.name === result.props.model_alias)) this.active.models = [{ name: result.props.model_alias, running: true }];
        }
        if (result.props.model_path && (!this.modelInventory || this.modelInventory.filePath !== result.props.model_path)) {
          try { await this.loadModelFile(result.props.model_path, 'engine-props'); }
          catch (error) { this.emit('model-info', { source: '/props model_path', reason: `Could not read GGUF metadata from model_path: ${error.message}` }); }
        }
        this.emit('connected', this.connectionView({ via: 'authenticated-props', ping: { ok: true } }));
      } else {
        propsRejected = result.status === 401;
        this.emit('engine-settings', { settings: this.active.info.settings || {}, settingsReason: this.active.info.settingsUnavailable || null, processPorts: this.active.info.processPorts || [], pid: this.active.info.pid, props: null, propsReason: result.error || `GET /props returned HTTP ${result.status ?? 'no response'}` });
      }
    }
    if (typeof adapter.pollTelemetry !== 'function') return propsAccepted;
    if (!this.timers.telemetry) {
      const pollResult = await this.pollLlamaTelemetry();
      this.scheduleTelemetryPoll(this.lastTelemetryBusy ? 250 : 1000);
      if (propsAccepted || pollResult?.slots?.status === 200 || pollResult?.metrics?.status === 200) return true;
      if (propsRejected || pollResult?.slots?.status === 401 || pollResult?.metrics?.status === 401) return false;
      return false;
    }
    return propsAccepted;
  }

  endpointDiagnostic(pathname, result, label = '') {
    const port = this.active?.info?.port ?? null;
    const url = `${port ? `127.0.0.1:${port}` : 'engine'}${pathname}`;
    return { endpoint: url, host: '127.0.0.1', port, path: pathname, status: result.status ?? null, latencyMs: result.latencyMs ?? null, error: result.error || null, label, authenticated: !!this.active?.adapter?.apiKey };
  }

  emitDiagnosticChanges(rows = []) {
    const changed = [];
    for (const row of rows) {
      const normalized = { ...row, authenticated: row.authenticated ?? !!this.active?.adapter?.apiKey };
      normalized.needsKeyExpected = !normalized.authenticated && normalized.status === 401 && !!this.active?.adapter?.apiKey;
      this.probeLog.push({ ...normalized, probedAt: Date.now(), source: normalized.authenticated ? 'authenticated-poll' : 'process-scan' });
      const key = normalized.endpoint || normalized.path;
      if (JSON.stringify(this.diagnosticStates.get(key)) === JSON.stringify(normalized)) continue;
      this.diagnosticStates.set(key, normalized);
      changed.push(normalized);
    }
    if (changed.length) this.emit('diagnostic-endpoints', changed);
  }

  markUnauthenticated401Expected(accepted) {
    const changed = [];
    for (const [key, row] of this.diagnosticStates) {
      if (!row.authenticated && row.status === 401 && row.needsKeyExpected !== !!accepted) {
        const updated = { ...row, needsKeyExpected: !!accepted };
        this.diagnosticStates.set(key, updated);
        changed.push(updated);
      }
    }
    if (changed.length) this.emit('diagnostic-endpoints', changed);
  }

  async restoreKeyAfterUnauthorized() {
    const active = this.active;
    if (!active?.info?.keyRef || !this.keyProvider || this.keyRecoveryAttempted.has(active.info.keyRef)) return false;
    this.keyRecoveryAttempted.add(active.info.keyRef);
    try {
      const key = await this.keyProvider(active.info.keyRef, active.info, 'unauthorized');
      if (!key) return false;
      active.adapter.apiKey = key;
      active.adapter.authRequired = false;
      return true;
    } catch { return false; }
  }

  scheduleTelemetryPoll(delayMs) {
    if (this.timers.telemetry) clearTimeout(this.timers.telemetry);
    this.timers.telemetry = setTimeout(async () => {
      delete this.timers.telemetry;
      const started = performance.now();
      try { await this.pollLlamaTelemetry(); }
      catch { /* Next poll will retry after the adaptive delay. */ }
      finally {
        const durationMs = performance.now() - started;
        const cost = this.timerCosts.telemetry || (this.timerCosts.telemetry = { calls: 0, totalMs: 0, maxMs: 0, lastMs: 0 });
        cost.calls++; cost.totalMs += durationMs; cost.maxMs = Math.max(cost.maxMs, durationMs); cost.lastMs = durationMs;
        if (this.active && (!this.active.adapter.authRequired || this.active.adapter.apiKey) && (this.selfTestRun || this.active.adapter.apiKey || this.active.adapter.kind === 'strata')) this.scheduleTelemetryPoll(this.selfTestRun || this.lastTelemetryBusy ? 250 : 1000);
      }
    }, delayMs);
  }

  async pollLlamaTelemetry() {
    if (this.telemetryPromise) return this.telemetryPromise;
    this.telemetryPromise = this.performLlamaTelemetry().finally(() => { this.telemetryPromise = null; });
    return this.telemetryPromise;
  }

  async performLlamaTelemetry() {
    const active = this.active;
    if (!active || (active.adapter.authRequired && !active.adapter.apiKey) || typeof active.adapter.pollTelemetry !== 'function') return;
    let snapshot = await active.adapter.pollTelemetry();
    if (active !== this.active) return;
    if ((snapshot.slots.status === 401 || snapshot.metrics.status === 401) && await this.restoreKeyAfterUnauthorized()) {
      snapshot = await active.adapter.pollTelemetry();
    }
    const { slots, metrics } = snapshot;
    if (slots.status === 200) this.markEngineReady();
    const hostPort = `127.0.0.1:${active.info.port}`;
    const slotDiag = { endpoint: `${hostPort}/slots`, host: '127.0.0.1', port: active.info.port, path: '/slots', status: slots.status ?? null, latencyMs: slots.latencyMs, error: slots.error || null, authenticated: !!active.adapter.apiKey };
    const metricsDiag = { endpoint: `${hostPort}/metrics`, host: '127.0.0.1', port: active.info.port, path: '/metrics', status: metrics.status ?? null, latencyMs: metrics.latencyMs ?? null, error: metrics.error || null, authenticated: !!active.adapter.apiKey };
    this.emitDiagnosticChanges([slotDiag, metricsDiag]);
    const now = Date.now();
    const totals = metrics.metrics || null;
    const previousCounters = this.lastMetrics?.counters || null;
    const movement = this.metricDeltas(totals, now);
    if (this.selfTestRun) this.recordSelfTestPoll(slots.ok ? slots.slots || [] : [], now, { status: slots.status ?? null, error: slots.error || null });
    const slotSummary = slots.ok ? this.updateSlots(slots.slots || [], now, totals?.generatedTokens, totals, previousCounters) : [];
    this.lastSlotSummary = slotSummary;
    const strata = totals?.strata || null;
    const strataBusy = strata?.state === 'reading' || strata?.state === 'generating';
    const hasMovementCounters = !!totals && ['promptTokens', 'generatedTokens'].some((key) => totals[key] != null);
    const data = {
      at: now, slots: slotSummary, metricsTotals: totals, metricsDeltas: movement,
      strata,
      speedSource: (slotSummary.some((slot) => slot.processing) || strataBusy) ? 'live, from polling' : (this.flow?.completed || strata?.lastDecodeTps != null) ? 'final' : null,
      promptTps: slotSummary.some((slot) => slot.processing)
        ? ((slotSummary.find((slot) => slot.processing && slot.phase === 'prefill') || slotSummary.find((slot) => slot.processing))?.prefillTps ?? strata?.prefillTps ?? null)
        : (strata?.prefillTps ?? this.flow?.completed?.prefillTps ?? null),
      decodeTps: slotSummary.some((slot) => slot.processing)
        ? ((slotSummary.find((slot) => slot.processing && slot.phase === 'decode') || slotSummary.find((slot) => slot.processing))?.decodeTps ?? strata?.decodeTps ?? null)
        : (strata?.decodeTps ?? strata?.lastDecodeTps ?? this.flow?.completed?.decodeTps ?? null),
      cacheReuseTokens: totals?.cachedPromptTokens != null ? movement?.cachedPromptTokens : null,
      cacheReason: totals?.cachedPromptTokens == null
        ? (strata ? 'Strata /metrics did not report a prefix-cache reuse counter.' : 'This llama-server /metrics response does not expose a cached-prompt counter.')
        : null,
      idle: strata ? !strataBusy : (hasMovementCounters && !!movement && !movement.promptTokens && !movement.generatedTokens),
      metricsError: metrics.error || null, slotsError: slots.error || null,
    };
    this.lastTelemetryBusy = slotSummary.some((slot) => slot.processing) || strataBusy;
    this.emit('telemetry', data);
    if (movement && this.observationMode === 'light') {
      const moved = !!movement.promptTokens || !!movement.generatedTokens;
      this.latestRequestMetrics = {
        promptTps: movement.promptTps, decodeTps: movement.decodeTps,
        promptTokensSinceEngineStart: totals?.promptTokens ?? null,
        generatedTokensSinceEngineStart: totals?.generatedTokens ?? null,
        cachedPromptTokensSinceEngineStart: totals?.cachedPromptTokens ?? null,
        movement, idle: !moved, source: 'llama.cpp /metrics counter deltas',
      };
    }
    this.emit('flow', this.flow);
    await this.emitStats({ refreshCollectors: false });
    return snapshot;
  }

  metricDeltas(current, now) {
    if (!current) { this.lastMetrics = null; return null; }
    const previous = this.lastMetrics;
    this.lastMetrics = { at: now, counters: { promptTokens: current.promptTokens, generatedTokens: current.generatedTokens, promptSeconds: current.promptSeconds, decodeSeconds: current.decodeSeconds, cachedPromptTokens: current.cachedPromptTokens } };
    if (!previous) return { idle: true, promptTokens: 0, generatedTokens: 0, promptTps: null, decodeTps: null, cachedPromptTokens: null };
    const elapsed = (now - previous.at) / 1000;
    const delta = (key) => current[key] == null || previous.counters[key] == null || current[key] < previous.counters[key] ? null : current[key] - previous.counters[key];
    const promptTokens = delta('promptTokens');
    const generatedTokens = delta('generatedTokens');
    const promptSeconds = delta('promptSeconds');
    const decodeSeconds = delta('decodeSeconds');
    const cachedPromptTokens = delta('cachedPromptTokens');
    const rate = (count, seconds, wall) => count == null ? null : seconds > 0 ? count / seconds : wall > 0 && count > 0 ? count / wall : 0;
    return {
      promptTokens, generatedTokens, cachedPromptTokens,
      promptTps: rate(promptTokens, promptSeconds, elapsed), decodeTps: rate(generatedTokens, decodeSeconds, elapsed),
      idle: !promptTokens && !generatedTokens,
    };
  }

  updateSlots(slots, now, generatedTotal = null, metricsTotals = null, previousCounters = null) {
    const activeIds = new Set();
    const output = [];
    for (const slot of slots) {
      const id = String(slot.id ?? 'unknown');
      const taskId = slot.id_task ?? null;
      const promptTotal = finite(slot.n_prompt_tokens);
      const promptDone = finite(slot.n_prompt_tokens_processed);
      const decoded = finite(nextTokenState(slot)?.n_decoded ?? slot.n_decoded);
      const cached = finite(slot.n_prompt_tokens_cache ?? slot.n_prompt_tokens_cached);
      let state = this.slotStates.get(id) || { phase: 'idle', previousProcessing: false, taskId: null, promptDone: null, decoded: null, startedAt: null, maxDecoded: 0, maxPrompt: 0 };
      const resetCount = (state.promptDone != null && promptDone != null && promptDone < state.promptDone) || (state.decoded != null && decoded != null && decoded < state.decoded);
      const newTask = slot.is_processing && (!state.previousProcessing || taskId !== state.taskId || resetCount);
      if (newTask) {
        const baseline = previousCounters || metricsTotals || {};
        state = { ...state, phase: 'prefill', taskId, startedAt: now, maxDecoded: 0, maxPrompt: promptTotal || 0, maxCache: 0, startPredictedTotal: baseline.generatedTokens ?? generatedTotal, startMetrics: baseline, lastDecoded: decoded, lastPromptProcessed: promptDone, lastSampleAt: now };
        this.emit('request-flow', { type: 'started', slot: id, taskId, at: now, source: 'GET /slots' });
      }
      if (slot.is_processing) {
        activeIds.add(id);
        const elapsed = state.lastSampleAt != null ? Math.max(0, (now - state.lastSampleAt) / 1000) : 0;
        const decodedDelta = decoded != null && state.lastDecoded != null ? Math.max(0, decoded - state.lastDecoded) : null;
        const promptDelta = promptDone != null && state.lastPromptProcessed != null ? Math.max(0, promptDone - state.lastPromptProcessed) : null;
        const decodeTps = decodedDelta == null || elapsed <= 0 ? null : decodedDelta / elapsed;
        const prefillTps = promptDelta == null || elapsed <= 0 ? null : promptDelta / elapsed;
        state.maxDecoded = Math.max(state.maxDecoded || 0, decoded || 0);
        state.maxPrompt = Math.max(state.maxPrompt || 0, promptTotal || 0);
        state.maxCache = Math.max(state.maxCache || 0, cached || 0);
        const promptComplete = promptTotal != null && promptDone != null && promptDone >= promptTotal;
        if (decoded != null && decoded > 0 || promptComplete) state.phase = 'decode';
        else if (state.phase !== 'decode') state.phase = 'prefill';
        const decodeUnseen = state.phase === 'decode' && decoded == null;
        const progress = promptTotal > 0 && promptDone != null ? Math.max(0, Math.min(1, promptDone / promptTotal)) : null;
        const current = {
          id: slot.id, taskId, processing: true, phase: state.phase, phaseLabel: decodeUnseen ? 'Decode (n_decoded unseen)' : state.phase === 'decode' ? 'Decode' : 'Prefill', decodeUnseen, promptTokens: promptTotal, promptProcessed: promptDone,
          prefillProgress: state.phase === 'prefill' ? progress : null, generatedTokens: decoded, decodeTps, prefillTps, speedSource: 'live, from polling',
          cachedPromptTokens: cached, contextMax: finite(slot.n_ctx),
        };
        this.emit('request-flow', { type: 'progress', slot: id, taskId, phase: state.phase, promptProcessed: promptDone, promptTokens: promptTotal, progress: current.prefillProgress, generatedTokens: decoded, decodeTps });
        output.push(current);
        state = { ...state, lastDecoded: decoded, lastPromptProcessed: promptDone, lastSampleAt: now };
      } else if (state.previousProcessing) {
        let generatedTokens = state.maxDecoded > 0 ? state.maxDecoded : null;
        let generatedSource = generatedTokens != null ? 'slot n_decoded' : null;
        if (generatedTotal != null && state.startPredictedTotal != null && generatedTotal >= state.startPredictedTotal) {
          generatedTokens = generatedTotal - state.startPredictedTotal;
          generatedSource = 'exact, from counter';
        }
        const metricDelta = (key) => metricsTotals?.[key] != null && state.startMetrics?.[key] != null && metricsTotals[key] >= state.startMetrics[key] ? metricsTotals[key] - state.startMetrics[key] : null;
        const promptTokensDelta = metricDelta('promptTokens');
        const generatedTokensDelta = metricDelta('generatedTokens');
        const promptSecondsDelta = metricDelta('promptSeconds');
        const decodeSecondsDelta = metricDelta('decodeSeconds');
        const prefillTps = promptTokensDelta != null && promptSecondsDelta > 0 ? promptTokensDelta / promptSecondsDelta : null;
        const finalDecodeTokens = generatedTokensDelta ?? generatedTokens;
        const decodeTps = finalDecodeTokens != null && decodeSecondsDelta > 0 ? finalDecodeTokens / decodeSecondsDelta : null;
        const result = {
          type: 'completed', slot: id, taskId, durationMs: Math.max(0, now - (state.startedAt || now)),
          promptTokens: promptTotal > 0 ? promptTotal : state.maxPrompt || null,
          generatedTokens, generatedSource, prefillTps, decodeTps, speedSource: 'final',
          cacheTokens: cached > 0 ? cached : state.maxCache || null, source: 'GET /slots (adaptive 250 ms busy / 1 s idle polling)',
        };
        if (this.selfTestRun && this.selfTestRun.targetSlot === id) this.selfTestRun.finishedRequest = result;
        this.emit('request-flow', result);
        this.flow = { state: 'done', completed: result, selfTestId: this.selfTestRun?.id || null, source: result.source };
        state = { ...state, phase: 'idle', taskId, startedAt: null, previousProcessing: false, promptDone, decoded };
        this.slotStates.set(id, state);
        continue;
      }
      state = { ...state, previousProcessing: !!slot.is_processing, taskId, promptDone, decoded };
      this.slotStates.set(id, state);
      if (!slot.is_processing) output.push({ id: slot.id, taskId, processing: false, phase: 'idle', promptTokens: promptTotal, promptProcessed: promptDone, generatedTokens: decoded, cachedPromptTokens: cached, contextMax: finite(slot.n_ctx) });
    }
    for (const [id, state] of this.slotStates) if (!activeIds.has(id) && state.phase !== 'idle') this.slotStates.set(id, { ...state, phase: 'idle', previousProcessing: false });
    const busy = output.filter((x) => x.processing);
    if (busy.length) {
      const first = busy[0];
      const decoding = busy.filter((slot) => slot.phase === 'decode');
      const current = decoding[0] || first;
      this.flow = { state: decoding.length ? 'decode' : 'prefill', phaseLabel: current.phaseLabel, decodeUnseen: current.decodeUnseen, slotsBusy: busy.length, slotsTotal: output.length, progress: current.prefillProgress, promptProcessed: current.promptProcessed, promptTokens: current.promptTokens, decodeTps: current.decodeTps, selfTestId: this.selfTestRun?.id || null, source: 'GET /slots' };
    }
    else if (!this.flow?.completed) this.flow = { state: 'idle', slotsBusy: 0, slotsTotal: output.length, source: 'GET /slots' };
    return output;
  }
  recordSelfTestPoll(slots, now, result = {}) {
    const run = this.selfTestRun;
    if (!run) return;
    const rows = (slots || []).map((slot) => ({
      id: String(slot.id ?? 'unknown'), id_task: slot.id_task ?? null, is_processing: !!slot.is_processing,
      n_prompt_tokens_processed: finite(slot.n_prompt_tokens_processed),
      n_decoded: finite(nextTokenState(slot)?.n_decoded ?? slot.n_decoded),
    }));
    run.polls.push({ at: new Date(now).toISOString(), elapsedMs: now - run.requestStartedMs, status: result.status, error: result.error, slots: rows });
    if (run.polls.length > 1) run.pollIntervalMs = Math.max(run.pollIntervalMs, now - run.lastPollMs);
    run.lastPollMs = now;
    if (run.targetSlot == null) {
      const candidate = rows.find((slot) => slot.is_processing && !run.baselineBusySlots.has(slot.id));
      if (!candidate) return;
      run.targetSlot = candidate.id;
      run.targetTaskId = candidate.id_task;
      const raw = (slots || []).find((slot) => String(slot.id ?? 'unknown') === candidate.id);
      if (raw) run.busySlotSchema = { slot: candidate.id, fields: valueTypeSchema(raw) };
    }
    const target = rows.find((slot) => slot.id === run.targetSlot);
    if (!target) return;
    const promptTotal = finite((slots || []).find((slot) => String(slot.id ?? 'unknown') === run.targetSlot)?.n_prompt_tokens);
    const promptProcessed = target.n_prompt_tokens_processed;
    const phase = target.is_processing
      ? target.n_decoded != null && target.n_decoded > 0 || promptTotal != null && promptProcessed != null && promptProcessed >= promptTotal ? 'decode' : run.lastPhase === 'decode' ? 'decode' : 'prefill'
      : 'complete';
    if (target.is_processing && target.n_decoded != null) run.observedGeneratedTokens = Math.max(run.observedGeneratedTokens || 0, target.n_decoded);
    if (phase !== run.lastPhase) {
      run.phases.push({ phase, at: new Date(now).toISOString(), elapsedMs: now - run.requestStartedMs });
      run.lastPhase = phase;
      if (phase === 'decode') run.decodeStartedMs = now;
      if (phase === 'complete' && run.decodeStartedMs != null) run.decodeEndedMs = now;
    }
  }

  recordSelfTestRendered(id, phase, at = Date.now()) {
    const run = this.selfTestRun;
    if (!run || run.id !== id) return false;
    if (!['prefill', 'decode', 'complete'].includes(phase)) return false;
    if (!run.renderedPhases.some((row) => row.phase === phase)) run.renderedPhases.push({ phase, at: new Date(at).toISOString() });
    return true;
  }

  async runSelfTest() {
    const active = this.active;
    if (!active) return { ok: false, error: 'Select an engine first.' };
    if (active.info.kind !== 'llamacpp' || !active.info.apiResponding || (active.adapter.authRequired && !active.adapter.apiKey)) return { ok: false, error: 'Self-test requires a reachable llama.cpp engine with any required API key accepted.' };
    if (this.selfTestRun) return { ok: false, error: 'A self-test is already running.' };

    await this.pollLlamaTelemetry();
    const now = Date.now();
    const run = {
      id: `self-test-${now}`, requestStartedMs: now, requestStartedAt: new Date(now).toISOString(), requestFinishedAt: null,
      polls: [], chunks: [], phases: [], renderedPhases: [], lastPhase: 'idle', lastPollMs: now, pollIntervalMs: 0,
      targetSlot: null, targetTaskId: null, observedGeneratedTokens: null, decodeStartedMs: null, decodeEndedMs: null,
      baselineBusySlots: new Set((this.lastSlotSummary || []).filter((slot) => slot.processing).map((slot) => String(slot.id))),
      counterStart: this.lastMetrics?.counters?.generatedTokens ?? null,
    };
    this.selfTestRun = run;
    this.scheduleTelemetryPoll(0);
    const result = await this.runGeneration(buildSelfTestPrompt(), { temperature: 0, numPredict: 200, cachePrompt: false, ignoreEos: true, selfTest: true }, 'self-test');
    run.requestFinishedAt = new Date().toISOString();
    run.requestFinishedMs = Date.now();
    await this.pollLlamaTelemetry();
    const renderDeadline = Date.now() + 1200;
    while (Date.now() < renderDeadline && ['prefill', 'decode', 'complete'].some((phase) => run.phases.some((row) => row.phase === phase) && !run.renderedPhases.some((row) => row.phase === phase))) {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    const counterEnd = this.lastMetrics?.counters?.generatedTokens ?? null;
    const counterDelta = run.counterStart != null && counterEnd != null && counterEnd >= run.counterStart ? counterEnd - run.counterStart : null;
    const metrics = result.metrics || {};
    const report = {
      id: run.id, ok: result.ok,
      timeline: {
        requestStartedAt: run.requestStartedAt, requestFinishedAt: run.requestFinishedAt,
        polls: run.polls, chunks: run.chunks, phases: run.phases, renderedPhases: run.renderedPhases, busySlotSchema: run.busySlotSchema || null,
        observedDecodeMs: run.decodeStartedMs != null && run.decodeEndedMs != null ? run.decodeEndedMs - run.decodeStartedMs : null,
        engineTimings: {
          promptMs: finite(metrics.promptMs), predictedMs: finite(metrics.predictedMs ?? metrics.decodeMs),
          predictedPerSecond: finite(metrics.predictedPerSecond ?? metrics.decodeTps), generatedTokens: finite(metrics.generatedTokens),
          promptTokens: finite(metrics.promptTokens),
        },
        observedGeneratedTokens: run.observedGeneratedTokens, counterStart: run.counterStart, counterEnd, counterDelta,
        pollIntervalMs: run.pollIntervalMs || null, redrawAllowanceMs: 250, targetSlot: run.targetSlot, targetTaskId: run.targetTaskId,
        generatedSource: run.finishedRequest?.generatedSource || null,
      },
    };
    report.checks = evaluateSelfTest(report.timeline);
    report.timeline.checks = report.checks;
    report.timelineText = formatSelfTestTimeline(report);
    this.selfTestRun = null;
    this.lastSelfTest = report;
    this.emit('self-test', report);
    return { ok: result.ok, report };
  }

  async observe() { return this.emitStats(); }

  async runGeneration(prompt, opts = {}, via = 'app-request') {
    const adapter = this.active?.adapter;
    if (!adapter) return { ok: false, error: 'not connected' };
    this.flow = { state: 'request', startedAt: Date.now(), selfTestId: this.selfTestRun?.id || null, source: 'request-sent-by-visualizer' };
    this.emit('flow', this.flow);
    const numPredict = opts.numPredict ?? 24;
    const gen = await adapter.generate(prompt, { model: this.active.model || undefined, temperature: opts.temperature ?? this.params.temperature, topP: opts.topP ?? this.params.topP, topK: opts.topK ?? this.params.topK, numPredict, cachePrompt: opts.cachePrompt, ignoreEos: opts.ignoreEos, logprobs: true });
    if (!gen || gen?.error) {
      const error = gen?.error ? `generation: ${gen.error}` : 'engine refused generation';
      this.flow = { ...this.flow, state: 'error', error, source: 'engine-response' };
      this.emit('flow', this.flow);
      this.emit('run-end', { via, ok: false, error });
      return { ok: false, error };
    }
    this.emit('run', { via, model: this.active.model, numPredict });
    let chunks = 0;
    let finalMetrics = null;
    try {
      for await (const chunk of gen.stream) {
        if (this.selfTestRun) this.selfTestRun.chunks.push({ index: this.selfTestRun.chunks.length + 1, at: new Date().toISOString(), elapsedMs: Date.now() - this.selfTestRun.requestStartedMs });
        const ev = gen.event(chunk, 'engine-api') || {};
        if (ev.metrics) finalMetrics = { ...finalMetrics, ...ev.metrics };
        // Count output chunks without retaining or logging generated text. This
        // also prevents a model response from echoing a credential into logs.
        if (ev.text) chunks++;
      }
    } catch (error) {
      const safeError = String(error?.message || 'request failed').replace(/(bearer\s+)[^\s]+/ig, '$1[redacted]');
      this.flow = { ...this.flow, state: 'error', error: safeError, source: 'request-failed' };
      this.emit('flow', this.flow);
      this.emit('run-end', { via, ok: false, error: safeError });
      return { ok: false, error: safeError };
    }
    const promptTokens = finite(finalMetrics?.promptTokens);
    const generatedTokens = finite(finalMetrics?.generatedTokens);
    if (promptTokens !== null) this.sessionUsage.promptTokens += promptTokens;
    if (generatedTokens !== null) this.sessionUsage.generatedTokens += generatedTokens;
    const requestMetrics = { promptTokens, generatedTokens, promptTps: finite(finalMetrics?.promptTps), decodeTps: finite(finalMetrics?.decodeTps), promptMs: finite(finalMetrics?.promptMs), decodeMs: finite(finalMetrics?.decodeMs), predictedMs: finite(finalMetrics?.predictedMs ?? finalMetrics?.decodeMs), predictedPerSecond: finite(finalMetrics?.predictedPerSecond ?? finalMetrics?.decodeTps), source: finalMetrics ? 'engine-response' : 'unavailable-from-engine' };
    this.latestRequestMetrics = requestMetrics;
    this.flow = this.selfTestRun ? { ...this.flow, selfTestId: this.selfTestRun.id, source: 'Waiting for the observed slot to complete' } : { state: 'done', ...requestMetrics };
    this.emit('flow', this.flow);
    this.emit('run-end', { via, chunks, metrics: requestMetrics });
    await this.emitStats({ refreshCollectors: false });
    return { ok: true, chunks, metrics: requestMetrics };
  }

  async emitStats({ refreshCollectors = true } = {}) {
    const adapter = this.active?.adapter;
    const onTrigger = (row) => this.recordTrigger(row);
    const [gpu, battery, devices] = refreshCollectors ? await Promise.all([
      gpuInfo(false, { enabled: this.collectors.vram, onTrigger }),
      batteryPowerInfo({ enabled: this.collectors.battery, onTrigger }),
      deviceInfo({ enabled: this.collectors.devices, onTrigger }),
    ]) : [this.lastStats?.gpu ?? null, this.lastStats?.battery ?? null, this.lastStats?.devices ?? null];
    const stats = {
      tokensSession: this.sessionUsage.generatedTokens, promptTokensSession: this.sessionUsage.promptTokens,
      startedAt: this.startedAt, engine: this.active?.info?.label || null, model: this.active?.model || null,
      quant: this.modelInventory?.quant || null, request: this.latestRequestMetrics, flow: this.flow,
      observationMode: this.observationMode, gpu, mem: systemMemory({ enabled: this.collectors.ram }),
      battery, devices, timerCosts: { ...this.timerCosts }, rendererPerformance: this.rendererPerformance,
      proc: this.active?.info?.pid && this.collectors.processScan ? processMemory(this.active.info.pid, this.systemProcesses) : null,
      params: this.params, authRequired: !!adapter?.authRequired && !adapter?.apiKey,
      collectors: { safeMode: this.safeMode, ...this.collectors },
      unavailable: { context: 'No current context value is exposed without an authenticated /slots response.', vram: !this.collectors.vram ? 'VRAM collector is disabled.' : gpu ? null : 'No supported system GPU utility returned VRAM usage.', ram: !this.collectors.ram ? 'RAM collector is disabled.' : null, battery: this.collectors.battery ? null : 'Battery/power collector is disabled.', devices: this.collectors.devices ? null : 'Device enumeration is disabled.' },
    };
    this.lastStats = stats;
    this.emit('stats', stats);
    this.emitStatus(stats);
    return stats;
  }

  emitStatus(stats = {}) {
    const model = this.active?.model || 'model unavailable';
    const propType = this.active?.props?.model_ftype;
    const quant = this.modelInventory?.quant || (Number.isFinite(Number(propType)) ? GGUF_FILE_TYPES.get(Number(propType)) : propType) || 'unavailable';
    const line = this.active
      ? (this.active.info.loadingModel
        ? `Engine loading model · ${this.active.info.label} — PID ${this.active.info.pid} — port ${this.active.info.port}`
        : !this.active.info.apiResponding ? `Process found: ${this.active.info.label} — PID ${this.active.info.pid} — port ${this.active.info.port}; API did not respond (see Diagnostics)`
        : `${this.active.adapter.authRequired && !this.active.adapter.apiKey ? 'API key required · ' : 'Connected to: '}${this.active.info.label} — ${model} — quant ${quant} — port ${this.active.info.port}`
      )
      : `No LLM detected — ${this.engines.length ? `${this.engines.length} engine(s) found` : 'no matching engine process found'} (scan)`;
    this.statusLine = line;
    this.emit('status', { line, active: this.active?.info?.label || null, engines: this.engines, stats, authRequired: !!this.active?.adapter.authRequired && !this.active?.adapter.apiKey });
    return line;
  }

  setParams(p) { for (const key of ['temperature', 'topP', 'topK']) if (p[key] !== undefined && p[key] !== null) this.params[key] = Number(p[key]); this.emit('params', this.params); return this.params; }
  setObservationMode(mode) {
    const normalized = String(mode || '').toLowerCase();
    if (normalized === 'full') return { ok: false, mode: this.observationMode, reason: 'Full mode requires the future instrumented CUDA host.' };
    if (!['off', 'light'].includes(normalized)) return { ok: false, mode: this.observationMode, reason: 'Unknown observation mode.' };
    this.observationMode = normalized;
    this.emit('mode', { mode: normalized });
    void this.emitStats();
    return { ok: true, mode: normalized };
  }
  stopPoller() { if (this.timers.telemetry) clearInterval(this.timers.telemetry); delete this.timers.telemetry; }
  stop() { for (const timer of Object.values(this.timers)) if (timer) clearInterval(timer); this.timers = {}; this.running = false; }
  async viewState() {
    return {
      active: this.active ? this.connectionView({ via: 'state-snapshot', ping: { ok: !this.active.adapter.authRequired || !!this.active.adapter.apiKey } }) : null,
      inventory: this.modelInventory, flow: this.flow, status: this.statusLine, observationMode: this.observationMode,
      capabilities: this.active?.adapter?.capabilities || null, diagnostics: this.active?.info?.endpoints || [], triggerLog: this.triggerLog, collectors: { safeMode: this.safeMode, collectors: { ...this.collectors } }, timerCosts: this.timerCosts, rendererPerformance: this.rendererPerformance,
    };
  }
}

function finite(value) { const number = Number(value); return value == null || !Number.isFinite(number) || number < 0 ? null : number; }

export function evaluateSelfTest(timeline) {
  const phases = new Set((timeline.phases || []).map((row) => row.phase));
  const engine = timeline.engineTimings || {};
  const checks = [];
  const add = (id, label, pass, detail) => checks.push({ id, label, status: pass ? 'PASS' : 'FAIL', detail });
  add('phases', 'Prefill and Decode observed', phases.has('prefill') && phases.has('decode'), `observed: ${[...phases].join(', ') || 'none'}`);

  const observedDecodeMs = timeline.observedDecodeMs;
  const predictedMs = engine.predictedMs;
  const toleranceMs = Number.isFinite(predictedMs) ? Math.max(500, predictedMs * 0.15) : null;
  const decodeDifference = Number.isFinite(observedDecodeMs) && Number.isFinite(predictedMs) ? Math.abs(observedDecodeMs - predictedMs) : null;
  add('decode-duration', 'Decode duration vs predicted_ms', decodeDifference != null && decodeDifference <= toleranceMs,
    decodeDifference == null ? 'Observed decode duration or engine predicted_ms unavailable.' : `observed ${observedDecodeMs.toFixed(0)} ms; engine ${predictedMs.toFixed(0)} ms; difference ${decodeDifference.toFixed(0)} ms (limit ${toleranceMs.toFixed(0)} ms)`);

  const observed = timeline.observedGeneratedTokens;
  const engineCount = engine.generatedTokens;
  const counterDelta = timeline.counterDelta;
  const intervalMs = timeline.pollIntervalMs;
  const rate = engine.predictedPerSecond;
  const observedTolerance = Number.isFinite(rate) && Number.isFinite(intervalMs) ? Math.ceil(rate * intervalMs / 1000) + 1 : null;
  const observedWithinPoll = Number.isFinite(observed) && Number.isFinite(engineCount) && observedTolerance != null && Math.abs(observed - engineCount) <= observedTolerance;
  const counterStrict = Number.isFinite(engineCount) && Number.isFinite(counterDelta) && Math.abs(engineCount - counterDelta) <= 1;
  const countsAvailable = Number.isFinite(observed) && Number.isFinite(engineCount) && Number.isFinite(counterDelta) && observedTolerance != null;
  add('token-counts', 'Polled count tolerance; engine count equals counter delta within 1', observedWithinPoll && counterStrict,
    countsAvailable ? `observed ${observed}; engine ${engineCount}; tokens_predicted_total delta ${counterDelta}; observed tolerance ${observedTolerance}; engine/counter limit 1` : 'One or more generated-token counts, predicted_per_second, or poll interval were unavailable.');

  const phaseAt = Object.fromEntries((timeline.phases || []).map((row) => [row.phase, Date.parse(row.at)]));
  const renderedAt = Object.fromEntries((timeline.renderedPhases || []).map((row) => [row.phase, Date.parse(row.at)]));
  const observedTransitions = ['prefill', 'decode', 'complete'].map((phase) => renderedAt[phase] - phaseAt[phase]);
  const transitionBound = (timeline.pollIntervalMs || 250) + (timeline.redrawAllowanceMs || 250);
  const transitionsAvailable = ['prefill', 'decode', 'complete'].every((phase) => Number.isFinite(phaseAt[phase]) && Number.isFinite(renderedAt[phase]));
  const transitionPass = transitionsAvailable && observedTransitions.every((value) => Number.isFinite(value) && value >= 0 && value <= transitionBound);
  add('transition-latency', 'Phase transitions within poll + redraw', transitionPass,
    transitionsAvailable ? `max observed DOM render delay ${Math.max(...observedTransitions).toFixed(0)} ms; limit ${transitionBound.toFixed(0)} ms` : 'A polled phase transition or its rendered UI timestamp was not observed.');

  const exactLog = timeline.generatedSource === 'exact, from counter';
  const observedLog = timeline.generatedSource === 'slot n_decoded';
  add('observed-log', 'Finished request uses an observed or exact count', exactLog || observedLog,
    exactLog ? 'finished-request log source: exact, from counter' : observedLog ? 'finished-request log source: observed n_decoded' : `finished-request log source: ${timeline.generatedSource || 'not observed'}`);
  return checks;
}

export function formatSelfTestTimeline(report) {
  const timeline = { id: report.id, ok: report.ok, ...report.timeline };
  return `LLM Inference Visualizer self-test\n${JSON.stringify(timeline, null, 2)}\n`;
}

export { Hub };
export default Hub;
