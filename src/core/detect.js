// Process scoped engine discovery. A port is eligible for probing only when
// its owning PID belongs to a process tree whose executable/path/arguments
// identify a local inference engine.
import { spawnAsyncSafe, logOutbound } from './actions.js';
import { stableEngineIdentity } from './keyFile.js';

const SECRET_FLAGS = /(--api-key(?!-file))(?:\s+|=)(?:"[^"]*"|'[^']*'|\S+)/gi;
const engineHints = [
  ['ollama', /(?:^|[\\/\s])ollama(?:\.exe)?(?:[\\/\s]|$)|ollama serve/i],
  ['llamacpp', /llama[-_]server|llama\.cpp|llama-server/i],
  ['strata', /(?:^|[\\/\s])strata(?:[\\/\s.]|$)|stratus?\s+ai/i],
  ['lmstudio', /lm\s*studio|lmstudio|llmstudio/i],
  ['openai', /(?:--model(?:=|\s)|-m\s+|vllm|aphrodite| LocalAI)/i],
];

export function redactCommandLine(value = '') {
  return String(value).replace(SECRET_FLAGS, '$1 [REDACTED]');
}

export function parseEngineArgs(commandLine = '') {
  const tokens = String(commandLine).match(/"(?:[^"\\]|\\.)*"|'[^']*'|\S+/g) || [];
  const args = tokens.map((s) => s.replace(/^(?:"(.*)"|'(.*)')$/, (_, a, b) => a ?? b));
  const out = {};
  for (let i = 0; i < args.length; i++) {
    const token = args[i];
    const next = args[i + 1];
    const pair = (flag, key) => {
      if (token === flag && next != null) { out[key] = next; i++; return true; }
      if (token.startsWith(`${flag}=`)) { out[key] = token.slice(flag.length + 1); return true; }
      return false;
    };
    if (pair('-m', 'modelPath') || pair('--model', 'modelPath') || pair('--port', 'port') || pair('--parallel', 'parallel') || pair('-c', 'context') || pair('--alias', 'alias') || pair('--spec-type', 'specType')) continue;
    if (token === '--api-key') { out.inlineApiKeyProvided = true; if (next != null) i++; continue; }
    if (token.startsWith('--api-key=')) { out.inlineApiKeyProvided = true; continue; }
    if (pair('--api-key-file', 'apiKeyFile')) continue;
    if (['--flash-attn', '--metrics'].includes(token)) out[token] = true;
  }
  return out;
}

export function sanitizeProcess(row) {
  const rawLine = redactCommandLine(row.commandLine || row.commandline || '');
  const settings = { ...(row.settings || parseEngineArgs(rawLine)) };
  delete settings.apiKey;
  const identityHint = row.identityHint || engineHints.find(([, re]) => re.test(`${row.executablePath || row.path || ''} ${rawLine}`))?.[0] || null;
  const switches = [...rawLine.matchAll(/(?:^|\s)(--(?:flash-attn|metrics)|--(?:api-key-file|api-key)|--(?:model|port|parallel|alias|spec-type)|-m|-c)(?=\s|=)/gi)].map((m) => m[1]);
  const safeCommandLine = [...new Set(switches)].join(' ');
  return { name: row.name || row.processName || '', pid: Number(row.pid), parentPid: Number(row.parentPid || row.ppid || 0), executablePath: row.executablePath || row.path || '', identityHint, commandLine: safeCommandLine, workingSet: Number(row.workingSet || row.rss || 0), ports: [...new Set((row.ports || []).map(Number).filter((x) => x > 0))], settings, settingsUnavailable: row.settingsUnavailable || null };
}

const safeProcess = sanitizeProcess;

export async function processList({ onTrigger } = {}) {
  if (process.platform === 'win32') {
    const script = String.raw`$ErrorActionPreference='SilentlyContinue'; $rows=@(); $ports=@{}; netstat -ano -p tcp | ForEach-Object { if ($_ -match ':(\d+)\s+\S+\s+(LISTENING)\s+(\d+)\s*$') { $id=[int]$Matches[3]; if (!$ports.ContainsKey($id)) {$ports[$id]=@()}; $ports[$id]+=[int]$Matches[1] } }; try { Get-CimInstance Win32_Process -ErrorAction Stop | ForEach-Object { $cmd=[string]$_.CommandLine; $cmd=$cmd -replace '(--api-key(?!-file))(\s+|=)("[^"]*"|''[^'']*''|\S+)', '$1 [REDACTED]'; $rows += [pscustomobject]@{name=$_.Name;pid=$_.ProcessId;parentPid=$_.ParentProcessId;executablePath=$_.ExecutablePath;commandLine=$cmd;workingSet=$_.WorkingSetSize;ports=@($ports[[int]$_.ProcessId])} } } catch { $rows=@() }; if ($rows.Count -eq 0) { $rows=@(Get-Process | ForEach-Object { $exe=''; try { $exe=$_.MainModule.FileName } catch {}; [pscustomobject]@{name=$_.ProcessName;pid=$_.Id;parentPid=0;executablePath=$exe;commandLine='';workingSet=$_.WorkingSet64;ports=@($ports[[int]$_.Id])} }) }; ConvertTo-Json -InputObject @($rows) -Depth 4 -Compress`;
    const result = await spawnAsyncSafe('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', script], { encoding: 'utf8', timeout: 12000, windowsHide: true, shell: false, onTrigger, caller: 'detect.processList' });
    try { const parsed = JSON.parse(result.stdout || '[]'); return (Array.isArray(parsed) ? parsed : [parsed]).map(safeProcess); } catch { return []; }
  }
  const [ps, listening] = await Promise.all([
    spawnAsyncSafe('ps', ['-eo', 'pid=,ppid=,comm=,rss=,args='], { encoding: 'utf8', timeout: 5000, windowsHide: true, shell: false, onTrigger, caller: 'detect.processList' }),
    spawnAsyncSafe('ss', ['-ltnp'], { encoding: 'utf8', timeout: 5000, windowsHide: true, shell: false, onTrigger, caller: 'detect.listeningPorts' }),
  ]);
  const portsByPid = new Map();
  for (const match of String(listening.stdout || '').matchAll(/:(\d+)\s+.*?pid=(\d+)/g)) { const pid = Number(match[2]); portsByPid.set(pid, [...(portsByPid.get(pid) || []), Number(match[1])]); }
  return String(ps.stdout || '').split('\n').map((line) => {
    const m = /^\s*(\d+)\s+(\d+)\s+(\S+)\s+(\d+)\s+(.+)$/.exec(line); if (!m) return null;
    return safeProcess({ pid: m[1], parentPid: m[2], name: m[3], workingSet: Number(m[4]) * 1024, commandLine: m[5], executablePath: m[5].trim().split(/\s+/, 1)[0], ports: portsByPid.get(Number(m[1])) || [] });
  }).filter(Boolean);
}

function inferKind(processes) {
  for (const p of processes) if (p.identityHint) return p.identityHint;
  const text = processes.map((p) => `${p.executablePath} ${p.commandLine} ${p.settings?.modelPath ? '--model' : ''}`).join('\n');
  for (const [kind, re] of engineHints) if (re.test(text)) return kind;
  return null;
}
function roleFor(p, kind) {
  const t = `${p.executablePath} ${p.commandLine}`.toLowerCase();
  if (/(worker|runner|llama-server|ollama serve|vllm|inference)/.test(t)) return 'engine';
  if (/(control|api|server)/.test(t)) return 'control server';
  if (/(harness|agent|strata)/.test(t)) return 'harness';
  return kind ? 'component' : 'unknown listener';
}

function installRootFor(processes, fallbackKind, fallbackPid) {
  for (const p of processes) {
    const parts = String(p.executablePath || '').split(/[\\/]/).filter(Boolean);
    const marker = parts.findIndex((part) => /^(strata|lm studio|lmstudio|ollama|llama\.cpp|llama-server)$/i.test(part.replace(/\.exe$/i, '')));
    if (marker >= 0) return parts.slice(0, marker + 1).join('/');
  }
  const path = processes.find((p) => p.executablePath)?.executablePath;
  return path ? String(path).split(/[\\/]/).slice(0, -1).join('/') : `${fallbackKind}:${fallbackPid}`;
}

export function groupEngineProcesses(input = []) {
  const processes = input.map(safeProcess);
  const byPid = new Map(processes.map((p) => [p.pid, p]));
  const children = new Map();
  for (const p of processes) children.set(p.parentPid, [...(children.get(p.parentPid) || []), p]);
  const seeds = processes.filter((p) => inferKind([p]));
  const groups = [];
  const used = new Set();
  for (const seed of seeds) {
    if (used.has(seed.pid)) continue;
    const tree = [], stack = [seed];
    while (stack.length) { const p = stack.pop(); if (!p || used.has(p.pid)) continue; used.add(p.pid); tree.push(p); stack.push(...(children.get(p.pid) || [])); }
    const kind = inferKind(tree) || inferKind([seed]);
    const portProcesses = tree.filter((p) => p.ports.length);
    if (!portProcesses.length) continue;
    const installRoot = installRootFor(tree, kind, seed.pid);
    groups.push({ kind, installRoot, rootPid: seed.pid, processes: tree, components: portProcesses.map((p) => ({ pid: p.pid, processName: p.name, executablePath: p.executablePath, role: roleFor(p, kind), ports: p.ports })) });
  }
  return groups;
}

async function probeEndpoint(port, pathname, probe, onTrigger) {
  const url = `http://127.0.0.1:${port}${pathname}`;
  logOutbound(onTrigger, url, 'detect.scan');
  const started = Date.now();
  try {
    const result = probe ? await probe(port, pathname) : await fetchProbe(url);
    return { endpoint: `127.0.0.1:${port}${pathname}`, host: '127.0.0.1', port, path: pathname, status: result.status ?? null, latencyMs: result.latencyMs ?? Date.now() - started, ok: !!result.ok, error: result.error || null, data: result.data ?? null };
  } catch (error) { return { endpoint: `127.0.0.1:${port}${pathname}`, host: '127.0.0.1', port, path: pathname, status: null, latencyMs: Date.now() - started, ok: false, error: String(error?.code || error?.message || error), data: null }; }
}
async function fetchProbe(url) {
  const started = Date.now();
  try { const response = await fetch(url, { signal: AbortSignal.timeout(1800) }); let data = null; try { data = await response.json(); } catch { /* non-JSON response */ } return { ok: response.ok, status: response.status, error: response.ok ? null : response.status === 401 ? 'API key required' : `HTTP ${response.status} ${response.statusText}`, latencyMs: Date.now() - started, data }; }
  catch (error) { return { ok: false, status: null, error: String(error?.cause?.code || error?.code || error?.message || 'connection failed'), latencyMs: Date.now() - started }; }
}

export async function scan({ processes: processSnapshot, probe, onTrigger, knownEngines = [], forceProbe = false } = {}) {
  const processes = (processSnapshot || await processList({ onTrigger })).map(safeProcess);
  const eligible = groupEngineProcesses(processes);
  const engines = [], diagnostics = [];
  for (const group of eligible) {
    const portRows = [];
    const rootPath = String(group.processes.find((process) => Number(process.pid) === Number(group.rootPid))?.executablePath || '').toLowerCase();
    const known = !forceProbe && knownEngines.find((engine) => engine.kind === group.kind && Number(engine.pid) === Number(group.rootPid) &&
      (String(engine.executablePath || '').toLowerCase() === rootPath || group.processes.some((process) => String(process.executablePath || '').toLowerCase() === String(engine.executablePath || '').toLowerCase())) &&
      (engine.settings?.modelPath || '') === (group.processes.find((p) => p.settings?.modelPath)?.settings?.modelPath || ''));
    for (const component of group.components) for (const port of component.ports) {
      const paths = group.kind === 'ollama' ? ['/health', '/props', '/v1/models', '/api/version', '/api/tags'] : ['/health', '/props', '/v1/models'];
      const componentPath = String(component.executablePath || '').toLowerCase();
      const knownComponent = known?.components?.find((item) => Number(item.pid) === Number(component.pid) && String(item.executablePath || '').toLowerCase() === componentPath && Number(item.port) === Number(port));
      const cachedRows = knownComponent ? (known.endpoints || []).filter((row) => Number(row.port) === Number(port)) : [];
      const rows = known?.ready && knownComponent && cachedRows.length >= paths.length
        ? cachedRows.map((row) => ({ ...row, cached: true }))
        : cachedRows.length >= paths.length
        ? cachedRows.map((row) => ({ ...row, cached: true }))
        : await Promise.all(paths.map((pathname) => cachedRows.find((row) => row.path === pathname) ? ({ ...cachedRows.find((row) => row.path === pathname), cached: true }) : probeEndpoint(port, pathname, probe, onTrigger)));
      diagnostics.push(...rows);
      const modelsResponse = rows.find((r) => r.path === '/v1/models');
      const modelRows = modelsResponse?.data?.data || modelsResponse?.data?.models || rows.find((r) => r.path === '/api/tags')?.data?.models || [];
      const responding = !!known?.ready || rows.some((r) => r.status != null && r.status !== 404);
      const isApi = group.kind !== 'openai' || modelsResponse?.status === 200 || rows.some((r) => r.path === '/health' && r.status === 200) || rows.some((r) => r.status === 401);
      if (!isApi) continue;
      portRows.push({ component, port, rows, modelsResponse, models: Array.isArray(modelRows) ? modelRows : [], responding });
    }
    if (!portRows.length) continue;
    const accepted = portRows.filter((r) => r.responding);
    const primary = accepted.find((r) => r.modelsResponse?.status === 200) || accepted[0] || portRows[0];
    const tagModels = primary.rows.find((r) => r.path === '/api/tags')?.data?.models || [];
    const models = (primary.models.length ? primary.models : tagModels).map((m) => ({ name: m.id || m.name || m.model })).filter((m) => m.name);
    const props = primary.rows.find((r) => r.path === '/props');
    const settings = group.processes.find((p) => Object.keys(p.settings || {}).length)?.settings || {};
    const executablePath = primary.component.executablePath || group.processes.find((p) => p.pid === group.rootPid)?.executablePath || '';
    const id = `${group.kind}:${group.rootPid}:${primary.port}`;
    const healthLoading = portRows.some((row) => row.rows.some((endpoint) => endpoint.path === '/health' && endpoint.status === 503));
    engines.push({ id, kind: group.kind, loadingModel: !known?.ready && healthLoading, ready: !!known?.ready, label: group.kind === 'openai' ? 'OpenAI-compatible server, source unknown' : ({ llamacpp: 'llama.cpp', lmstudio: 'LM Studio', ollama: 'Ollama', strata: 'Strata' }[group.kind] || group.kind), port: primary.port, baseUrl: `http://127.0.0.1:${primary.port}`, pid: group.rootPid, processName: primary.component.processName, executablePath, installRoot: group.installRoot, components: group.components.flatMap((c) => c.ports.map((port) => { const row = portRows.find((r) => r.component.pid === c.pid && r.port === port); const code = row?.rows.find((x) => x.status != null)?.status; const reason = row?.rows.find((x) => x.error)?.error; return { pid: c.pid, processName: c.processName, executablePath: c.executablePath, role: c.role, port, status: code != null ? `HTTP ${code}` : reason || 'no response' }; })), processPorts: group.components.flatMap((c) => c.ports.map((port) => ({ pid: c.pid, port, role: c.role }))), apiResponding: accepted.length > 0, authRequired: portRows.some((r) => r.rows.some((e) => e.status === 401)), models, modelListState: models.length ? null : primary.modelsResponse?.status === 200 ? 'reachable, no models listed' : null, settings, settingsUnavailable: settings.modelPath ? null : 'Engine command line did not expose -m/--model.', endpoints: diagnostics.filter((d) => portRows.some((r) => r.port === d.port)), via: 'process-tree-scan', keyRef: stableEngineIdentity(group.kind, executablePath, settings.apiKeyFile) });
  }
  return { engines, processes, diagnostics };
}

