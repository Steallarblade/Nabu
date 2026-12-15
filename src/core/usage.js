// Resource sampling: GPU memory (nvidia-smi when present), system RAM, and the
// working set of the engine process we are watching.
import os from 'node:os';
import { normalize } from './util.js';
import { spawnAsyncSafe } from './actions.js';

const GPU_CACHE_MS = 3000;
let gpuCache = { at: 0, data: null, tool: null };

async function runTool(cmd, args, timeout = 2500, onTrigger = null, caller = 'usage.runTool') {
  try {
    const res = await spawnAsyncSafe(cmd, args, { timeout, encoding: 'utf8', windowsHide: true, shell: false, onTrigger, caller });
    const out = String(res.stdout || '');
    if (!out) return null;
    return out;
  } catch { return null; }
}

function parseCsvRows(text) {
  const rows = [];
  for (const line of String(text || '').split('\n')) {
    const t = line.trim();
    if (!t || t.startsWith('[')) continue;
    rows.push(t.split(',').map((x) => x.trim().replace(/^"|"$/g, '')));
  }
  return rows;
}

// nvidia-smi gives per-GPU used/total MiB; rocm-smi is tried when nvidia is absent.
export async function gpuInfo(force = false, options = {}) {
  if (!options.enabled) return null;
  if (!force && gpuCache.data && Date.now() - gpuCache.at < GPU_CACHE_MS) return gpuCache.data;
  gpuCache.at = Date.now();
  const csv = await runTool('nvidia-smi', ['--query-gpu=index,name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], 2500, options.onTrigger, 'usage.vram');
  if (csv) {
    const gpus = parseCsvRows(csv).filter((r) => r.length >= 5).map((r) => ({
      index: r[0], name: r[1], usedMiB: Number(r[2]), totalMiB: Number(r[3]), util: Number(r[4]),
    }));
    if (gpus.length) { gpuCache.tool = 'nvidia-smi'; gpuCache.data = gpus; return gpus; }
  }
  const roc = await runTool('rocm-smi', ['--showmeminfo', 'vram', '--json'], 2500, options.onTrigger, 'usage.vram');
  if (roc) {
    try {
      const j = JSON.parse(roc);
      const gpus = [];
      for (const key of Object.keys(j)) {
        const d = j[key] || {};
        const total = Number(d.Total || d.TotalCPU || 0), used = Number(d.CUR_USED || d.Used || 0);
        if (total > 0) gpus.push({ index: key, name: key, usedMiB: Math.round(used / 1048576), totalMiB: Math.round(total / 1048576), util: null });
      }
      if (gpus.length) { gpuCache.tool = 'rocm-smi'; gpuCache.data = gpus; return gpus; }
    } catch { /* not parseable */ }
  }
  gpuCache.tool = null; gpuCache.data = null;
  return null;
}

export function systemMemory(options = {}) {
  if (options.enabled === false) return null;
  return { total: os.totalmem(), free: os.freemem(), used: os.totalmem() - os.freemem(), platform: process.platform };
}

export async function batteryPowerInfo({ enabled = false, onTrigger } = {}) {
  if (!enabled) return null;
  if (process.platform !== 'win32') return { available: false, reason: 'Battery/power collector is only implemented on Windows.' };
  const output = await runTool('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', "$ErrorActionPreference='SilentlyContinue'; Get-CimInstance Win32_Battery | Select-Object EstimatedChargeRemaining,BatteryStatus | ConvertTo-Json -Compress"], 3000, onTrigger, 'usage.battery');
  if (!output) return { available: false, reason: 'No battery data was returned by Windows.' };
  try { const rows = JSON.parse(output); const first = Array.isArray(rows) ? rows[0] : rows; return first ? { available: true, chargePercent: Number(first.EstimatedChargeRemaining), status: Number(first.BatteryStatus) } : { available: false, reason: 'No battery device is present.' }; } catch { return { available: false, reason: 'Windows returned an unreadable battery status.' }; }
}

export async function deviceInfo({ enabled = false, onTrigger } = {}) {
  if (!enabled) return null;
  const output = await runTool('nvidia-smi', ['--query-gpu=index,name', '--format=csv,noheader'], 2500, onTrigger, 'usage.device-enumeration');
  if (!output) return { available: false, reason: 'No supported GPU device enumerator returned data.' };
  return { available: true, devices: parseCsvRows(output).filter((row) => row.length >= 2).map(([index, name]) => ({ index, name })) };
}

// Working set of a pid, in bytes. `procs` comes from detect.processList() so we do not
// shell out twice per tick.
export function processMemory(pid, procs) {
  if (!Number.isFinite(pid)) return null;
  for (const p of procs || []) if (Number(p.pid) === Number(pid)) return Number(p.workingSet);
  return null;
}

export function samplerInfo() {
  return { gpuTool: gpuCache.tool, gpus: gpuCache.data, systemMemory: systemMemory() };
}

export function hostnameish() { return normalize(os.hostname()); }
