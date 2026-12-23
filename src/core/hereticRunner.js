// Stage E3: Opt-in GUI wrapper for external Heretic (p-e-w/heretic) CLI ablation tool.
// Never bundles PyTorch or modifies .gguf files directly; spawns user's local heretic CLI
// cleanly with shell: false and streams progress back to the Electron UI.

import { spawn } from 'node:child_process';
import path from 'node:path';
import { safeChildOptions, spawnAsyncSafe } from './actions.js';
import { terminateProcessTree } from './xrayRuntime.js';

export async function checkHereticAvailable({ hereticBin = 'heretic', onTrigger } = {}) {
  const bin = String(hereticBin || 'heretic').trim() || 'heretic';
  const res = await spawnAsyncSafe(bin, ['--help'], {
    timeout: 8000, maxBuffer: 64 * 1024, windowsHide: true, shell: false,
    onTrigger, caller: 'heretic.check',
  });
  if (res.error) {
    return {
      ok: false,
      available: false,
      bin,
      reason: `Heretic CLI not found ("${bin}"). Install it via scripts/install-dependencies.ps1 -InstallHeretic or pip install heretic-llm.`,
    };
  }
  const firstLine = String(res.stdout || res.stderr || '').split(/\r?\n/).map((l) => l.trim()).find(Boolean) || 'heretic CLI detected';
  return { ok: true, available: true, bin, summary: firstLine.slice(0, 120) };
}

export function buildHereticArgs({ model, outputDir, trials = 50, batchSize = 0, device = 'auto' } = {}) {
  const cleanModel = String(model || '').trim();
  if (!cleanModel) throw new Error('Enter a Hugging Face model ID or local HF checkpoint folder.');
  if (cleanModel.startsWith('-')) throw new Error('Model ID or path cannot start with "-".');
  const args = [cleanModel];
  const cleanOut = String(outputDir || '').trim();
  if (cleanOut) args.push('--output-dir', path.resolve(cleanOut));
  const nTrials = Number(trials);
  if (Number.isInteger(nTrials) && nTrials >= 1 && nTrials <= 2000) {
    args.push('--n-trials', String(nTrials));
  }
  const bs = Number(batchSize);
  if (Number.isInteger(bs) && bs >= 1 && bs <= 512) {
    args.push('--batch-size', String(bs));
  }
  if (device && device !== 'auto' && /^[a-z0-9:_-]{1,16}$/i.test(String(device))) {
    args.push('--device', String(device));
  }
  return args;
}

export class HereticRunner {
  constructor({ onLog = () => {}, onStatus = () => {}, onTrigger = null } = {}) {
    this.onLog = onLog;
    this.onStatus = onStatus;
    this.onTrigger = onTrigger;
    this.child = null;
    this.logs = [];
  }

  appendLine(line) {
    const clean = String(line || '').replace(/\0/g, '').trimEnd().slice(0, 1024);
    if (!clean) return;
    this.logs.push(clean);
    if (this.logs.length > 200) this.logs.splice(0, this.logs.length - 200);
    this.onLog(clean, this.logs.slice(-80));
  }

  start(opts = {}) {
    if (this.child && this.child.exitCode == null) {
      return { ok: false, error: 'A Heretic run is already in progress.' };
    }
    const bin = String(opts.hereticBin || 'heretic').trim() || 'heretic';
    let args;
    try { args = buildHereticArgs(opts); }
    catch (err) { return { ok: false, error: err.message }; }

    this.logs = [];
    this.onStatus({ running: true, state: 'running', message: `Running ${bin} ${args[0]}…` });
    const child = spawn(bin, args, safeChildOptions({ windowsHide: true, shell: false, stdio: ['ignore', 'pipe', 'pipe'] }));
    this.child = child;

    const wire = (stream, tag) => {
      let buf = '';
      stream?.on('data', (chunk) => {
        buf += String(chunk || '');
        const lines = buf.split(/\r?\n/);
        buf = lines.pop() || '';
        for (const l of lines) this.appendLine(`[${tag}] ${l}`);
      });
      stream?.on('end', () => { if (buf.trim()) this.appendLine(`[${tag}] ${buf}`); });
    };
    wire(child.stdout, 'out');
    wire(child.stderr, 'err');

    child.on('error', (err) => {
      this.appendLine(`[error] ${err.message}`);
      this.child = null;
      this.onStatus({ running: false, state: 'error', message: `Heretic failed to launch: ${err.message}` });
    });
    child.on('close', (code) => {
      this.child = null;
      this.onStatus({
        running: false,
        state: code === 0 ? 'done' : 'exited',
        code,
        message: code === 0 ? 'Heretic run completed.' : `Heretic exited with code ${code ?? 'unknown'}.`,
      });
    });
    return { ok: true, pid: child.pid ?? null };
  }

  async stop() {
    if (!this.child || this.child.exitCode != null) return { ok: true };
    const pid = this.child.pid;
    this.child = null;
    if (pid) await terminateProcessTree(pid, { onTrigger: this.onTrigger });
    this.onStatus({ running: false, state: 'stopped', message: 'Heretic run stopped by user.' });
    return { ok: true };
  }
}
