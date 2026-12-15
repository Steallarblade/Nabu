import cp from 'node:child_process';
import path from 'node:path';

function emit(onTrigger, row) {
  try { onTrigger?.({ ...row, timestamp: new Date().toISOString() }); } catch { /* Diagnostics must not break the action. */ }
}

export function safeChildOptions(options = {}) {
  return { ...options, windowsHide: true, shell: false };
}

export function spawnAsyncSafe(command, args = [], options = {}) {
  const { onTrigger, caller = 'child_process.spawn', timeout = 10000, maxBuffer = 4 * 1024 * 1024, encoding = 'utf8', ...childOptions } = options;
  emit(onTrigger, { type: 'spawn', command: path.basename(String(command)), caller });
  return new Promise((resolve) => {
    let child;
    try { child = cp.spawn(command, args, safeChildOptions(childOptions)); }
    catch (error) { resolve({ status: null, stdout: '', stderr: '', error }); return; }
    const stdout = [], stderr = [];
    let stdoutBytes = 0, stderrBytes = 0, settled = false, timedOut = false;
    const finish = (result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      const decode = (chunks) => { const buffer = Buffer.concat(chunks); return encoding ? buffer.toString(encoding) : buffer; };
      resolve({ ...result, stdout: decode(stdout), stderr: decode(stderr), error: result.error || null });
    };
    const collect = (chunks, stream) => (chunk) => {
      const bytes = Buffer.byteLength(chunk);
      if (stdoutBytes + stderrBytes + bytes > maxBuffer) { child.kill(); finish({ status: null, error: new Error('child output exceeded maxBuffer') }); return; }
      chunks.push(Buffer.from(chunk));
      if (stream === 'stdout') stdoutBytes += bytes; else stderrBytes += bytes;
    };
    child.stdout?.on('data', collect(stdout, 'stdout'));
    child.stderr?.on('data', collect(stderr, 'stderr'));
    child.on('error', (error) => finish({ status: null, error }));
    child.on('close', (code, signal) => finish({ status: code, signal, error: timedOut ? new Error('child process timed out') : null }));
    const timer = setTimeout(() => { timedOut = true; child.kill(); }, timeout);
  });
}

export function spawnSafe(command, args = [], options = {}) {
  const { onTrigger, caller = 'child_process.spawn', ...childOptions } = options;
  emit(onTrigger, { type: 'spawn', command: path.basename(String(command)), caller });
  return cp.spawn(command, args, safeChildOptions(childOptions));
}

export function logOutbound(onTrigger, url, caller) {
  let target = 'unknown target';
  try {
    const parsed = new URL(String(url));
    target = `${parsed.host}${parsed.pathname}`;
  } catch { target = String(url).split(/[?#]/, 1)[0]; }
  emit(onTrigger, { type: 'probe', target, caller });
}

export function logShellAction(onTrigger, method, target, caller = `shell.${method}`) {
  const safeTarget = String(target || '').split(/[?#]/, 1)[0];
  emit(onTrigger, { type: 'shell', method, target: safeTarget, caller });
}

export { emit as emitAction };
