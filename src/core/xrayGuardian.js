import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';

let buffer = '';
let watched = null;
let cleanupTask = null;

function runTaskkill(pid) {
  return new Promise((resolve) => {
    let child;
    try {
      child = spawn('taskkill.exe', ['/PID', String(pid), '/T', '/F'], {
        shell: false, windowsHide: true, stdio: 'ignore',
      });
    } catch { resolve(); return; }
    const timer = setTimeout(() => { try { child.kill(); } catch {} resolve(); }, 8000);
    child.once('error', () => { clearTimeout(timer); resolve(); });
    child.once('close', () => { clearTimeout(timer); resolve(); });
  });
}

async function cleanup() {
  if (cleanupTask) return cleanupTask;
  cleanupTask = (async () => {
    const target = watched;
    watched = null;
    if (!target) return;
    if (process.platform === 'win32') await runTaskkill(target.pid);
    else { try { process.kill(target.pid, 'SIGTERM'); } catch {} }
    const base = path.basename(target.keyFile || '');
    if (/^xray-session-[a-f0-9-]+\.key$/i.test(base)) {
      try { await fs.unlink(target.keyFile); } catch {}
    }
  })();
  return cleanupTask;
}

function handleLine(line) {
  if (line === 'STOP') { void cleanup(); return; }
  try {
    const row = JSON.parse(line);
    if (Number.isInteger(Number(row.pid)) && Number(row.pid) > 0 && typeof row.keyFile === 'string') {
      watched = { pid: Number(row.pid), keyFile: row.keyFile };
    }
  } catch { /* Guardian protocol has no diagnostic payload to log. */ }
}

process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk) => {
  buffer += chunk;
  let index;
  while ((index = buffer.indexOf('\n')) >= 0) {
    const line = buffer.slice(0, index).trim();
    buffer = buffer.slice(index + 1);
    if (line) handleLine(line);
  }
});
process.stdin.on('end', () => { if (buffer.trim()) handleLine(buffer.trim()); void cleanup(); });
process.on('SIGTERM', () => { void cleanup(); });
process.on('uncaughtException', () => { void cleanup(); });
