// Opt-in guided updater for the sibling llama.cpp X-Ray server checkout.
// Never runs silently: only invoked when the user explicitly clicks Check / Update & Rebuild.
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { safeChildOptions } from '../../src/core/actions.js';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const DEFAULT_LLAMA_DIR = path.resolve(REPO_ROOT, '..', 'llama.cpp');
const DEFAULT_BUILD_DIR = path.join(DEFAULT_LLAMA_DIR, 'build-xray');
const DEFAULT_PATCH_FILE = path.join(REPO_ROOT, 'xray', 'xray.patch');
const VS_DEVSHELL = 'C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\Common7\\Tools\\Launch-VsDevShell.ps1';

function runStep(command, args, { cwd, env, onLog } = {}) {
  return new Promise((resolve) => {
    const child = spawn(command, args, safeChildOptions({ cwd, env: env || process.env, stdio: ['ignore', 'pipe', 'pipe'] }));
    let stdout = '';
    let stderr = '';
    child.stdout?.on('data', (chunk) => {
      const text = String(chunk || '');
      stdout += text;
      if (onLog) for (const line of text.split(/\r?\n/)) if (line.trim()) onLog(line.trim());
    });
    child.stderr?.on('data', (chunk) => {
      const text = String(chunk || '');
      stderr += text;
      if (onLog) for (const line of text.split(/\r?\n/)) if (line.trim()) onLog(line.trim());
    });
    child.once('error', (err) => resolve({ ok: false, code: -1, stdout, stderr: err.message }));
    child.once('close', (code) => resolve({ ok: code === 0, code: code ?? -1, stdout, stderr }));
  });
}

export async function checkLlamaCppUpdate({ repoDir = DEFAULT_LLAMA_DIR, runner = runStep } = {}) {
  try {
    await fs.access(path.join(repoDir, '.git'));
  } catch {
    return { ok: false, error: `llama.cpp git checkout not found at ${repoDir}.` };
  }
  const fetchRes = await runner('git', ['-C', repoDir, 'fetch', 'origin', 'master']);
  if (!fetchRes.ok) return { ok: false, error: 'git fetch origin master failed: ' + (fetchRes.stderr || 'unknown error').trim() };
  const headRes = await runner('git', ['-C', repoDir, 'rev-parse', 'HEAD']);
  const latestRes = await runner('git', ['-C', repoDir, 'rev-parse', 'origin/master']);
  const behindRes = await runner('git', ['-C', repoDir, 'rev-list', '--count', 'HEAD..origin/master']);
  if (!headRes.ok || !latestRes.ok) return { ok: false, error: 'Could not read git commit hashes.' };
  const currentCommit = headRes.stdout.trim();
  const latestCommit = latestRes.stdout.trim();
  const behind = Number(behindRes.stdout.trim()) || 0;
  return { ok: true, repoDir, currentCommit, latestCommit, behind, upToDate: behind === 0 };
}

export async function updateAndRebuildLlamaCpp({
  repoDir = DEFAULT_LLAMA_DIR,
  buildDir = DEFAULT_BUILD_DIR,
  patchFile = DEFAULT_PATCH_FILE,
  binaryPath = path.join(buildDir, 'bin', 'Release', 'llama-server.exe'),
  onLog = () => {},
  runner = runStep,
} = {}) {
  onLog('[updater] Checking llama.cpp checkout and X-Ray patch...');
  const status = await checkLlamaCppUpdate({ repoDir, runner });
  if (!status.ok) return status;

  try {
    await fs.access(patchFile);
  } catch {
    return { ok: false, error: `X-Ray patch file not found at ${patchFile}.` };
  }

  // 1. Back up current working binary before touching anything
  const binDir = path.dirname(binaryPath);
  for (const name of ['llama-server.exe', 'llama-server-impl.dll']) {
    const src = path.join(binDir, name);
    try {
      await fs.copyFile(src, src + '.bak');
      onLog(`[updater] Backed up ${name} -> ${name}.bak`);
    } catch { /* No existing binary yet. */ }
  }

  // Save current diff in case we need to roll back cleanly on a patch conflict
  const savedDiff = await runner('git', ['-C', repoDir, 'diff']);
  const prevCommit = status.currentCommit;

  const rollback = async (reason) => {
    onLog('[updater] Rolling back llama.cpp to previous commit ' + prevCommit.slice(0, 9) + '...');
    await runner('git', ['-C', repoDir, 'checkout', '--', '.']);
    await runner('git', ['-C', repoDir, 'checkout', prevCommit]);
    if (savedDiff.ok && savedDiff.stdout.trim()) {
      const tmpPatch = path.join(path.dirname(patchFile), '.rollback-tmp.patch');
      try {
        await fs.writeFile(tmpPatch, savedDiff.stdout, 'utf8');
        await runner('git', ['-C', repoDir, 'apply', tmpPatch]);
      } finally {
        await fs.rm(tmpPatch, { force: true }).catch(() => {});
      }
    }
    return { ok: false, rolledBack: true, error: reason };
  };

  // 2. Checkout latest origin/master and apply xray.patch
  onLog(`[updater] Updating llama.cpp ${prevCommit.slice(0, 9)} -> ${status.latestCommit.slice(0, 9)} (${status.behind} commits)...`);
  const cleanRes = await runner('git', ['-C', repoDir, 'checkout', '--', '.']);
  if (!cleanRes.ok) return rollback('Could not clean working tree before update.');

  const coRes = await runner('git', ['-C', repoDir, 'checkout', status.latestCommit]);
  if (!coRes.ok) return rollback('Could not check out latest llama.cpp commit.');

  const applyRes = await runner('git', ['-C', repoDir, 'apply', '--3way', patchFile], { onLog });
  if (!applyRes.ok) {
    return rollback('Upstream llama.cpp changed a patched line and xray.patch has a conflict. Your previous working build was restored.');
  }
  onLog('[updater] Applied xray.patch cleanly! Starting CUDA CMake rebuild...');

  // 3. Rebuild llama-server with Visual Studio 2022 DevShell + CUDA
  const psScript = [
    `& '${VS_DEVSHELL}' -Arch amd64 -HostArch amd64`,
    `cmake -S '${repoDir}' -B '${buildDir}' -G 'Visual Studio 17 2022' -A x64 -DGGML_CUDA=ON`,
    `if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }`,
    `cmake --build '${buildDir}' --config Release --target llama-server --parallel`,
    `exit $LASTEXITCODE`,
  ].join('; ');

  const buildRes = await runner('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', psScript], { onLog });
  if (!buildRes.ok) {
    return { ok: false, error: 'CUDA rebuild failed (see Diagnostics log). Previous binary backup is saved as llama-server.exe.bak.' };
  }

  onLog('[updater] Rebuild succeeded! llama-server.exe is up to date at ' + status.latestCommit.slice(0, 9));
  return { ok: true, previousCommit: prevCommit, latestCommit: status.latestCommit, behind: status.behind, binaryPath };
}

// Rebuild whatever llama.cpp checkout is currently on disk without fetching or touching Git.
export async function rebuildLocalLlamaCpp({
  repoDir = DEFAULT_LLAMA_DIR,
  buildDir = DEFAULT_BUILD_DIR,
  binaryPath = path.join(buildDir, 'bin', 'Release', 'llama-server.exe'),
  onLog = () => {},
  runner = runStep,
} = {}) {
  try {
    await fs.access(path.join(repoDir, 'CMakeLists.txt'));
  } catch {
    return { ok: false, error: `llama.cpp CMakeLists.txt not found at ${repoDir}.` };
  }
  const binDir = path.dirname(binaryPath);
  for (const name of ['llama-server.exe', 'llama-server-impl.dll']) {
    const src = path.join(binDir, name);
    try {
      await fs.copyFile(src, src + '.bak');
      onLog(`[rebuilder] Backed up ${name} -> ${name}.bak`);
    } catch {}
  }
  onLog(`[rebuilder] Rebuilding local llama.cpp checkout at ${repoDir} with CUDA...`);
  const psScript = [
    `& '${VS_DEVSHELL}' -Arch amd64 -HostArch amd64`,
    `cmake -S '${repoDir}' -B '${buildDir}' -G 'Visual Studio 17 2022' -A x64 -DGGML_CUDA=ON`,
    `if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }`,
    `cmake --build '${buildDir}' --config Release --target llama-server --parallel`,
    `exit $LASTEXITCODE`,
  ].join('; ');
  const buildRes = await runner('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', psScript], { onLog });
  if (!buildRes.ok) {
    return { ok: false, error: 'Local CUDA rebuild failed (see Diagnostics log).' };
  }
  onLog('[rebuilder] Local rebuild succeeded!');
  return { ok: true, binaryPath };
}
