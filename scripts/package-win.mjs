// Builds a clean, un-packed 1-folder portable Windows x64 release:
//   dist/LLM-Inference-Visualizer-win32-x64/
//     ├── LLM Inference Visualizer.exe
//     ├── LICENSE, THIRD_PARTY_LICENSES.txt, README.md, CHANGELOG.md, SHA256SUMS.txt
//     └── resources/
//         ├── app/   (src/, engines/, xray/, node_modules/three, package.json)
//         └── xray/  (patched llama-server.exe + ggml/llama DLLs + CUDA runtime DLLs)
//
// Usage:
//   npm run package:win                  (bundles sibling ..\llama.cpp\build-xray\bin\Release + CUDA DLLs)
//   node scripts/package-win.mjs --no-cuda-dlls   (smaller package if user already has CUDA Toolkit in PATH)

import crypto from 'node:crypto';
import fsSync from 'node:fs';
import { access, copyFile, cp, mkdir, readdir, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
if (process.platform !== 'win32') throw new Error('Build this portable package on Windows.');

const args = new Set(process.argv.slice(2));
const skipCudaDlls = args.has('--no-cuda-dlls');
const skipXray = args.has('--no-xray');

const pkg = JSON.parse(fsSync.readFileSync(path.join(root, 'package.json'), 'utf8'));
const electronDist = path.join(root, 'node_modules', 'electron', 'dist');
const output = path.join(root, 'dist', 'LLM-Inference-Visualizer-win32-x64');
const appDir = path.join(output, 'resources', 'app');
const xrayOutDir = path.join(output, 'resources', 'xray');
const appExe = path.join(output, 'LLM Inference Visualizer.exe');
const buildTimestamp = new Date().toISOString();
const exists = async (p) => { try { await access(p); return true; } catch { return false; } };

async function sha256File(filePath) {
  return await new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const stream = fsSync.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('end', () => resolve(hash.digest('hex')));
    stream.on('error', reject);
  });
}

async function findCudaRuntimeDlls() {
  const cudaPath = process.env.CUDA_PATH;
  if (!cudaPath) return [];
  const candidates = [path.join(cudaPath, 'bin', 'x64'), path.join(cudaPath, 'bin')];
  const found = [];
  const seen = new Set();
  for (const dir of candidates) {
    if (!(await exists(dir))) continue;
    const entries = await readdir(dir);
    for (const name of entries) {
      if (/^(cudart64|cublas64|cublasLt64)_\d+\.dll$/i.test(name) && !seen.has(name.toLowerCase())) {
        seen.add(name.toLowerCase());
        found.push(path.join(dir, name));
      }
    }
  }
  return found;
}

console.log(`Packaging ${pkg.name} v${pkg.version} (1-folder portable win32-x64)...`);
await rm(output, { recursive: true, force: true });
await mkdir(path.dirname(output), { recursive: true });

// 1. Copy clean Electron runtime and rename electron.exe
await cp(electronDist, output, { recursive: true });
const electronExe = path.join(output, 'electron.exe');
if (!(await exists(electronExe))) throw new Error(`Electron runtime not found in ${output}`);
await rename(electronExe, appExe);

// 2. Copy application source, modular engines, xray source/patch, and Three.js
await mkdir(appDir, { recursive: true });
await writeFile(path.join(root, 'src', 'renderer', 'build-info.js'), `export const BUILD_TIMESTAMP = ${JSON.stringify(buildTimestamp)};\n`);
await cp(path.join(root, 'src'), path.join(appDir, 'src'), { recursive: true });
await cp(path.join(root, 'engines'), path.join(appDir, 'engines'), { recursive: true });
if (await exists(path.join(root, 'xray'))) {
  await cp(path.join(root, 'xray'), path.join(appDir, 'xray'), { recursive: true });
}
await cp(path.join(root, 'node_modules', 'three'), path.join(appDir, 'node_modules', 'three'), { recursive: true });
await writeFile(path.join(appDir, 'package.json'), JSON.stringify({
  name: pkg.name,
  version: pkg.version,
  license: pkg.license || 'MIT',
  type: 'module',
  main: 'src/main/main.js',
}, null, 2) + '\n');

// 3. Copy top-level documentation, licenses, and optional dependency installer
for (const doc of ['LICENSE', 'THIRD_PARTY_LICENSES.txt', 'README.md', 'CHANGELOG.md']) {
  const srcDoc = path.join(root, doc);
  if (await exists(srcDoc)) await copyFile(srcDoc, path.join(output, doc));
}
const depInstaller = path.join(root, 'scripts', 'install-dependencies.ps1');
if (await exists(depInstaller)) {
  await copyFile(depInstaller, path.join(output, 'install-dependencies.ps1'));
}

// 4. Bundle patched llama-server.exe + ggml/llama DLLs (+ optional CUDA runtime DLLs) into resources/xray/
const xraySourceDir = path.resolve(root, '..', 'llama.cpp', 'build-xray', 'bin', 'Release');
const bundledBinaries = [appExe];
if (!skipXray && (await exists(path.join(xraySourceDir, 'llama-server.exe')))) {
  await mkdir(xrayOutDir, { recursive: true });
  const entries = await readdir(xraySourceDir);
  let count = 0;
  for (const name of entries) {
    if (name === 'llama-server.exe' || /\.dll$/i.test(name)) {
      const dst = path.join(xrayOutDir, name);
      await copyFile(path.join(xraySourceDir, name), dst);
      bundledBinaries.push(dst);
      count++;
    }
  }
  console.log(`Bundled ${count} X-Ray server binaries from ${xraySourceDir}`);

  if (!skipCudaDlls) {
    const cudaDlls = await findCudaRuntimeDlls();
    for (const srcDll of cudaDlls) {
      const dst = path.join(xrayOutDir, path.basename(srcDll));
      await copyFile(srcDll, dst);
      bundledBinaries.push(dst);
    }
    console.log(`Bundled ${cudaDlls.length} CUDA runtime DLL(s) into resources\\xray\\`);
  } else {
    console.log('Skipped CUDA runtime DLLs (--no-cuda-dlls).');
  }
} else {
  console.log('Notice: X-Ray server binary not bundled (not found or --no-xray). Attach mode still works.');
}

// 5. Generate SHA256SUMS.txt for all key release binaries
const sumLines = [];
for (const file of bundledBinaries) {
  const digest = await sha256File(file);
  const rel = path.relative(output, file).replace(/\\/g, '/');
  sumLines.push(`${digest}  ${rel}`);
}
await writeFile(path.join(output, 'SHA256SUMS.txt'), sumLines.join('\n') + '\n', 'utf8');

console.log(`Portable app created at ${output}`);
console.log(`Build timestamp: ${buildTimestamp}`);
console.log(`SHA256SUMS.txt written (${sumLines.length} entries).`);
