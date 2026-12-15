import { access, cp, mkdir, rename, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
if (process.platform !== 'win32') throw new Error('Build this portable package on Windows.');

const electronDist = path.join(root, 'node_modules', 'electron', 'dist');
const output = path.join(root, 'dist', 'LLM-Inference-Visualizer-win32-x64');
const appDir = path.join(output, 'resources', 'app');
const appExe = path.join(output, 'LLM Inference Visualizer.exe');
const buildTimestamp = new Date().toISOString();
const exists = async (p) => { try { await access(p); return true; } catch { return false; } };
await mkdir(path.dirname(output), { recursive: true });
if (!(await exists(output))) await cp(electronDist, output, { recursive: true });
if (!(await exists(appExe))) {
  const electronExe = path.join(output, 'electron.exe');
  if (!(await exists(electronExe))) throw new Error(`Electron runtime not found in ${output}`);
  await rename(electronExe, appExe);
}
await mkdir(appDir, { recursive: true });
await writeFile(path.join(root, 'src', 'renderer', 'build-info.js'), `export const BUILD_TIMESTAMP = ${JSON.stringify(buildTimestamp)};\n`);
await cp(path.join(root, 'src'), path.join(appDir, 'src'), { recursive: true });
await cp(path.join(root, 'node_modules', 'three'), path.join(appDir, 'node_modules', 'three'), { recursive: true });
await writeFile(path.join(appDir, 'package.json'), JSON.stringify({
  name: 'llm-inference-visualizer',
  version: '0.1.0',
  type: 'module',
  main: 'src/main/main.js',
}, null, 2) + '\n');
console.log(`Portable app created at ${output}`);
console.log(`Build timestamp: ${buildTimestamp}`);
