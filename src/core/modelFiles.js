import os from 'node:os';
import path from 'node:path';
import { readdir, stat } from 'node:fs/promises';

const MAX_FILES = 250;
const MAX_VISITS = 20000;

export function modelSearchRoots(env = process.env, home = os.homedir()) {
  const roots = [
    path.join(home, '.lmstudio', 'models'),
    path.join(home, '.cache', 'huggingface', 'hub'),
    path.join(home, 'models'),
    path.join(home, 'Unsloth'),
  ];
  if (env.LOCALAPPDATA) roots.push(path.join(env.LOCALAPPDATA, 'Unsloth'));
  return [...new Set(roots)];
}

export async function discoverGgufFiles({ roots = modelSearchRoots(), maxFiles = MAX_FILES, maxVisits = MAX_VISITS, maxDepth = 8 } = {}) {
  const files = [];
  let visits = 0;
  const walk = async (dir, depth) => {
    if (depth > maxDepth || files.length >= maxFiles || visits >= maxVisits) return;
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      if (files.length >= maxFiles || visits >= maxVisits) break;
      visits++;
      const fullPath = path.join(dir, entry.name);
      if ((entry.isFile() || entry.isSymbolicLink()) && entry.name.toLowerCase().endsWith('.gguf')) {
        try { const info = await stat(fullPath); if (info.isFile()) files.push({ path: fullPath, name: entry.name, sizeBytes: info.size }); } catch { /* broken link or file disappeared during scan */ }
      } else if (entry.isDirectory() && !entry.name.startsWith('.git')) await walk(fullPath, depth + 1);
    }
  };
  for (const root of roots) {
    await walk(root, 0);
    if (files.length >= maxFiles || visits >= maxVisits) break;
  }
  return { files, capped: files.length >= maxFiles || visits >= maxVisits, roots };
}
