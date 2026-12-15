import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

export const llamacppXrayAdapter = {
  id: 'llamacpp-xray',
  name: 'llama.cpp (X-Ray Patched)',
  mode: 'xray',
  capabilities: {
    layers: true,
    vec_sample: true,
    lens: true,
    matmul: true,
    route: true,
    weight_heatmap: true,
    spec_decode: false,
  },
  defaultBinaryPath() {
    return path.resolve(ROOT, '..', 'llama.cpp', 'build-xray', 'bin', 'Release', 'llama-server.exe');
  },
  async checkBuildStatus(binaryPath = this.defaultBinaryPath()) {
    try {
      const stat = await fs.stat(binaryPath);
      return { built: stat.isFile(), binaryPath, canRebuild: true };
    } catch {
      return { built: false, binaryPath, canRebuild: true, reason: 'Patched llama-server.exe not found at expected path.' };
    }
  },
};
