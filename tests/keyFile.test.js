import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { consentMatches, maskPathSuffix, readKeyFile, stableEngineIdentity } from '../src/core/keyFile.js';

async function withTempDir(fn) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'iv-key-'));
  try { await fn(dir); } finally { await fs.rm(dir, { recursive: true, force: true }); }
}

test('reads an allowed regular key file without modifying it', async () => {
  await withTempDir(async (dir) => {
    const file = path.join(dir, 'server.key');
    const original = Buffer.from('fixture-api-key\n');
    await fs.writeFile(file, original);
    const before = await fs.readFile(file);
    assert.equal(await readKeyFile(file), 'fixture-api-key');
    assert.deepEqual(await fs.readFile(file), before);
  });
});

test('refuses directories and files of 4 KB or more', async () => {
  await withTempDir(async (dir) => {
    await assert.rejects(readKeyFile(dir), /regular file|non-symlink/i);
    const file = path.join(dir, 'large.key');
    await fs.writeFile(file, Buffer.alloc(4096, 65));
    await assert.rejects(readKeyFile(file), /smaller than 4 KB/i);
  });
});

test('forbidden action: refuses to follow a symlinked key file', async (t) => {
  await withTempDir(async (dir) => {
    const target = path.join(dir, 'real.key');
    const link = path.join(dir, 'linked.key');
    await fs.writeFile(target, 'fixture-api-key');
    try { await fs.symlink(target, link, 'file'); }
    catch (error) {
      if (['EPERM', 'EACCES', 'ENOTSUP'].includes(error.code)) return t.skip(`Symlink creation is unavailable: ${error.code}`);
      throw error;
    }
    await assert.rejects(readKeyFile(link), /non-symlink|link|regular file/i);
  });
});

test('stable consent identity binds engine type, executable path, and key-file path', () => {
  const first = stableEngineIdentity('llamacpp', 'C:\\LLAMA\\llama-server.exe', 'C:\\keys\\server.key');
  const same = stableEngineIdentity('LLAMACPP', 'c:\\llama\\LLAMA-SERVER.EXE', 'c:\\KEYS\\SERVER.KEY');
  const otherPath = stableEngineIdentity('llamacpp', 'C:\\LLAMA\\llama-server.exe', 'C:\\keys\\other.key');
  assert.equal(first, same);
  assert.notEqual(first, otherPath);
});

test('remembered consent matches the engine identity and permits fallback-path lookup', () => {
  const record = { engineType: 'llamacpp', executablePath: 'C:\\llama\\server.exe', keyFilePath: 'C:\\keys\\api.key' };
  assert.equal(consentMatches(record, { kind: 'llamacpp', executablePath: 'c:\\LLAMA\\SERVER.EXE', settings: {} }), true);
  assert.equal(consentMatches(record, { kind: 'llamacpp', executablePath: 'C:\\other\\server.exe', settings: {} }), false);
  assert.equal(consentMatches(record, { kind: 'llamacpp', executablePath: record.executablePath, settings: { apiKeyFile: 'C:\\keys\\different.key' } }), false);
});

test('confirmation path masks the key filename suffix', () => {
  assert.match(maskPathSuffix('C:\\keys\\production-token.key'), /pr••••\.key$/);
});
