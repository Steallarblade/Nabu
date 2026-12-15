import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { readGguf } from '../src/core/gguf.js';

const u32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
const u64 = (n) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
const str = (s) => { const b = Buffer.from(s, 'utf8'); return Buffer.concat([u64(b.length), b]); };
const kvString = (key, value) => Buffer.concat([str(key), u32(8), str(value)]);
const kvU32 = (key, value) => Buffer.concat([str(key), u32(4), u32(value)]);
const tensor = (name, shape, type) => Buffer.concat([str(name), u32(shape.length), ...shape.map(u64), u32(type), u64(0)]);

async function withFixture(data, fn) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'iv-gguf-'));
  const file = path.join(dir, 'fixture.gguf');
  try { await fs.writeFile(file, data); return await fn(file); }
  finally { await fs.rm(dir, { recursive: true, force: true }); }
}

test('reads GGUF metadata and inventories tensor shapes by block', async () => {
  const metadata = [
    kvString('general.architecture', 'llama'), kvString('general.name', 'Fixture Model'),
    kvU32('llama.block_count', 2), kvU32('llama.embedding_length', 64),
    Buffer.concat([str('tokenizer.ggml.tokens'), u32(9), u32(8), u64(2), str('a'), str('b')]),
  ];
  const tensors = [
    tensor('token_embd.weight', [64, 256], 1),
    tensor('blk.0.attn_q.weight', [64, 64], 2),
    tensor('blk.1.ffn_up.weight', [64, 128], 12),
    tensor('adapter.unknown.weight', [2], 0),
  ];
  const header = Buffer.concat([Buffer.from('GGUF'), u32(3), u64(tensors.length), u64(metadata.length), ...metadata, ...tensors]);
  await withFixture(header, async (file) => {
    const before = await fs.readFile(file);
    const info = await readGguf(file);
    assert.equal(info.architecture, 'llama');
    assert.equal(info.name, 'Fixture Model');
    assert.equal(info.layerCount, 2);
    assert.equal(info.tensorCount, 4);
    assert.deepEqual(info.layers.find((x) => x.index === 1).tensors[0].shape, [64, 128]);
    assert.equal(info.layers.find((x) => x.index === 1).tensors[0].type, 'Q4_K');
    assert.equal(info.layers.at(-1).label, 'Other tensors');
    assert.equal(info.capabilities.activations, 'not-available-without-engine-hook');
    assert.deepEqual(await fs.readFile(file), before, 'GGUF metadata inspection leaves model bytes unchanged');
  });
});

test('rejects files that are not GGUF', async () => {
  await withFixture(Buffer.from('NOPE'), async (file) => {
    await assert.rejects(readGguf(file), /not GGUF/);
  });
});
