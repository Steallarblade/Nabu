import fs from 'node:fs/promises';
import path from 'node:path';

const TYPE_NAMES = [
  'F32', 'F16', 'Q4_0', 'Q4_1', 'Q4_2 (removed)', 'Q4_3 (removed)', 'Q5_0', 'Q5_1',
  'Q8_0', 'Q8_1', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K', 'Q8_K',
  'IQ2_XXS', 'IQ2_XS', 'IQ3_XXS', 'IQ1_S', 'IQ4_NL', 'IQ3_S', 'IQ2_S', 'IQ4_XS',
  'I8', 'I16', 'I32', 'I64', 'F64', 'IQ1_M', 'BF16',
  'GGML type 31', 'GGML type 32', 'GGML type 33', 'TQ1_0', 'TQ2_0',
  'GGML type 36', 'GGML type 37', 'GGML type 38', 'MXFP4', 'NVFP4', 'Q1_0', 'Q2_0', 'F8_E4M3',
];
const SCALAR_SIZE = new Map([[0, 1], [1, 1], [2, 2], [3, 2], [4, 4], [5, 4], [6, 4], [7, 1], [10, 8], [11, 8], [12, 8]]);
const MAX_ITEMS = 1_000_000;
const MAX_STRING_BYTES = 64 * 1024 * 1024;

function checkedNumber(value, label, max = Number.MAX_SAFE_INTEGER) {
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number < 0 || number > max) throw new Error(`Invalid ${label} in GGUF header`);
  return number;
}

export async function readGguf(filePath) {
  if (path.extname(String(filePath || '')).toLowerCase() !== '.gguf') throw new Error('Model metadata reads are restricted to .gguf files');
  const handle = await fs.open(filePath, 'r');
  const stat = await handle.stat();
  let offset = 0n;
  const fileSize = BigInt(stat.size);
  const READ_AHEAD = 64 * 1024;
  let cache = Buffer.alloc(0);
  let cacheStart = -1n;
  const read = async (size) => {
    const n = checkedNumber(size, 'read size', MAX_STRING_BYTES);
    if (offset + BigInt(n) > fileSize) throw new Error('GGUF ended before its metadata was complete');
    let data;
    if (offset >= cacheStart && offset + BigInt(n) <= cacheStart + BigInt(cache.length)) {
      const start = Number(offset - cacheStart);
      data = cache.subarray(start, start + n);
    } else if (n <= READ_AHEAD) {
      const want = Math.min(READ_AHEAD, Number(fileSize - offset));
      cache = Buffer.alloc(want);
      const { bytesRead } = await handle.read(cache, 0, want, Number(offset));
      if (bytesRead < n) throw new Error('GGUF ended before its metadata was complete');
      cache = cache.subarray(0, bytesRead);
      cacheStart = offset;
      data = cache.subarray(0, n);
    } else {
      data = Buffer.alloc(n);
      const { bytesRead } = await handle.read(data, 0, n, Number(offset));
      if (bytesRead !== n) throw new Error('GGUF ended before its metadata was complete');
      cache = Buffer.alloc(0); cacheStart = -1n;
    }
    offset += BigInt(n);
    return data;
  };
  const skip = (size) => {
    const n = typeof size === 'bigint' ? size : BigInt(size);
    if (n < 0n || offset + n > fileSize) throw new Error('GGUF metadata points past the end of the file');
    offset += n;
  };
  const u32 = async () => (await read(4)).readUInt32LE(0);
  const u64 = async () => (await read(8)).readBigUInt64LE(0);
  const string = async () => {
    const length = checkedNumber(await u64(), 'string length', MAX_STRING_BYTES);
    return (await read(length)).toString('utf8');
  };
  const skipValue = async (type) => {
    if (type === 8) { const length = await u64(); skip(length); return; }
    if (type !== 9) {
      const size = SCALAR_SIZE.get(type);
      if (!size) throw new Error(`Unsupported GGUF metadata type ${type}`);
      skip(size); return;
    }
    const elementType = await u32();
    const count = checkedNumber(await u64(), 'array length', MAX_ITEMS * 1024);
    if (elementType === 8) {
      for (let i = 0; i < count; i++) { const size = await u64(); skip(size); }
      return;
    }
    const size = SCALAR_SIZE.get(elementType);
    if (!size) throw new Error(`Unsupported GGUF array element type ${elementType}`);
    skip(BigInt(size) * BigInt(count));
  };
  const scalar = async (type) => {
    if (type === 8) return string();
    const size = SCALAR_SIZE.get(type);
    if (!size) { await skipValue(type); return undefined; }
    const b = await read(size);
    switch (type) {
      case 0: return b.readUInt8(0);
      case 1: return b.readInt8(0);
      case 2: return b.readUInt16LE(0);
      case 3: return b.readInt16LE(0);
      case 4: return b.readUInt32LE(0);
      case 5: return b.readInt32LE(0);
      case 6: return b.readFloatLE(0);
      case 7: return b.readInt8(0) !== 0;
      case 10: return Number(b.readBigUInt64LE(0));
      case 11: return Number(b.readBigInt64LE(0));
      case 12: return b.readDoubleLE(0);
      default: return undefined;
    }
  };
  try {
    const magic = (await read(4)).toString('ascii');
    if (magic !== 'GGUF') throw new Error('This file is not GGUF');
    const version = await u32();
    if (version < 2 || version > 3) throw new Error(`Unsupported GGUF version ${version}`);
    const tensorCount = checkedNumber(await u64(), 'tensor count', MAX_ITEMS);
    const kvCount = checkedNumber(await u64(), 'metadata count', MAX_ITEMS);
    const metadata = {};
    for (let i = 0; i < kvCount; i++) {
      const key = await string();
      const type = await u32();
      const value = type === 9 ? (await skipValue(type), undefined) : await scalar(type);
      if (value !== undefined && (key === 'general.architecture' || key === 'general.name' || key === 'general.file_type' || key.endsWith('.block_count') || key.endsWith('.embedding_length') || key.endsWith('.context_length') || key.endsWith('.expert_count') || key.endsWith('.expert_used_count'))) metadata[key] = value;
    }

    const tensors = [];
    for (let i = 0; i < tensorCount; i++) {
      const name = await string();
      const dims = await u32();
      if (dims > 8) throw new Error(`Tensor ${name} has an unsupported dimension count`);
      const shape = [];
      for (let d = 0; d < dims; d++) shape.push(checkedNumber(await u64(), `dimension of ${name}`));
      const type = await u32();
      const dataOffset = await u64();
      tensors.push({ name, shape, type: TYPE_NAMES[type] || `GGML type ${type}`, typeId: type, dataOffset: Number(dataOffset) });
    }
    return buildLayerInventory({ filePath, version, sizeBytes: stat.size, metadata, tensors });
  } finally {
    await handle.close();
  }
}

function buildLayerInventory({ filePath, version, sizeBytes, metadata, tensors }) {
  const blocks = new Map();
  const embedding = [];
  const head = [];
  const other = [];
  let maxBlock = -1;
  for (const tensor of tensors) {
    const match = /^blk\.(\d+)\.(.+)$/.exec(tensor.name);
    if (match) {
      const index = Number(match[1]);
      maxBlock = Math.max(maxBlock, index);
      if (!blocks.has(index)) blocks.set(index, []);
      blocks.get(index).push(tensor);
    } else if (/^(token_embd|position_embd|pos_embd|rope_freqs)/.test(tensor.name)) embedding.push(tensor);
    else if (/^(output|output_norm|output_bias)/.test(tensor.name)) head.push(tensor);
    else other.push(tensor);
  }
  const architecture = String(metadata['general.architecture'] || 'unknown');
  const metaLayerCount = Number(metadata[`${architecture}.block_count`]) || 0;
  const layerCount = Math.max(metaLayerCount, maxBlock + 1);

  // Compute real per-tensor byte sizes from sorted dataOffset spans in the GGUF file.
  const sortedOffsets = tensors
    .filter((t) => Number.isFinite(t.dataOffset) && t.dataOffset >= 0)
    .slice()
    .sort((a, b) => a.dataOffset - b.dataOffset);
  const tensorByteMap = new Map();
  for (let i = 0; i < sortedOffsets.length; i++) {
    const cur = sortedOffsets[i];
    const nextOffset = i + 1 < sortedOffsets.length ? sortedOffsets[i + 1].dataOffset : null;
    const bytes = nextOffset != null && nextOffset >= cur.dataOffset ? nextOffset - cur.dataOffset : 0;
    tensorByteMap.set(cur.name, bytes);
  }
  const accounted = [...tensorByteMap.values()].reduce((acc, b) => acc + b, 0);
  if (sortedOffsets.length > 0 && Number.isFinite(sizeBytes) && sizeBytes > accounted) {
    const last = sortedOffsets[sortedOffsets.length - 1];
    tensorByteMap.set(last.name, Math.max(0, sizeBytes - accounted));
  }

  let embeddingBytes = 0;
  const nonExpertLayerBytes = new Array(layerCount).fill(0);
  const expertLayerBytes = new Array(layerCount).fill(0);
  for (const t of tensors) {
    const b = tensorByteMap.get(t.name) || 0;
    const match = /^blk\.(\d+)\.(.+)$/.exec(t.name);
    if (match) {
      const idx = Number(match[1]);
      if (idx >= 0 && idx < layerCount) {
        if (/(?:_exps\.|_exp\.|_moe_)/.test(match[2])) expertLayerBytes[idx] += b;
        else nonExpertLayerBytes[idx] += b;
      } else {
        embeddingBytes += b;
      }
    } else {
      embeddingBytes += b;
    }
  }
  const totalExpertBytes = expertLayerBytes.reduce((a, b) => a + b, 0);
  const totalAttentionDenseBytes = nonExpertLayerBytes.reduce((a, b) => a + b, 0);
  const embLen = Number(metadata[`${architecture}.embedding_length`]) || null;
  const nHead = Number(metadata[`${architecture}.attention.head_count`]) || null;
  const nHeadKv = Number(metadata[`${architecture}.attention.head_count_kv`]) || nHead || null;
  const headDim = Number(metadata[`${architecture}.attention.key_length`]) || (embLen && nHead ? Math.round(embLen / nHead) : null);

  const layers = [];
  if (embedding.length) layers.push({ key: 'embedding', label: 'Embedding', index: null, tensors: embedding });
  for (let index = 0; index < layerCount; index++) layers.push({ key: `layer-${index}`, label: `Layer ${index}`, index, tensors: blocks.get(index) || [] });
  if (head.length) layers.push({ key: 'head', label: 'Output head', index: null, tensors: head });
  if (other.length) layers.push({ key: 'other', label: 'Other tensors', index: null, tensors: other });
  return {
    filePath: path.resolve(filePath), fileName: path.basename(filePath), sizeBytes, version,
    architecture, name: metadata['general.name'] || path.basename(filePath, path.extname(filePath)),
    layerCount, embeddingLength: embLen,
    contextLength: metadata[`${architecture}.context_length`] || null,
    expertCount: metadata[`${architecture}.expert_count`] || null,
    expertsPerToken: metadata[`${architecture}.expert_used_count`] || null,
    fileType: metadata['general.file_type'] ?? null, tensorCount: tensors.length, layers,
    memoryBreakdown: {
      totalBytes: sizeBytes,
      embeddingBytes,
      totalAttentionDenseBytes,
      totalExpertBytes,
      hasMoeExperts: totalExpertBytes > 0,
      nonExpertLayerBytes,
      expertLayerBytes,
      nHeadKv,
      headDim,
    },
    capabilities: { tensors: 'measured-from-gguf', activations: 'not-available-without-engine-hook', routing: 'not-available-without-engine-hook', attention: 'not-available-without-engine-hook' },
  };
}

export { TYPE_NAMES, buildLayerInventory };
