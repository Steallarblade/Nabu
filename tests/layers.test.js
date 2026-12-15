import test from 'node:test';
import assert from 'node:assert/strict';
import { groupLayerSets } from '../src/renderer/layers.js';

test('layer grouping ignores block index but flags tensor-set deviations', () => {
  const weight = (block, extra = false) => ({
    label: `Layer ${block}`,
    tensors: [
      { name: `blk.${block}.attn_q.weight`, shape: [4, 4], type: 'Q4_K' },
      ...(extra ? [{ name: `blk.${block}.ffn_gate.weight`, shape: [8, 4], type: 'Q4_K' }] : []),
    ],
  });
  const groups = groupLayerSets([weight(0), weight(1), weight(2, true)]);
  assert.equal(groups.length, 2);
  assert.equal(groups.find((group) => group.layers.length === 2).differs, false);
  assert.equal(groups.find((group) => group.layers.length === 1).differs, true);
});
