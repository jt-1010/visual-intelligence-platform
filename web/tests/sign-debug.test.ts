import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { rankSigns } from '@/lib/sign/debug';

describe('rankSigns', () => {
  it('orders every label by probability and numbers the ranks from 1', () => {
    assert.deepEqual(rankSigns([0.1, 0.7, 0.2], ['bread', 'hamburger', 'sandwich']), [
      { label: 'hamburger', prob: 0.7, rank: 1 },
      { label: 'sandwich', prob: 0.2, rank: 2 },
      { label: 'bread', prob: 0.1, rank: 3 },
    ]);
  });

  it('returns nothing when the labels and probabilities do not line up', () => {
    assert.deepEqual(rankSigns([0.5, 0.5], ['only-one']), []);
  });
});
