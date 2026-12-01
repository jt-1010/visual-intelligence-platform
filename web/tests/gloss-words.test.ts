import { describe, it, before } from 'node:test';
import assert from 'node:assert/strict';

import { seed } from '@/lib/db/seed';
import { resolveIntent } from '@/lib/agent/intent';
import { glossesToText } from '@/lib/sign/glossWords';

process.env.PGLITE_DATA_DIR = 'memory';

describe('signed glosses reach the menu', () => {
  before(async () => {
    await seed();
  });

  it('rewrites dataset labels to menu words and leaves the rest', () => {
    assert.equal(glossesToText(['want', 'frenchfries', 'pop']), 'want fries soda');
    assert.equal(glossesToText(['big', 'fry']), 'large fries');
    assert.equal(glossesToText(['hamburger', 'two']), 'hamburger two');
  });

  it('FRIES and SODA, as signed, resolve to menu items', async () => {
    for (const glosses of [['want', 'frenchfries'], ['fry'], ['want', 'pop'], ['soda']]) {
      const intent = await resolveIntent(glossesToText(glosses));
      assert.notEqual(intent.kind, 'none', `${glosses.join(' ')} found nothing on the menu`);
    }
  });
});
