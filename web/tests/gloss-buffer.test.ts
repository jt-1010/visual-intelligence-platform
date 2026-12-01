import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { isTerminator } from '@/lib/interaction/useGlossBuffer';

describe('phrase terminators', () => {
  it('match the model labels, which are lowercase and unhyphenated', () => {
    assert.equal(isTerminator('finish'), true);
    assert.equal(isTerminator('thankyou'), true);
    assert.equal(isTerminator('THANK-YOU'), true);
    assert.equal(isTerminator('FINISH'), true);
  });
  it('do not match ordinary signs', () => {
    assert.equal(isTerminator('eat'), false);
    assert.equal(isTerminator('hamburger'), false);
  });
});
