import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { answerFromSign, choiceSuggestions } from '@/lib/sign/guessRouting';

const g = (...labels: string[]) => labels.map((label) => ({ label, prob: 0.3 }));

describe('answering "did you sign"', () => {
  it('takes the signed word itself before its position', () => {
    // Options were three, two, one; signing TWO means "two", not the 2nd button.
    assert.equal(answerFromSign('two', g('three', 'two', 'one')), 'two');
  });
  it('reads a number as a position when it is not an option', () => {
    assert.equal(answerFromSign('two', g('hamburger', 'sandwich', 'cheese')), 'sandwich');
  });
  it('ignores signs that answer nothing', () => {
    assert.equal(answerFromSign('eat', g('hamburger', 'sandwich', 'cheese')), null);
    assert.equal(answerFromSign('nine', g('hamburger', 'sandwich', 'cheese')), null);
  });
});

describe('guesses while "which one?" is open', () => {
  it('keeps only numbers that point at an option, in order', () => {
    assert.deepEqual(choiceSuggestions(g('three', 'hamburger', 'two'), 4), [3, 2]);
  });
  it('drops numbers past the last option', () => {
    assert.deepEqual(choiceSuggestions(g('nine', 'eight', 'one'), 3), [1]);
  });
  it('is empty when nothing was a number', () => {
    assert.deepEqual(choiceSuggestions(g('eat', 'want', 'more'), 3), []);
  });
});

describe('declining a question', () => {
  it('is the NO sign, in any case', async () => {
    const { isDecline } = await import('@/lib/sign/guessRouting');
    assert.equal(isDecline('no'), true);
    assert.equal(isDecline('NO'), true);
    assert.equal(isDecline('one'), false);
  });
});

describe('routing a recognised sign', async () => {
  const { routeSign } = await import('@/lib/sign/guessRouting');

  it('a number picks that option of an open "Which one?"', () => {
    assert.deepEqual(routeSign('two', null, 3), { kind: 'pick-choice', index: 1 });
    assert.deepEqual(routeSign('TWO', null, 3), { kind: 'pick-choice', index: 1 });
    assert.deepEqual(routeSign('one', null, 1), { kind: 'pick-choice', index: 0 });
  });
  it('a number past the last option is held, not sent', () => {
    assert.deepEqual(routeSign('six', null, 3), { kind: 'gloss', held: true });
  });
  it('NO declines whichever question is open', () => {
    assert.deepEqual(routeSign('no', null, 3), { kind: 'decline-choice' });
    assert.deepEqual(routeSign('no', g('no', 'yes', 'more'), null), { kind: 'decline-guess' });
  });
  it('a guess is picked by its word before a number is read as an option', () => {
    assert.deepEqual(routeSign('two', g('three', 'two', 'one'), 3), { kind: 'pick-guess', label: 'two' });
  });
  it('with no question open, signs are ordinary glosses', () => {
    assert.deepEqual(routeSign('two', null, null), { kind: 'gloss', held: false });
    assert.deepEqual(routeSign('no', null, null), { kind: 'gloss', held: false });
  });
});
