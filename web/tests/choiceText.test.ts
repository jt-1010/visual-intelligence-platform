import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { cartText, choiceText, pageText } from '@/lib/translate/ui';

describe('choiceText', () => {
  it('stays in English with no language picked', () => {
    assert.equal(choiceText(null).whichOne(1), 'Which one?');
    assert.equal(choiceText(null).noneOfThese, 'None of these');
  });

  it('follows the picked language and keeps the quantity', () => {
    assert.equal(choiceText('es').whichOne(2), '¿Cuál? Pediste 2.');
    assert.equal(choiceText('zh').noneOfThese, '都不是');
    assert.match(choiceText('zh').more(5), /5/);
  });
});

describe('cartText', () => {
  it('follows the picked language', () => {
    assert.equal(cartText(null).confirm, 'Confirm order');
    assert.equal(cartText('es').yourOrder, 'Tu pedido');
    assert.equal(cartText('zh').orderNumber(12), '订单 #12');
  });
});

describe('pageText', () => {
  it('names every menu category in each language', () => {
    const en = Object.keys(pageText(null).categories).sort();
    assert.deepEqual(Object.keys(pageText('es').categories).sort(), en);
    assert.deepEqual(Object.keys(pageText('zh').categories).sort(), en);
  });

  it('switches the page wording', () => {
    assert.equal(pageText(null).openMenu, 'Open menu');
    assert.equal(pageText('es').openMenu, 'Abrir menú');
    assert.equal(pageText('zh').presence.present, '我能看到您');
  });
});
