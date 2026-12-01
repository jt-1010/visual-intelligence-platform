import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  cleanReplyTranslation,
  cleanTranslation,
  isLang,
  replyTranslationInstructions,
  replyTranslationPrompt,
  translationInstructions,
  translationPrompt,
} from '@/lib/translate/languages';
import { translatableTurns } from '@/lib/translate/useTranslations';
import type { Turn } from '@/lib/interaction/transcript';

const turn = (id: string, role: Turn['role'], channel: Turn['channel'], text: string): Turn => ({
  id, role, channel, label: '', text,
});

describe('translatableTurns', () => {
  const turns = [
    turn('t1', 'terminal', null, 'Hello! What would you like?'),
    turn('c1', 'customer', 'sign', 'want hamburger'),
    turn('c2', 'customer', 'text', 'and a coke'),
    turn('t2', 'terminal', null, 'Added 1 Hamburger'),
  ];

  it('translates signed turns and finished replies, not typed or spoken ones', () => {
    assert.deepEqual(
      translatableTurns(turns, null).map((t) => [t.turn.id, t.kind]),
      [['t2', 'reply'], ['c1', 'sign'], ['t1', 'reply']],
    );
  });

  it('waits for a streaming reply to finish before translating it', () => {
    assert.deepEqual(
      translatableTurns(turns, 't2').map((t) => t.turn.id),
      ['c1', 't1'],
    );
  });
});

describe('cleanReplyTranslation', () => {
  it('keeps a multi-line reply and rejoins prices the model split', () => {
    assert.equal(
      cleanReplyTranslation('Spanish: Agregado 1 Big Mac $6.\n49. Su total es $7. 10.', 'es'),
      'Agregado 1 Big Mac $6.49. Su total es $7.10.',
    );
  });

  it('puts back the dollar sign the model swapped for yuan', () => {
    assert.equal(cleanReplyTranslation('加了2个汉堡￥10.98。总计¥12.01。', 'zh'), '加了2个汉堡$10.98。总计$12.01。');
  });
});

describe('reply translation prompt', () => {
  it('translates English replies and keeps prices as written', () => {
    assert.match(replyTranslationInstructions('es'), /Spanish/);
    assert.match(replyTranslationInstructions('es'), /price/i);
    assert.equal(
      replyTranslationPrompt(' Added 1 Hamburger $5.49. ', 'es'),
      'English: Added 1 Hamburger $5.49.\nSpanish:',
    );
  });
});

describe('isLang', () => {
  it('accepts the supported languages only', () => {
    assert.equal(isLang('es'), true);
    assert.equal(isLang('zh'), true);
    assert.equal(isLang('fr'), false);
    assert.equal(isLang('toString'), false);
    assert.equal(isLang(undefined), false);
  });
});

describe('translation prompt', () => {
  it('names the target language and ends on its label for the model to complete', () => {
    assert.match(translationInstructions('zh'), /Simplified Chinese/);
    assert.equal(translationPrompt(' WANT Coffee ', 'es'), 'Gloss: want coffee\nSpanish:');
  });
});

describe('cleanTranslation', () => {
  it('strips echoed labels and quotes', () => {
    assert.equal(cleanTranslation('Spanish: "Quiero un café."', 'es'), 'Quiero un café.');
    assert.equal(cleanTranslation('「我要两个汉堡。」', 'zh'), '我要两个汉堡。');
    assert.equal(cleanTranslation('Simplified Chinese：我要咖啡。', 'zh'), '我要咖啡。');
  });

  it('keeps only the first sentence line when the model adds notes', () => {
    assert.equal(
      cleanTranslation('\nQuiero dos hamburguesas.\n(Note: "two" was signed after the noun.)', 'es'),
      'Quiero dos hamburguesas.',
    );
  });
});
