/** Pure decisions shared by the timed hook and regression tests. */
export const PHRASE_GAP_MS = 3500;
export const REPEAT_WINDOW_MS = 1200;
const POLARITY_WINDOW_MS = 800;
const TERMINATORS = new Set(['FINISH', 'DONE', 'THATALL', 'THANKYOU']);

export function signedChoice(glosses: string[], count: number): number | null {
  const values: Record<string, number> = { ONE: 1, TWO: 2, THREE: 3, FOUR: 4, SIX: 6, SEVEN: 7, EIGHT: 8, NINE: 9 };
  if (glosses.some(gloss => !values[gloss.toUpperCase()] && !['YES', 'PLEASE', 'FINISH', 'DONE'].includes(gloss.toUpperCase()))) return null;
  const found = glosses.map(gloss => values[gloss.toUpperCase()]).filter(value => value && value <= count);
  return new Set(found).size === 1 ? found[0] : null;
}

export function nextGloss(buffer: string[], label: string, lastSeenAt: number, now: number) {
  const gloss = label.trim().toUpperCase();
  const previous = buffer.at(-1);
  const age = now - lastSeenAt;
  const unchanged = { glosses: buffer, lastSeenAt, changed: false, terminate: false };
  if (!gloss) return unchanged;
  if (previous === gloss && age < REPEAT_WINDOW_MS) {
    return { ...unchanged, lastSeenAt: now };
  }
  // A relaxed NO must not turn into permission to confirm an order.
  if (previous === 'NO' && gloss === 'YES' && age < POLARITY_WINDOW_MS) return unchanged;
  // A negative correction always wins over the preceding affirmative.
  const glosses = previous === 'YES' && gloss === 'NO' && age < REPEAT_WINDOW_MS
    ? [...buffer.slice(0, -1), gloss]
    : [...buffer, gloss];
  return { glosses, lastSeenAt: now, changed: true,
    terminate: TERMINATORS.has(gloss.replace(/[\s_-]/g, '')) };
}
