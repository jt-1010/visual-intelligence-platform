import type { SignGuess } from './useSignSocket';

/** Number signs the classifier knows. FIVE is not in its vocabulary. */
export const CHOICE_NUMBERS: Record<string, number> = {
  one: 1,
  two: 2,
  three: 3,
  four: 4,
  six: 6,
  seven: 7,
  eight: 8,
  nine: 9,
};

/** The sign that answers "none of these". NO is in the model's vocabulary. */
export const DECLINE_SIGN = 'no';

export function isDecline(label: string): boolean {
  return label.toLowerCase() === DECLINE_SIGN;
}

export function numberOf(label: string): number | undefined {
  return CHOICE_NUMBERS[label.toLowerCase()];
}

/**
 * Which "did you sign" option a confidently recognised sign answers, if any.
 *
 * The sign itself wins over its position. When the guesses were "three, two,
 * one" and the person then signed TWO clearly, they meant "two" -- not the
 * second button, which said "two" only by coincidence of ordering. Only a
 * number that is not itself one of the options is read as a position.
 */
export function answerFromSign(label: string, options: SignGuess[]): string | null {
  const direct = options.find((o) => o.label.toLowerCase() === label.toLowerCase());
  if (direct) return direct.label;
  const n = numberOf(label);
  if (n !== undefined && n >= 1 && n <= options.length) return options[n - 1].label;
  return null;
}

/**
 * Turn "did you sign" guesses into hints on an open "which one?" question.
 *
 * Two numbered prompts on screen at once is unanswerable: signing TWO could
 * mean the second guess or the second menu item. While a menu question is
 * open, only number guesses that point at one of its options are kept, as
 * 1-based option numbers in the model's order; everything else is dropped.
 */
export function choiceSuggestions(guesses: SignGuess[], optionCount: number): number[] {
  const out: number[] = [];
  for (const g of guesses) {
    const n = numberOf(g.label);
    if (n !== undefined && n >= 1 && n <= optionCount && !out.includes(n)) out.push(n);
  }
  return out;
}

export type SignRoute =
  | { kind: 'decline-guess' }
  | { kind: 'decline-choice' }
  | { kind: 'pick-guess'; label: string }
  | { kind: 'pick-choice'; index: number }
  | { kind: 'gloss'; held: boolean };

/**
 * What a confidently recognised sign does, given the questions on screen.
 *
 * Pure so the routing can be tested without a camera: NO declines whichever
 * question is open, a sign that names a guess picks it, a number in range
 * picks that option of "Which one?" (`index` is 0-based), and anything else
 * becomes a gloss -- held, not sent, while a question is open.
 */
export function routeSign(
  label: string,
  guess: SignGuess[] | null,
  choiceOptionCount: number | null,
): SignRoute {
  const choiceOpen = choiceOptionCount !== null;
  if (isDecline(label) && (guess || choiceOpen)) {
    return guess ? { kind: 'decline-guess' } : { kind: 'decline-choice' };
  }
  const answer = guess ? answerFromSign(label, guess) : null;
  if (answer) return { kind: 'pick-guess', label: answer };
  const n = numberOf(label);
  if (choiceOpen && n !== undefined && n >= 1 && n <= choiceOptionCount) {
    return { kind: 'pick-choice', index: n - 1 };
  }
  return { kind: 'gloss', held: Boolean(guess) || choiceOpen };
}

export type GuessContext = {
  /** Options in an open "Which one?", or null. */
  choiceCount: number | null;
  /** An open "did you sign" prompt, or null. */
  openGuess: SignGuess[] | null;
  /** The terminal just asked the person to sign YES or NO. */
  expectsYesNo: boolean;
};

export type GuessAction =
  | { kind: 'pick-choice'; index: number }
  | { kind: 'pick-guess'; label: string }
  | { kind: 'decline-guess' }
  | { kind: 'gloss'; label: string }
  | { kind: 'ask'; options: SignGuess[] }
  | { kind: 'ignore' };

/**
 * What an unsure reading does, given the question on screen. The expected
 * answer is taken from the top guess alone: waiting for a confident reading,
 * or two agreeing ones, made a signed 1 or NO take several seconds.
 * Null means "which one?" is open and the top guess is not one of its numbers.
 */
export function answerGuess(guesses: SignGuess[], ctx: GuessContext): GuessAction | null {
  const top = guesses[0]?.label.toLowerCase() ?? '';
  if (ctx.choiceCount !== null) {
    const n = numberOf(top);
    return n !== undefined && n >= 1 && n <= ctx.choiceCount ? { kind: 'pick-choice', index: n - 1 } : null;
  }
  if (ctx.openGuess) {
    const answer = answerFromSign(top, ctx.openGuess);
    if (answer) return { kind: 'pick-guess', label: answer };
    if (isDecline(top)) return { kind: 'decline-guess' };
    return { kind: 'ask', options: guesses };
  }
  if (ctx.expectsYesNo && (top === 'yes' || top === 'no')) return { kind: 'gloss', label: top };
  // A number answers nothing when no numbered question is open.
  if (numberOf(top) !== undefined) return { kind: 'ignore' };
  return { kind: 'ask', options: guesses };
}

/** A phrase of numbers alone answers nothing unless a numbered question is open. */
export function onlyNumbers(glosses: string[]): boolean {
  return glosses.length > 0 && glosses.every((g) => numberOf(g) !== undefined);
}
