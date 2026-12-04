/**
 * Sign labels as the words the menu and the agent understand.
 *
 * The classifier's labels come from the datasets ("frenchfries", "pop",
 * "middle"), and the menu lookup is deliberately strict: "frenchfries" and
 * "fry" matched no menu item at all, so a correctly recognised FRIES reached
 * the agent as a word nothing could resolve. Only labels whose meaning in an
 * order is unambiguous are rewritten.
 */
const WORDS: Record<string, string> = {
  frenchfries: 'fries',
  fry: 'fries',
  pop: 'soda',
  icecream: 'ice cream',
  hotdog: 'hot dog',
  thankyou: 'thank you',
  middle: 'medium',
  big: 'large',
};

export function glossToWord(label: string): string {
  return WORDS[label.toLowerCase()] ?? label;
}

export function glossesToText(glosses: string[]): string {
  return glosses.map(glossToWord).join(' ');
}
