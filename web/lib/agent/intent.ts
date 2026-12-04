import { resolveMenuQuery, searchMenu, type MenuMatch } from './cart';

/**
 * Work out what the person wants WITHOUT asking a language model.
 *
 * This exists because of a measured failure, not a hunch. Asked for "two
 * burgers", the local qwen2.5-7b backend produced:
 *
 *   "Added two Burgers, $9.98. Which burger would you like?
 *    We have Big Mac and Quarter Pounder."
 *
 * It called no tool at all. Nothing was added, no such price exists, and it
 * named two of the thirteen burgers from memory. The cart was never at risk --
 * the database is only ever written by tool calls -- but every word on screen
 * was false, and a terminal that quotes a wrong price is worse than no
 * terminal. Prompting did not fix it: the same request sometimes calls
 * search_menu, sometimes add_to_cart, sometimes nothing.
 *
 * So the ordinary path does not depend on the model. "Two burgers" is not a
 * language problem; it is a lookup against a 71-row table. Doing it here makes
 * the common case exact, instant, and identical every time, and leaves the
 * model the job it is actually good at: conversation that is not a lookup.
 *
 * The bar for taking over is deliberately high. Anything that smells like a
 * question, a correction, or a removal goes to the model, because being wrong
 * here is worse than being slow.
 */

export type ResolvedItem = { item: MenuMatch; qty: number };

export type AskTopic = 'list' | 'price' | 'calories' | 'contents';

/** Questions the menu can answer. The first pattern that matches wins. */
const MENU_QUESTIONS: [RegExp, AskTopic][] = [
  [/^how many calories (?:are |is )?(?:there )?(?:in|on) (.+)$/, 'calories'],
  [/^(?:how much (?:is|are|does|do|for)|what(?:'s| is) the price (?:of|for)|price (?:of|for)) (.+?)(?: cost)?$/, 'price'],
  [/^(?:what(?:'s| is) in|what comes (?:in|on|with)|what(?:'s| is) on|ingredients (?:of|in|for)) (.+)$/, 'contents'],
  [/^what (?:kinds? of |sorts? of )?(.*?) ?do you (?:have|sell|got)$/, 'list'],
  [/^do you (?:have|sell|got) (?:any )?(.+)$/, 'list'],
];

/** "how much is that" is about the conversation, not a menu item. */
const PRONOUNS = new Set(['that', 'it', 'this', 'those', 'these', 'them', 'mine']);

export type Intent =
  | { kind: 'none' }
  | { kind: 'readback' }
  | { kind: 'confirm' }
  | { kind: 'clear' }
  | { kind: 'add'; items: ResolvedItem[] }
  | { kind: 'remove'; query: string }
  | { kind: 'ask'; topic: AskTopic; query: string }
  | { kind: 'set'; query: string; qty: number }
  | {
      kind: 'choose';
      query: string;
      qty: number;
      options: MenuMatch[];
      totalMatches: number;
      /** Items in the same request that needed no question. */
      alsoAdd: ResolvedItem[];
    };

/**
 * Asking what is in the order, which must be answered from the order.
 *
 * Handed "read back my order", the model replied: "you have 4 piece Sweet N'
 * Spicy Honey BBQ Glazed Tenders for $3.89 and 1 Hamburger for $5.49. Your
 * total is $9.38." The cart held one Hamburger and totalled $6.00. It had
 * invented a line item it never added, then totalled its own invention -- and
 * the read-back is the exact moment a customer decides whether to pay.
 */
const READ_BACK = [
  'read back',
  'read it back',
  "that's everything",
  'that is everything',
  "that's all",
  'that is all',
  "that's it",
  'that is it',
  'my order',
  'my total',
  "i'm done",
  'im done',
];

const NUMBER_WORDS: Record<string, number> = {
  a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5,
  six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11,
};

/**
 * Words that mean "this is not a plain addition".
 *
 * Without this guard, "remove the fries" scores against every fries row and
 * would be answered with "which fries?" -- turning a deletion into an offer to
 * add one. Anything here is handed to the model untouched.
 */
const START_OVER = [
  'start over',
  'cancel everything',
  'clear my order',
  'clear everything',
  'empty my order',
  'scrap it',
  'start again',
];

const NOT_A_PLAIN_ADD = [
  'remove', 'delete', 'cancel', 'clear', 'start over', 'take off', 'instead',
  'actually', 'change', 'without', 'what', 'which', 'how much',
  'how many', 'do you have', 'confirm', 'done',
  'yes', 'yeah', 'no', 'not', 'nope', 'thanks', 'thank you', 'help',
  // Greetings. Someone saying hello is not ordering anything yet, and the
  // terminal answering "we have 38 of those" to "hi" is the exact failure this
  // list exists to prevent.
  'hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening',
];

/**
 * Word-boundary match, not substring.
 *
 * This list is checked against free text, so plain `includes` misfires in both
 * directions: "no" matched inside "nuggets" and would have refused a real
 * order, while the trailing-space hacks ("no ", "not ") that worked around it
 * failed whenever the word ended the sentence.
 */
function mentions(text: string, phrase: string): boolean {
  const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`(^|[^a-z0-9])${escaped}($|[^a-z0-9])`).test(text);
}

/** Strip a leading quantity. Returns the count and the rest of the phrase. */
function splitQuantity(segment: string): { qty: number; phrase: string } {
  const words = segment.trim().split(/\s+/);
  if (words.length === 0) return { qty: 1, phrase: segment.trim() };

  const first = words[0].toLowerCase();
  const digits = /^\d+$/.test(first) ? Number(first) : undefined;
  const asWord = NUMBER_WORDS[first];
  const qty = digits ?? asWord;

  if (qty !== undefined && qty >= 1 && qty <= 20 && words.length > 1) {
    return { qty, phrase: words.slice(1).join(' ') };
  }
  const last = words.at(-1)?.toLowerCase().replace(/[.!]+$/, '') ?? '';
  const trailing = /^\d+$/.test(last) ? Number(last) : NUMBER_WORDS[last];
  if (trailing !== undefined && trailing >= 1 && trailing <= 20 && words.length > 1) {
    return { qty: trailing, phrase: words.slice(0, -1).join(' ') };
  }
  return { qty: 1, phrase: segment.trim() };
}

/** Singularise just enough for menu lookup: burgers -> burger, macs -> mac. */
function singular(phrase: string): string {
  return phrase.replace(/\b(\w{3,})s\b/g, '$1');
}

/** Prefer whole menu names; otherwise resolve consecutive food glosses. */
async function foodQueries(phrase: string): Promise<{ phrase: string; matches: MenuMatch[] }[] | null> {
  let matches = await searchMenu(phrase, 40);
  if (matches.length === 0) matches = await searchMenu(singular(phrase), 40);
  const words = phrase.split(/\s+/);
  // A score of 45 can come from an alias occurring somewhere in the query,
  // so it must not swallow another food name in the same phrase.
  if (words.length === 1 || (matches[0]?.score ?? 0) >= 50) {
    return resolveMenuQuery(matches).kind === 'none' ? null : [{ phrase, matches }];
  }

  for (let end = words.length - 1; end > 0; end--) {
    const head = words.slice(0, end).join(' ');
    let headMatches = await searchMenu(head, 40);
    if (headMatches.length === 0) headMatches = await searchMenu(singular(head), 40);
    if ((headMatches[0]?.score ?? 0) < (end === 1 ? 40 : 50)) continue;
    const tail = await foodQueries(words.slice(end).join(' '));
    if (tail) return [{ phrase: head, matches: headMatches }, ...tail];
  }
  return null;
}

/** The phrase without words that match nothing on the menu, e.g. a misread "lunch" in a signed phrase. */
async function menuWordsOnly(phrase: string): Promise<string> {
  const kept: string[] = [];
  for (const word of phrase.split(/\s+/)) {
    const matches = (await searchMenu(word, 1)).concat(await searchMenu(singular(word), 1));
    if (matches.some((m) => m.score >= 40)) kept.push(word);
  }
  return kept.join(' ');
}

export async function resolveIntent(rawText: string, { signed = false } = {}): Promise<Intent> {
  const text = rawText.trim();
  if (!text) return { kind: 'none' };

  const original = text.toLowerCase();
  if (["i'm done", 'im done'].includes(original)) return { kind: 'readback' };
  const lower = original.replace(/(?:^|\s)(?:finish|done|thank[- ]?you|that-all)[.!]*$/, '').trim();
  if (!lower) return { kind: 'readback' };

  /*
    Starting over is destructive, so it is done rather than described. Asked to
    cancel everything the model answered "Sure thing! Let's start over" and
    called nothing; the previous order was still there, and the next thing added
    joined it. A cheerful false confirmation is the worst outcome here, because
    the person stops checking.
  */
  if (START_OVER.some((p) => lower.includes(p))) return { kind: 'clear' };

  // Match the whole response: "yes, but remove fries" is not confirmation.
  const affirmation = lower.replace(/’/g, "'").replace(/[.!]+$/, '').replace(/\s+/g, ' ').trim();
  if ([
    'yes', 'yeah', 'yep', 'correct', 'confirm', 'confirm order',
    'confirm my order', 'that is correct', "that's correct", "that's right", 'place order',
  ].includes(affirmation)) return { kind: 'confirm' };

  // Handle explicit confirmation first; longer requests to read the order back
  // still use the database rather than asking the model to recall the total.
  if (READ_BACK.some((p) => lower.includes(p))) return { kind: 'readback' };

  // The answer to "Anything else?". The model replied to a bare "no" with
  // "Added 1 Medium Soft Drink" again, for an item already in the order.
  if (['no', 'nope', 'no thanks', 'no thank you', 'nothing else', 'nothing'].includes(affirmation.replace(/,/g, ''))) {
    return { kind: 'readback' };
  }

  // Removals and quantity changes act on the order, never on the model's word:
  // it answered "remove the fries" with "Removed 1 Large Fries" and called no tool.
  const change = lower
    .replace(/[.!?]+$/, '')
    .replace(/^((please|actually|ok|okay|oh|um|can you|could you|i want to|i'd like to),?\s+)+/, '')
    .trim();
  const removal = change.match(/^(?:remove|delete|take off|take out|drop|cancel|no more)\s+(.+)$/);
  if (removal) {
    const query = removal[1].replace(/\b(the|my|a|an|please|from my order|off|from the order)\b/g, ' ').replace(/\s+/g, ' ').trim();
    if (query) return { kind: 'remove', query };
  }
  const setTo = change.match(/^(?:make (?:that|it)|change (?:that|it) to)\s+(\w+)\s+(.+)$/);
  if (setTo) {
    const qty = /^\d+$/.test(setTo[1]) ? Number(setTo[1]) : NUMBER_WORDS[setTo[1]];
    if (qty !== undefined && qty >= 1 && qty <= 20) return { kind: 'set', query: setTo[2].trim(), qty };
  }

  // Menu questions are answered from the menu: the model listed desserts that
  // do not exist and ingredients the menu has never held.
  const asked = affirmation.replace(/[?.!]+$/, '').replace(/^(so|ok|okay|um|and),?\s+/, '');
  for (const [pattern, topic] of MENU_QUESTIONS) {
    const m = asked.match(pattern);
    if (!m) continue;
    const query = m[1].replace(/\b(a|an|the|any|some|your|you)\b/g, ' ').replace(/\s+/g, ' ').trim();
    if (PRONOUNS.has(query)) break;
    return { kind: 'ask', topic, query };
  }

  // Conversation, corrections and questions belong to the model.
  if (NOT_A_PLAIN_ADD.some((w) => mentions(lower, w))) return { kind: 'none' };
  if (text.includes('?')) return { kind: 'none' };
  if (text.split(/\s+/).length > 12) return { kind: 'none' };

  /*
    Note what is NOT split on: "with". Menu names contain it -- "Quarter
    Pounder with Cheese", "Premium Asian Salad w/ Grilled Chicken" -- and
    treating it as a separator turns one item into two unrecognisable halves.
  */
  const segments = lower
    .split(/\band\b|,|\+/)
    .map((s) => s.replace(/\b(i|we|want|would|like|please|get|have|can|could|the|some|money|sign|more|add)\b/g, ' '))
    .map((s) => s.replace(/\s+/g, ' ').trim())
    .filter(Boolean);

  if (segments.length === 0) return { kind: 'none' };

  const adds: ResolvedItem[] = [];
  let question: Extract<Intent, { kind: 'choose' }> | null = null;

  for (const segment of segments) {
    const { qty, phrase: raw } = splitQuantity(segment);
    // Trailing punctuation only. "big mac." must match the row named "Big Mac",
    // but the ® in "Quarter Pounder® with Cheese" is part of the name and stays.
    const phrase = raw.replace(/[.!?,;:]+$/, '').trim();
    if (!phrase) return { kind: 'none' };

    const queries =
      (await foodQueries(phrase)) ?? (signed ? await foodQueries(await menuWordsOnly(phrase)) : null);
    if (!queries) return { kind: 'none' };

    for (const { phrase, matches } of queries) {
      const resolved = resolveMenuQuery(matches);

      // Nothing recognisable: let the model explain, and offer alternatives.
      if (resolved.kind === 'none') return { kind: 'none' };

      // One question at a time, but the clear items around it are still added;
      // stopping here dropped "a large fries" from "two cokes and a large fries".
      if (resolved.kind === 'many') {
        question ??= {
          kind: 'choose',
          query: phrase,
          qty,
          options: resolved.options,
          totalMatches: resolved.totalMatches,
          alsoAdd: [],
        };
        continue;
      }

      adds.push({ item: resolved.item, qty });
    }
  }

  if (question) return { ...question, alsoAdd: adds };
  return adds.length > 0 ? { kind: 'add', items: adds } : { kind: 'none' };
}
