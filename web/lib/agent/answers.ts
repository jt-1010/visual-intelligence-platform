import { eq } from 'drizzle-orm';
import { getDb } from '@/lib/db';
import { menuItems } from '@/lib/db/schema';
import { formatMoney, resolveMenuQuery, searchMenu, type MenuMatch } from './cart';
import type { AskTopic } from './intent';

export type Answer = {
  text: string;
  /** Items to offer as choices; empty when there is nothing to pick. */
  options: MenuMatch[];
  totalMatches: number;
};

// Same limit as "which one?": every option must be signable as ONE to FOUR.
const MAX_OPTIONS = 4;

const CATEGORY_ORDER = ['burgers', 'chicken', 'sides', 'drinks', 'salads', 'breakfast', 'desserts'];

function joinWords(words: string[]): string {
  return words.length < 2 ? words.join('') : `${words.slice(0, -1).join(', ')} and ${words.at(-1)}`;
}

/** "burgers, chicken, salads, sides and drinks", from what is actually on sale. */
async function whatWeSell(): Promise<string> {
  const db = await getDb();
  const rows = await db.select({ category: menuItems.category }).from(menuItems).where(eq(menuItems.available, true));
  const present = new Set(rows.map((r) => r.category));
  return joinWords(CATEGORY_ORDER.filter((c) => present.has(c)));
}

function numbered(options: MenuMatch[]): string {
  return options.map((o, i) => `${i + 1}, ${o.name} ${formatMoney(o.priceCents)}`).join('. ');
}

async function find(query: string): Promise<MenuMatch[]> {
  let matches = await searchMenu(query, 40);
  // "nuggets" must find "Chicken McNuggets".
  if (matches.length === 0) matches = await searchMenu(query.replace(/\b(\w{3,})s\b/g, '$1'), 40);
  return matches;
}

/** Does this reply say the order changed? Checked against the tools actually called. */
export function claimsOrderChange(text: string): boolean {
  return /\b(added|removed|taken off|you now have|we have \d+ of those now|is confirmed|your total is)\b/i.test(text);
}

/** Answer a menu question from the rows alone: nothing here can be invented. */
export async function answerQuestion(intent: { kind: 'ask'; topic: AskTopic; query: string }): Promise<Answer> {
  const none: Answer = { text: '', options: [], totalMatches: 0 };
  if (!intent.query) {
    return { ...none, text: `We have ${await whatWeSell()}. What would you like?` };
  }

  const resolved = resolveMenuQuery(await find(intent.query));
  if (resolved.kind === 'none') {
    return { ...none, text: `Sorry, we don't have ${intent.query}. We have ${await whatWeSell()}.` };
  }

  if (resolved.kind === 'many') {
    const options = resolved.options.slice(0, MAX_OPTIONS);
    const prices = resolved.options.map((o) => o.priceCents);
    const lead =
      intent.topic === 'price'
        ? `Our ${intent.query} are ${formatMoney(Math.min(...prices))} to ${formatMoney(Math.max(...prices))}.`
        : `We have ${resolved.totalMatches} ${intent.query}.`;
    return {
      text: `${lead} ${numbered(options)}. Tap one or sign its number to add it.`,
      options,
      totalMatches: resolved.totalMatches,
    };
  }

  const item = resolved.item;
  const price = formatMoney(item.priceCents);
  const calories = item.calories == null ? null : `${item.calories} calories`;
  const text = {
    list: `Yes, we have the ${item.name} for ${price}. Want one?`,
    price: `The ${item.name} is ${price}.`,
    calories: calories ? `The ${item.name} has ${calories}.` : `I don't have the calories for the ${item.name}.`,
    contents:
      `I don't have the ingredients for the ${item.name}, only its price and calories: ` +
      `${price}${calories ? `, ${calories}` : ''}.`,
  }[intent.topic];
  return { text, options: [item], totalMatches: 1 };
}
