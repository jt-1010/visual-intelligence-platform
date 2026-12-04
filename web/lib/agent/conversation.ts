import type { UIMessage } from 'ai';
import { resolveIntent, type Intent } from './intent';
import { getCart, menuPage, searchMenu } from './cart';
import { pendingChoice } from '@/lib/interaction/transcript';

export type ConversationIntent = Intent | { kind: 'message'; text: string }
  | { kind: 'reject'; lineIds: number[] }
  | { kind: 'ingredient'; ingredient: string; lineId: number };
const NUMBERS: Record<string, number> = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11 };

export async function resolveConversation(sessionId: string, text: string, messages: UIMessage[], signing: boolean): Promise<ConversationIntent> {
  const canonical = signing ? text.replace(/\bfrenchfries\b|\bfry\b/gi, 'fries').replace(/\bicecream\b/gi, 'ice cream').replace(/\bhotdog\b/gi, 'hot dog') : text;
  const clean = canonical.toLowerCase().replace(/[.!?,]+/g, '').replace(/\s+(?:finish|done|thankyou)$/, '').trim();
  const open = pendingChoice(messages as Parameters<typeof pendingChoice>[0]);
  if (open) {
    if (['no', 'nope', 'more', 'next'].includes(clean)) {
      return { ...await menuPage(open.askedFor || 'menu', open.options.at(-1)?.name), qty: Math.max(1, Math.min(20, open.quantity || 1)), alsoAdd: [] };
    }
    const number = clean === 'yes' ? 1 : NUMBERS[clean] ?? (/^[1-4]$/.test(clean) ? Number(clean) : undefined);
    if (number && number <= open.options.length) {
      const matches = await searchMenu(open.options[number - 1].name, 1);
      if (matches[0]?.score >= 95) return { kind: 'add', items: [{ item: matches[0], qty: Math.max(1, Math.min(20, open.quantity || 1)) }] };
    }
  }
  const modification = /^(?:no|without|remove)\s+(bacon|onions?|pickles?|cheese|mayo|sauce|salt|ice|lettuce|tomato)(?:\s+(?:(?:from|on|item)\s+)?(.+))?$/.exec(clean)
    ?? (() => { const match = /^(.+?)\s+(?:no|without)\s+(bacon|onions?|pickles?|cheese|mayo|sauce|salt|ice|lettuce|tomato)$/.exec(clean); return match ? [match[0], match[2], match[1]] : null; })();
  if (modification) {
    const ingredient = modification[1].replace(/s$/, '');
    const cart = await getCart(sessionId);
    const target = modification[2]?.trim().replace(/^item\s+/, '');
    const number = target ? NUMBERS[target] ?? (/^\d+$/.test(target) ? Number(target) : undefined) : undefined;
    const lines = number !== undefined ? cart.lines.filter((_line, index) => index + 1 === number)
      : target ? cart.lines.filter(line => line.slug === target || line.name.toLowerCase().includes(target)) : cart.lines;
    if (lines.length === 1) return { kind: 'ingredient', ingredient, lineId: lines[0].lineId };
    return { kind: 'message', text: cart.lines.length
      ? `Which item? Sign NO ${ingredient.toUpperCase()} and its order number. ${cart.lines.map((line, index) => `${index + 1}: ${line.name}`).join('. ')}`
      : 'Add a dish first, then sign NO and the ingredient you want removed.' };
  }
  if (['help', 'menu', 'order', 'restaurant', 'hungry', 'want', 'more', 'change', 'instead'].includes(clean)) return { ...await menuPage(), alsoAdd: [] };
  if (signing && ['ready', 'pay'].includes(clean)) return { kind: 'readback' };
  if (signing && ['remove', 'without'].includes(clean)) return { kind: 'message', text: 'Sign NO and the ingredient, then the item number. For example: NO BACON TWO.' };
  if (clean === 'wait') return { kind: 'message', text: 'Take your time. Sign HELP to see the menu.' };
  if (signing && clean === 'no') {
    const latest = messages.findLast(message => message.role === 'assistant');
    const names = (latest?.parts ?? []).flatMap(part => {
      const value = part as { type?: string; output?: { added?: boolean; item?: { name?: unknown; lineId?: unknown } } };
      return value.type === 'tool-add_to_cart' && value.output?.added && typeof value.output.item?.name === 'string'
        ? [{ name: value.output.item.name, lineId: value.output.item.lineId }] : [];
    });
    const cart = await getCart(sessionId);
    return { kind: 'reject', lineIds: [...new Set(names.flatMap(reference => {
      const line = Number.isInteger(reference.lineId) ? cart.lines.find(item => item.lineId === reference.lineId && item.name === reference.name)
        : cart.lines.findLast(item => item.name === reference.name);
      return line ? [line.lineId] : [];
    }))] };
  }
  if (signing) {
    const family = /^(?:(one|two|three|four|five|six|seven|eight|nine|ten|eleven|\d+)\s+)?(hamburger|burger|chicken|salad|drink)(?:\s+(one|two|three|four|five|six|seven|eight|nine|ten|eleven|\d+))?$/.exec(clean.replace(/^(?:want|please)\s+/, ''));
    if (family) {
      const raw = family[1] ?? family[3] ?? 'one'; const qty = NUMBERS[raw] ?? Number(raw);
      if (Number.isInteger(qty) && qty >= 1 && qty <= 20) return { ...await menuPage(family[2]), qty, alsoAdd: [] };
    }
  }
  const intent = await resolveIntent(canonical, { signed: signing });
  return signing && intent.kind === 'none'
    ? { kind: 'message', text: 'I could not match that to a menu item. Sign HELP for the menu, then ONE, TWO, THREE or FOUR to choose. NO or MORE shows the next choices.' }
    : intent;
}

