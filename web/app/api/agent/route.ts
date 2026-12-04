import {
  convertToModelMessages,
  createUIMessageStream,
  createUIMessageStreamResponse,
  isStepCount,
  streamText,
  toUIMessageStream,
  type UIMessage,
  type UIMessageStreamWriter,
} from 'ai';
import { activeBackend, getModel } from '@/lib/agent/model';
import { SYSTEM_PROMPT } from '@/lib/agent/prompt';
import { buildTools } from '@/lib/agent/tools';
import { type ResolvedItem } from '@/lib/agent/intent';
import { resolveConversation, type ConversationIntent } from '@/lib/agent/conversation';
import {
  addToCart,
  clearCart,
  confirmOrder,
  formatMoney,
  getCart,
  removeCartLine,
  removeFromCart,
  removeIngredient,
  setQuantity,
  type CartView,
  type MenuMatch,
} from '@/lib/agent/cart';
import { answerQuestion, claimsOrderChange } from '@/lib/agent/answers';

/** "1 Big Mac $6.49, 1 Large Fries $3.49", straight from the order rows. */
function describeCart(cart: CartView): string {
  return cart.lines.map((l) => `${l.qty} ${l.name} ${formatMoney(l.lineTotalCents)}`).join(', ');
}

export const maxDuration = 30;

/**
 * Turn a provider failure into something the person reading the screen can act on.
 *
 * The AI SDK defaults to "An error occurred." on purpose -- provider errors can
 * leak keys and internals, so it refuses to forward them. That default is right
 * for production and useless in development, where the answer is almost always
 * one of two boring configuration problems.
 *
 * So: match the boring cases explicitly and say exactly what to do about them,
 * and fall through to the safe generic message for anything unrecognised. The
 * real error always goes to the server log regardless.
 */
function explainError(error: unknown, backend: string): string {
  const raw = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
  console.error(`[agent] backend=${backend} FAILED:`, error);

  const text = raw.toLowerCase();

  if (backend === 'ollama') {
    if (text.includes('econnrefused') || text.includes('fetch failed')) {
      return `Ollama is not reachable at ${process.env.OLLAMA_URL ?? 'http://127.0.0.1:11434/v1'}. Start it with "ollama serve", then pull the model with "ollama pull ${process.env.OLLAMA_MODEL ?? 'qwen2.5:3b-instruct'}".`;
    }
    if (text.includes('not found') || text.includes('404')) {
      return `Ollama is running but does not have the model "${process.env.OLLAMA_MODEL ?? 'qwen2.5:3b-instruct'}". Pull it with "ollama pull ${process.env.OLLAMA_MODEL ?? 'qwen2.5:3b-instruct'}".`;
    }
  }

  if (
    text.includes('api key') ||
    text.includes('unauthorized') ||
    text.includes('401') ||
    text.includes('403') ||
    text.includes('authentication')
  ) {
    return 'No LLM credential is configured. Either set AI_GATEWAY_API_KEY in web/.env.local, or install Ollama and set LLM_BACKEND=ollama to run a model locally. See docs/development.md.';
  }

  if (text.includes('rate limit') || text.includes('429')) {
    return 'The model provider is rate limiting us. Wait a moment and try again.';
  }

  return `The assistant could not respond (${backend} backend). Check the server log for details.`;
}

/** The raw text of the customer's last message, channel tag included. */
function lastUserMessage(messages: UIMessage[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message.role !== 'user') continue;
    return message.parts
      .filter((p): p is { type: 'text'; text: string } => p.type === 'text')
      .map((p) => p.text)
      .join('')
      .trim();
  }
  return '';
}

/** The plain text the customer sent, with its channel tag removed. */
function lastUserText(messages: UIMessage[]): string {
  const text = lastUserMessage(messages);
  // Presence is the room noticing someone, not a request. The model greets.
  if (/^\[PRESENCE\]/.test(text)) return '';
  return text.replace(/^\[[A-Z]+\]\s*/, '');
}

function say(writer: UIMessageStreamWriter, text: string) {
  writer.write({ type: 'text-start', id: 'txt-0' });
  writer.write({ type: 'text-delta', id: 'txt-0', delta: text });
  writer.write({ type: 'text-end', id: 'txt-0' });
}

/**
 * Offer items as "which one?" buttons. Emitted as an add_to_cart result so the
 * UI renders the same choice it would for a tool call. Nothing is written.
 */
function writeChoice(
  writer: UIMessageStreamWriter,
  query: string,
  qty: number,
  options: MenuMatch[],
  totalMatches: number,
) {
  const callId = `local-${Date.now()}`;
  writer.write({
    type: 'tool-input-available',
    toolCallId: callId,
    toolName: 'add_to_cart',
    input: { item: query, quantity: qty },
  });
  writer.write({
    type: 'tool-output-available',
    toolCallId: callId,
    output: {
      added: false,
      needsChoice: true,
      askedFor: query,
      totalMatches,
      quantityTheyWanted: qty,
      options: options.map((o) => ({ name: o.name, price: formatMoney(o.priceCents), calories: o.calories })),
    },
  });
}

/** Add resolved items, recording each as an add_to_cart result. Returns what was added. */
async function addItems(
  writer: UIMessageStreamWriter,
  sessionId: string,
  items: ResolvedItem[],
): Promise<string[]> {
  const added: string[] = [];
  for (const { item, qty } of items) {
    const result = await addToCart(sessionId, item.slug, qty);
    if (!result.ok) continue;

    added.push(`${result.added.qty} ${result.added.name} ${formatMoney(result.added.lineTotalCents)}`);

    /*
      Emitted as a completed add_to_cart call even though no model asked
      for one. The UI decides whether a choice is still outstanding by
      looking at the most recent add_to_cart result, so an add that left
      no trace would leave the "which one?" buttons on screen after the
      question had been answered.
    */
    const callId = `local-add-${result.added.lineId}`;
    writer.write({
      type: 'tool-input-available',
      toolCallId: callId,
      toolName: 'add_to_cart',
      input: { item: item.slug, quantity: qty },
    });
    writer.write({
      type: 'tool-output-available',
      toolCallId: callId,
      output: {
        added: true,
        item: {
          lineId: result.added.lineId,
          name: result.added.name,
          quantity: result.added.qty,
          lineTotal: formatMoney(result.added.lineTotalCents),
        },
      },
    });
  }
  return added;
}

/**
 * Answer an ordinary order without a language model.
 *
 * Every number in the reply is read from the row that was just written, so a
 * price on screen cannot disagree with the price in the order. That is the one
 * guarantee this system has to make, and it costs a model call to get wrong.
 */
async function respondDeterministically(
  sessionId: string,
  intent: Exclude<ConversationIntent, { kind: 'none' }> | { kind: 'greet' },
) {
  return createUIMessageStream({
    execute: async ({ writer }) => {
      writer.write({ type: 'start' });
      writer.write({ type: 'start-step' });

      if (intent.kind === 'message') {
        say(writer, intent.text);
      } else if (intent.kind === 'reject') {
        for (const lineId of intent.lineIds) await removeCartLine(sessionId, lineId);
        say(writer, intent.lineIds.length ? 'Removed that interpretation. Sign what you meant, or HELP to see the menu.' : 'Okay. Sign what you want to change, or HELP to see the menu.');
      } else if (intent.kind === 'ingredient') {
        const result = await removeIngredient(sessionId, intent.ingredient, intent.lineId);
        say(writer, result.ok ? `${result.modifier} on ${result.name}. Your total with tax is ${formatMoney(result.cart.totalCents)}.` : result.message);
      } else if (intent.kind === 'greet') {
        say(writer, 'Welcome! Sign, speak, type, or choose from the menu. What would you like?');
      } else if (intent.kind === 'clear') {
        await clearCart(sessionId);
        say(writer, 'Cleared. What would you like?');
      } else if (intent.kind === 'confirm') {
        const cart = await getCart(sessionId);
        if (cart.lines.length > 0) {
          const confirmed = await confirmOrder(sessionId);
          const callId = `local-confirm-${confirmed.orderId ?? 101}`;
          writer.write({ type: 'tool-input-available', toolCallId: callId, toolName: 'confirm_order', input: {} });
          writer.write({
            type: 'tool-output-available', toolCallId: callId,
            output: { confirmed: true, orderNumber: confirmed.orderId ?? 101,
              total: formatMoney(confirmed.cart.totalCents), items: confirmed.cart.lines },
          });
          say(writer, `Thanks for ordering! Your order #${confirmed.orderId ?? 101} is confirmed. It will be right up!`);
        } else {
          say(writer, "Your order is empty. Tell me what you'd like to order first!");
        }
      } else if (intent.kind === 'readback') {
        const cart = await getCart(sessionId);
        if (cart.lines.length === 0) {
          say(writer, 'There is nothing in your order yet. What would you like?');
        } else {
          const lines = cart.lines.map(
            (l) => `${l.qty} ${l.name}${l.modifiers.length ? ` (${l.modifiers.map((m) => m.name).join(', ')})` : ''} ${formatMoney(l.lineTotalCents)}`,
          );
          say(
            writer,
            `You have ${lines.join(', ')}. Your total with tax is ${formatMoney(cart.totalCents)}. ` +
              `Sign YES or tap Confirm order to place it.`,
          );
        }
      } else if (intent.kind === 'remove' || intent.kind === 'set') {
        const before = await getCart(sessionId);
        if (before.lines.length === 0) {
          say(writer, 'There is nothing in your order yet. What would you like?');
        } else {
          let done: string | null = null;
          let after = before;
          if (intent.kind === 'remove') {
            const r = await removeFromCart(sessionId, intent.query);
            if (r.ok && r.removed) done = `Removed ${r.removed.qty} ${r.removed.name}.`;
            after = r.cart;
          } else {
            const r = await setQuantity(sessionId, intent.query, intent.qty);
            if (r.ok && r.line) done = `You now have ${r.line.qty} ${r.line.name}.`;
            after = r.cart;
          }
          if (!done) {
            say(writer, `I couldn't find ${intent.query} in your order. You have ${describeCart(before)}.`);
          } else {
            say(
              writer,
              after.lines.length === 0
                ? `${done} Your order is empty. What would you like?`
                : `${done} Your total with tax is ${formatMoney(after.totalCents)}. Anything else?`,
            );
          }
        }
      } else if (intent.kind === 'ask') {
        const answer = await answerQuestion(intent);
        if (answer.options.length > 0) {
          writeChoice(writer, intent.query, 1, answer.options, answer.totalMatches);
        }
        say(writer, answer.text);
      } else if (intent.kind === 'choose') {
        // The clear items go in first, so the question below is the latest add_to_cart result.
        const added = await addItems(writer, sessionId, intent.alsoAdd);

        writeChoice(writer, intent.query, intent.qty, intent.options, intent.totalMatches);

        const names = intent.options.map(
          (o, i) => `${i + 1}, ${o.name} ${formatMoney(o.priceCents)}`,
        );
        say(
          writer,
          (added.length > 0 ? `Added ${added.join(' and ')}. ` : '') +
            `We have ${intent.totalMatches} of those. Sign the number you want. ${names.join('. ')}.`,
        );
      } else {
        const added = await addItems(writer, sessionId, intent.items);
        const cart = await getCart(sessionId);
        say(
          writer,
          added.length === 0
            ? 'Sorry, I could not add that. Please try again.'
            : `Added ${added.join(' and ')}. Your total with tax is ${formatMoney(cart.totalCents)}. Anything else? Sign NO if that is all.`,
        );
      }

      writer.write({ type: 'finish-step' });
      writer.write({ type: 'finish' });
    },
  });
}

export async function POST(req: Request) {
  const started = performance.now();
  let body;
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: 'Expected a JSON request.' }, { status: 400 });
  }
  if (!body || typeof body !== 'object') return Response.json({ error: 'Invalid request.' }, { status: 400 });
  const { messages, sessionId } = body as {
    messages: UIMessage[];
    sessionId?: string;
  };

  if (typeof sessionId !== 'string' || !sessionId.trim()) {
    return Response.json({ error: 'sessionId is required' }, { status: 400 });
  }
  if (!Array.isArray(messages) || !messages.every((message) => message && typeof message.role === 'string'
    && Array.isArray(message.parts) && message.parts.every((part) => part && typeof part.type === 'string'
      && (part.type !== 'text' || typeof part.text === 'string')))) {
    return Response.json({ error: 'Invalid conversation messages.' }, { status: 400 });
  }

  if (/^\[PRESENCE\]/.test(lastUserMessage(messages))) {
    return createUIMessageStreamResponse({
      stream: await respondDeterministically(sessionId, { kind: 'greet' }),
    });
  }

  const backend = activeBackend();

  // The deterministic path first. If this is a plain order, it is answered from
  // the database and the model is never called -- exact prices, no waiting.
  const signing = /^\[SIGN\]/.test(lastUserMessage(messages));
  const intent = await resolveConversation(sessionId, lastUserText(messages), messages, signing);
  if (intent.kind !== 'none') {
    console.log(`[agent] resolved locally: ${intent.kind} (${Math.round(performance.now() - started)}ms)`);
    return createUIMessageStreamResponse({
      stream: await respondDeterministically(sessionId, intent),
    });
  }

  const result = streamText({
    maxRetries: 0,
    abortSignal: AbortSignal.timeout(15_000),
    model: getModel(backend),
    instructions: SYSTEM_PROMPT,
    messages: await convertToModelMessages(messages),
    tools: buildTools(sessionId),
    // Ordering routinely needs search -> add -> read-back in one turn.
    stopWhen: isStepCount(8),
    onFinish({ usage }) {
      // Part of the end-to-end latency budget from the spec. Logged from M0
      // onward so a regression shows up the day it lands, not at demo time.
      console.log(
        `[agent] backend=${backend} ${Math.round(performance.now() - started)}ms ` +
          `in=${usage?.inputTokens ?? '?'} out=${usage?.outputTokens ?? '?'}`,
      );
    },
  });

  return createUIMessageStreamResponse({
    stream: createUIMessageStream({
      execute: async ({ writer }) => {
        const called = new Set<string>();
        let held = '';
        const reader = toUIMessageStream({
          stream: result.stream,
          onError: (error) => explainError(error, backend),
        }).getReader();
        for (let next = await reader.read(); !next.done; next = await reader.read()) {
          const part = next.value;
          if (part.type === 'tool-input-available' && ORDER_TOOLS.has(part.toolName)) called.add(part.toolName);
          // Text is held to the end of each block: a reply saying the order changed
          // when no tool changed it is replaced with what the order really holds.
          if (part.type === 'text-delta') {
            held += part.delta;
            continue;
          }
          if (part.type === 'text-end') {
            const text = claimsOrderChange(held) && called.size === 0 ? await honestReply(sessionId) : held;
            writer.write({ type: 'text-delta', id: part.id, delta: text });
            held = '';
          }
          writer.write(part);
        }
      },
    }),
  });
}

const ORDER_TOOLS = new Set(['add_to_cart', 'remove_from_cart', 'confirm_order', 'clear_order']);

async function honestReply(sessionId: string): Promise<string> {
  const cart = await getCart(sessionId);
  return cart.lines.length === 0
    ? "Sorry, I didn't change your order. It is empty. What would you like?"
    : `Sorry, I didn't change your order. You have ${describeCart(cart)}. ` +
        `Your total with tax is ${formatMoney(cart.totalCents)}. What would you like to change?`;
}
