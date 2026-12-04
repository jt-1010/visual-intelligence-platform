import { generateText } from 'ai';
import { getConfirmedOrder } from '@/lib/agent/cart';
import { activeBackend, getModel, type Backend } from '@/lib/agent/model';
import { isLang, type Lang } from '@/lib/translate/languages';
import { namesInstructions, parseNames, ticketText } from '@/lib/translate/kitchen';

export const maxDuration = 30;

async function translateNames(names: string[], lang: Lang): Promise<string[] | null> {
  const backend = (process.env.TRANSLATE_BACKEND as Backend | undefined) ?? activeBackend();
  try {
    const result = await generateText({
      model: getModel(backend),
      instructions: namesInstructions(lang),
      prompt: JSON.stringify(names),
      temperature: 0,
      maxOutputTokens: 400,
    });
    return parseNames(result.text, names.length);
  } catch (error) {
    console.error(`[kitchen] backend=${backend} FAILED:`, error);
    return null;
  }
}

export async function POST(req: Request) {
  let body;
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: 'Expected a JSON request.' }, { status: 400 });
  }
  if (!body || typeof body !== 'object') {
    return Response.json({ error: 'Invalid request.' }, { status: 400 });
  }
  const { sessionId, orderNumber, lang } = body as {
    sessionId?: unknown;
    orderNumber?: unknown;
    lang?: unknown;
  };
  if (typeof sessionId !== 'string' || !sessionId || typeof orderNumber !== 'number') {
    return Response.json({ error: 'sessionId and orderNumber are required' }, { status: 400 });
  }
  const target = isLang(lang) ? lang : null;

  // Only a confirmed order reaches the kitchen.
  const cart = await getConfirmedOrder(sessionId, orderNumber);
  if (!cart) {
    return Response.json({ error: 'confirm the order first' }, { status: 400 });
  }

  const english = cart.lines.map((l) =>
    l.modifiers.length ? `${l.name} (${l.modifiers.map((m) => m.name).join(', ')})` : l.name,
  );
  // An untranslatable ticket still goes out in English rather than not at all.
  const names = (target && (await translateNames(english, target))) || english;
  const translated = names !== english;

  const lines = cart.lines.map((l, i) => ({ qty: l.qty, name: names[i], english: english[i] }));
  const ticketLang = translated ? target : null;
  console.log(`[kitchen] ${lines.length} lines lang=${ticketLang ?? 'en'} requested=${target ?? 'en'}`);

  return Response.json({ lines, lang: ticketLang, text: ticketText(lines, ticketLang) });
}
