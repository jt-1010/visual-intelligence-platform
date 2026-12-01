import { generateText } from 'ai';
import { activeBackend, getModel, type Backend } from '@/lib/agent/model';
import {
  cleanReplyTranslation,
  cleanTranslation,
  isLang,
  replyTranslationInstructions,
  replyTranslationPrompt,
  translationInstructions,
  translationPrompt,
} from '@/lib/translate/languages';

export const maxDuration = 30;

export async function POST(req: Request) {
  const started = performance.now();
  const { text, lang, kind } = (await req.json()) as { text?: unknown; lang?: unknown; kind?: unknown };
  // 'reply' is the terminal's English; anything else is the customer's sign gloss.
  const isReply = kind === 'reply';

  if (typeof text !== 'string' || !text.trim()) {
    return Response.json({ error: 'text is required' }, { status: 400 });
  }
  if (!isLang(lang)) {
    return Response.json({ error: 'unsupported language' }, { status: 400 });
  }

  // TRANSLATE_BACKEND lets translation run on local Qwen while ordering uses another backend.
  const backend = (process.env.TRANSLATE_BACKEND as Backend | undefined) ?? activeBackend();

  try {
    const result = await generateText({
      model: getModel(backend),
      instructions: isReply ? replyTranslationInstructions(lang) : translationInstructions(lang),
      prompt: isReply ? replyTranslationPrompt(text, lang) : translationPrompt(text, lang),
      temperature: 0,
      maxOutputTokens: isReply ? 400 : 120,
    });
    const translation = isReply
      ? cleanReplyTranslation(result.text, lang)
      : cleanTranslation(result.text, lang);
    console.log(
      `[translate] backend=${backend} lang=${lang} ${Math.round(performance.now() - started)}ms`,
    );
    if (!translation) {
      return Response.json({ error: 'empty translation' }, { status: 502 });
    }
    return Response.json({ translation, lang });
  } catch (error) {
    console.error(`[translate] backend=${backend} FAILED:`, error);
    return Response.json({ error: 'translation failed' }, { status: 502 });
  }
}
