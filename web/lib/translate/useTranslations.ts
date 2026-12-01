'use client';

import { useEffect, useRef, useState } from 'react';
import type { Turn } from '@/lib/interaction/transcript';
import type { Lang } from './languages';

export type Translation = { lang: Lang; text: string } | { lang: Lang; failed: true };

/**
 * Signed turns and the terminal's finished replies, newest first so the reply
 * just given is not queued behind history. A reply still streaming is skipped:
 * translating it now would cache half a sentence.
 */
export function translatableTurns(
  turns: Turn[],
  streamingId: string | null,
): { turn: Turn; kind: 'sign' | 'reply' }[] {
  const out: { turn: Turn; kind: 'sign' | 'reply' }[] = [];
  for (let i = turns.length - 1; i >= 0; i--) {
    const turn = turns[i];
    if (turn.channel === 'sign') out.push({ turn, kind: 'sign' });
    else if (turn.role === 'terminal' && turn.id !== streamingId) out.push({ turn, kind: 'reply' });
  }
  return out;
}

/**
 * Translates signed turns and replies into `lang`, once per turn and language.
 * Returns translations keyed by turn id for the current language only.
 */
export function useTranslations(
  turns: Turn[],
  lang: Lang | null,
  streamingId: string | null,
  onTranslated?: (turnId: string, text: string, lang: Lang) => void,
): Record<string, Translation> {
  const [results, setResults] = useState<Record<string, Translation>>({});
  // Keys already requested, so re-renders never refetch.
  const requested = useRef(new Set<string>());
  const onTranslatedRef = useRef(onTranslated);
  useEffect(() => {
    onTranslatedRef.current = onTranslated;
  });

  useEffect(() => {
    if (!lang) return;
    for (const { turn, kind } of translatableTurns(turns, streamingId)) {
      const key = `${turn.id}:${lang}`;
      if (requested.current.has(key)) continue;
      requested.current.add(key);

      fetch('/api/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: turn.text, lang, kind }),
      })
        .then(async (res) => {
          const data = (await res.json()) as { translation?: string };
          if (!res.ok || !data.translation) throw new Error('translation failed');
          setResults((r) => ({ ...r, [key]: { lang, text: data.translation! } }));
          onTranslatedRef.current?.(turn.id, data.translation, lang);
        })
        .catch(() => {
          setResults((r) => ({ ...r, [key]: { lang, failed: true } }));
        });
    }
  }, [turns, lang, streamingId]);

  const current: Record<string, Translation> = {};
  if (lang) {
    for (const turn of turns) {
      const hit = results[`${turn.id}:${lang}`];
      if (hit) current[turn.id] = hit;
    }
  }
  return current;
}
