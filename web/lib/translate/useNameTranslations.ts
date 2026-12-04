'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import type { Lang } from './languages';

/**
 * Translates short names (menu items, modifiers, sign words) into `lang`.
 * Each name is fetched once per language and kept, so switching back and forth
 * or seeing the same options again is instant. A name with no translation yet,
 * or whose translation failed, is simply absent: the English stays on screen.
 */
export function useNameTranslations(names: string[], lang: Lang | null): Record<string, string> {
  const [results, setResults] = useState<Record<string, string>>({});
  const requested = useRef(new Set<string>());
  // Joined so a fresh array with the same names does not refetch.
  const key = names.join('\n');

  useEffect(() => {
    if (!lang || !key) return;
    const missing = key.split('\n').filter((n) => !requested.current.has(`${lang}:${n}`));
    if (missing.length === 0) return;
    for (const n of missing) requested.current.add(`${lang}:${n}`);

    // The route takes at most 20 names a call; a long order goes in several.
    for (let i = 0; i < missing.length; i += 20) {
      const batch = missing.slice(i, i + 20);
      fetch('/api/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ names: batch, lang, kind: 'names' }),
      })
        .then(async (res) => {
          const data = (await res.json()) as { translations?: string[] };
          if (!res.ok || !data.translations) throw new Error('translation failed');
          setResults((r) => {
            const next = { ...r };
            batch.forEach((n, j) => (next[`${lang}:${n}`] = data.translations![j]));
            return next;
          });
        })
        .catch(() => {
          // Allow a later showing of the same names to try again.
          for (const n of batch) requested.current.delete(`${lang}:${n}`);
        });
    }
  }, [key, lang]);

  return useMemo(() => {
    const current: Record<string, string> = {};
    if (lang) {
      for (const n of key.split('\n')) {
        const hit = results[`${lang}:${n}`];
        if (hit) current[n] = hit;
      }
    }
    return current;
  }, [key, lang, results]);
}
