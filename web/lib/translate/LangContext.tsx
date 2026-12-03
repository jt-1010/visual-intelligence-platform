'use client';

import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import type { Lang } from './languages';
import { pageText, type PageText } from './ui';

type LangState = { lang: Lang | null; setLang: (lang: Lang | null) => void };

// Without a provider (the landing page) everything reads as English.
const LangContext = createContext<LangState>({ lang: null, setLang: () => {} });

/**
 * The language the customer picked, shared by the whole ordering page so the
 * header, camera, conversation, menu and order all switch together.
 */
export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang | null>(null);
  const value = useMemo(() => ({ lang, setLang }), [lang]);

  // Screen readers and the browser's own text (spellcheck, hyphenation) follow the page language.
  useEffect(() => {
    document.documentElement.lang = lang ?? 'en';
    return () => {
      document.documentElement.lang = 'en';
    };
  }, [lang]);

  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

export function useLang(): LangState {
  return useContext(LangContext);
}

export function usePageText(): PageText {
  return pageText(useLang().lang);
}
