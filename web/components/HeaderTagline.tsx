'use client';

import { usePageText } from '@/lib/translate/LangContext';

export function HeaderTagline() {
  const t = usePageText();
  return <span className="text-[0.9375rem] font-normal text-ink-soft">{t.orderHere}</span>;
}
