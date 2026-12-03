'use client';

import { LANGUAGES, type Lang } from '@/lib/translate/languages';
import { usePageText } from '@/lib/translate/LangContext';

type Props = {
  value: Lang | null;
  onChange: (lang: Lang | null) => void;
};

// Each language is named in itself, so it can be found whatever the page is in.
const LANG_OPTIONS = (Object.keys(LANGUAGES) as Lang[]).map((l) => ({
  value: l as Lang | null,
  label: LANGUAGES[l].native,
}));

export function LanguagePicker({ value, onChange }: Props) {
  const t = usePageText();
  // Always "English", in English, so the way back is readable from any language.
  const options = [{ value: null as Lang | null, label: 'English' }, ...LANG_OPTIONS];
  return (
    <div role="radiogroup" aria-label={t.translateInto} className="flex shrink-0 flex-col gap-2">
      <p className="text-[0.9375rem] font-bold text-ink-soft">{t.translateInto}</p>
      <div className="flex gap-2">
        {options.map((o) => {
          const active = o.value === value;
          return (
            <button
              key={o.value ?? 'off'}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => onChange(o.value)}
              className={[
                'min-h-12 flex-1 rounded-control border-2 px-3 text-[1rem] font-bold transition',
                active
                  ? 'border-action bg-action text-on-action'
                  : 'border-line-strong bg-card text-ink hover:border-ink-soft',
              ].join(' ')}
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
