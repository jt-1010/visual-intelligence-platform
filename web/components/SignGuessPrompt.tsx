'use client';

import type { SignGuess } from '@/lib/sign/useSignSocket';
import type { Lang } from '@/lib/translate/languages';
import { choiceText } from '@/lib/translate/ui';
import { useNameTranslations } from '@/lib/translate/useNameTranslations';

type Props = {
  options: SignGuess[];
  onPick: (label: string) => void;
  onDismiss: () => void;
  /** The language the customer picked; the words are shown in it. */
  lang?: Lang | null;
};

// Asked instead of auto-picking: the model's first guess was usually the wrong food.
export function SignGuessPrompt({ options, onPick, onDismiss, lang = null }: Props) {
  const t = choiceText(lang);
  const translated = useNameTranslations(
    options.map((o) => o.label),
    lang,
  );
  return (
    <section
      aria-label="Did you sign"
      className="shrink-0 rounded-panel border border-attention bg-attention-soft px-5 py-4"
    >
      <p className="text-[1.0625rem] font-bold text-attention">
        {t.didYouSignOneOf}
        <span className="ml-2 font-normal text-ink-soft">
          {t.signOrTap} {t.noneHintBefore} <strong className="font-bold text-ink">NO</strong> {t.noneHintAfter}
        </span>
      </p>

      <ul className="mt-3 flex flex-wrap gap-2">
        {options.map((option, i) => (
          <li key={option.label}>
            <button
              type="button"
              onClick={() => onPick(option.label)}
              className="min-h-12 rounded-control border border-line-strong bg-card px-4 text-left text-[1rem] font-bold capitalize text-ink transition hover:border-action hover:bg-action-soft"
            >
              <span className="tnum mr-2 inline-flex size-7 items-center justify-center rounded-full bg-action text-[0.9375rem] text-on-action">
                {i + 1}
              </span>
              <span lang={translated[option.label] ? (lang ?? undefined) : undefined}>
                {translated[option.label] ?? option.label}
              </span>
              {translated[option.label] && (
                <span lang="en" className="ml-2 font-normal text-ink-soft">
                  {option.label}
                </span>
              )}
            </button>
          </li>
        ))}
        <li>
          <button
            type="button"
            onClick={onDismiss}
            className="min-h-12 rounded-control border border-line px-4 text-[1rem] text-ink-soft transition hover:border-ink-soft"
          >
            {t.noneOfThese} <span className="ml-1 text-[0.875rem]">{t.signNo}</span>
          </button>
        </li>
      </ul>
    </section>
  );
}
