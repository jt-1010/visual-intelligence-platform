'use client';

import type { SignGuess } from '@/lib/sign/useSignSocket';

type Props = {
  options: SignGuess[];
  onPick: (label: string) => void;
  onDismiss: () => void;
};

// Asked instead of auto-picking: the model's first guess was usually the wrong food.
export function SignGuessPrompt({ options, onPick, onDismiss }: Props) {
  return (
    <section
      aria-label="Did you sign"
      className="shrink-0 rounded-panel border border-attention bg-attention-soft px-5 py-4"
    >
      <p className="text-[1.0625rem] font-bold text-attention">
        Did you sign one of these?
        <span className="ml-2 font-normal text-ink-soft">
          Sign the number or tap it. Sign <strong className="font-bold text-ink">NO</strong> for none of these.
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
              {option.label}
            </button>
          </li>
        ))}
        <li>
          <button
            type="button"
            onClick={onDismiss}
            className="min-h-12 rounded-control border border-line px-4 text-[1rem] text-ink-soft transition hover:border-ink-soft"
          >
            None of these <span className="ml-1 text-[0.875rem]">(sign NO)</span>
          </button>
        </li>
      </ul>
    </section>
  );
}
