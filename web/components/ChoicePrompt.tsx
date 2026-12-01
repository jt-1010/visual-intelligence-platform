'use client';

import type { PendingChoice } from '@/lib/interaction/transcript';

type Props = {
  choice: PendingChoice;
  onPick: (optionName: string) => void;
  /** None of the options: the terminal is told so and asks again. */
  onNone: () => void;
  disabled: boolean;
  /** 1-based options the sign model thought it saw, but was unsure of. */
  suggested?: number[];
};

/**
 * "Which one?", as buttons rather than a sentence.
 *
 * Being asked to choose is the normal shape of this conversation, not a repair
 * for something going wrong. Sign recognition knows a small vocabulary, so a
 * signer can say BURGER and cannot say "Double Quarter Pounder with Cheese" --
 * the terminal has to close that gap, every time, for most of the menu.
 *
 * Every name and price here comes from the tool result, which read them from
 * the database. That is deliberate: the model has been observed claiming it
 * added two burgers for $11.98 when nothing was added and no such price
 * existed. Whatever it says above, these buttons are the truth and they work.
 *
 * Answering by pressing one is also simply faster than signing it, and a person
 * who has just been told their signing was ambiguous should not have to sign
 * the harder word to recover.
 */
export function ChoicePrompt({ choice, onPick, onNone, disabled, suggested }: Props) {
  const more = choice.totalMatches - choice.options.length;
  const hinted = new Set(suggested ?? []);
  const hintText = (suggested ?? []).join(' or ');

  return (
    <section
      aria-label="Choose an item"
      className="shrink-0 rounded-panel border border-attention bg-attention-soft px-5 py-4"
    >
      {/*
        Deliberately not "Which burger?". The word comes from what the person
        said, and naive singularising turns "fries" into "frie" and "chicken"
        into something worse. The options directly below say what is being
        chosen far better than the heading could.
      */}
      <p className="text-[1.0625rem] font-bold text-attention">
        {choice.quantity > 1 ? `Which one? You asked for ${choice.quantity}.` : 'Which one?'}
        <span className="ml-2 font-normal text-ink-soft">
          Sign the number or tap it. Sign <strong className="font-bold text-ink">NO</strong> for none of these.
        </span>
      </p>
      {hintText && (
        <p role="status" className="mt-1.5 text-[1rem] text-ink">
          Did you sign <strong className="tnum">{hintText}</strong>? Sign it once more, or tap it.
        </p>
      )}

      <ul className="mt-3 flex flex-wrap gap-2">
        {choice.options.map((option, i) => (
          <li key={option.name}>
            <button
              type="button"
              onClick={() => onPick(option.name)}
              disabled={disabled}
              className={[
                'min-h-12 rounded-control border bg-card px-4 text-left text-[1rem] font-bold text-ink transition hover:border-action hover:bg-action-soft disabled:cursor-not-allowed disabled:opacity-40',
                hinted.has(i + 1) ? 'border-action ring-2 ring-action' : 'border-line-strong',
              ].join(' ')}
            >
              <span className="tnum mr-2 inline-flex size-7 items-center justify-center rounded-full bg-action text-[0.9375rem] text-on-action">
                {i + 1}
              </span>
              {option.name}
              <span className="tnum ml-2 font-normal text-ink-soft">{option.price}</span>
            </button>
          </li>
        ))}
        <li>
          <button
            type="button"
            onClick={onNone}
            disabled={disabled}
            className="min-h-12 rounded-control border border-line px-4 text-[1rem] text-ink-soft transition hover:border-ink-soft disabled:cursor-not-allowed disabled:opacity-40"
          >
            None of these <span className="ml-1 text-[0.875rem]">(sign NO)</span>
          </button>
        </li>
      </ul>

      {more > 0 && (
        <p className="mt-2.5 text-[0.9375rem] text-ink-soft">
          {more} more on the menu. Open Menu to see them all.
        </p>
      )}
    </section>
  );
}
