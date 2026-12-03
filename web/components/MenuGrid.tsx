'use client';

import { formatMoney } from '@/lib/money';
import { useLang, usePageText } from '@/lib/translate/LangContext';

export type MenuItem = {
  id: number;
  slug: string;
  name: string;
  description: string;
  category: string;
  priceCents: number;
  calories: number | null;
  imageUrl: string | null;
};

type Props = {
  categories: Record<string, MenuItem[]>;
  onPick: (item: MenuItem) => void;
  disabled?: boolean;
  /** Item names in the picked language, by English name. A tap still sends the English. */
  translated?: Record<string, string>;
};


/**
 * Touch ordering, routed through the same agent as signing and speech.
 *
 * Tapping does not change the cart directly -- it sends a message and lets the
 * agent act on it. That keeps one conversation, so the read-back at the end
 * covers everything however it was ordered, and someone can start by tapping
 * and finish by signing without the terminal losing the thread.
 */
export function MenuGrid({ categories, onPick, disabled, translated = {} }: Props) {
  const t = usePageText();
  const { lang } = useLang();
  const names = Object.keys(categories);
  if (names.length === 0) return null;

  return (
    <div className="space-y-7">
      {names.map((category) => (
        <section key={category}>
          <h3 className="mb-3 text-[1.125rem] font-bold tracking-[-0.01em]">
            {t.categories[category] ?? category}
          </h3>
          {/*
            One item per row, not a grid.

            This panel is a fixed ~23rem column, and Tailwind's responsive
            prefixes key off the VIEWPORT, not the container -- so `lg:grid-cols-3`
            kicked in on a wide screen precisely where the sidebar could least
            afford it. Cards came out 104px wide: a 56px photo, padding, and
            sixteen pixels of room for the name, which rendered every item as
            "B.." or "C..". A row gives the name the width it needs and makes
            the price easy to scan down the right edge.
          */}
          {/* Columns follow the popup's width (a container query), not the
              viewport's, so a narrow popup stays one column. */}
          <ul className="grid gap-2 @2xl:grid-cols-2 @5xl:grid-cols-3">
            {categories[category].map((item) => (
              <li key={item.slug}>
                <button
                  type="button"
                  onClick={() => onPick(item)}
                  disabled={disabled}
                  className="flex w-full items-center gap-3.5 rounded-control border border-line bg-card p-3 text-left transition hover:border-action hover:bg-action-soft focus-visible:border-action disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {item.imageUrl && (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={item.imageUrl}
                      alt=""
                      aria-hidden="true"
                      className="h-14 w-14 shrink-0 rounded-[0.4rem] object-cover"
                    />
                  )}
                  <span className="min-w-0 flex-1">
                    <span
                      lang={translated[item.name] ? (lang ?? undefined) : undefined}
                      className="block text-[1.0625rem] font-bold leading-snug"
                    >
                      {translated[item.name] ?? item.name}
                    </span>
                    {translated[item.name] && (
                      <span lang="en" className="block text-[0.875rem] text-ink-soft">
                        {item.name}
                      </span>
                    )}
                    {item.calories !== null && (
                      <span className="tnum mt-0.5 block text-[0.9375rem] text-ink-soft">
                        {t.calories(item.calories)}
                      </span>
                    )}
                  </span>
                  <span className="tnum shrink-0 text-[1.0625rem] font-bold">
                    {formatMoney(item.priceCents)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
