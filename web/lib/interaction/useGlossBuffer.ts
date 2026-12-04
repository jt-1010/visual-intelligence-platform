'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { nextGloss, PHRASE_GAP_MS } from './gloss';

const TERMINATORS = new Set(['FINISH', 'DONE', 'THATALL', 'THANKYOU']);

export function isTerminator(label: string): boolean {
  return TERMINATORS.has(label.toUpperCase().replace(/[^A-Z]/g, ''));
}

/**
 * Wait for a pause or terminator; held signs must not restart the timer,
 * and prompts on screen can hold automatic flush until answered.
 */
export function useGlossBuffer(
  onPhrase: (glosses: string[]) => void,
  shouldHold?: () => boolean,
) {
  const [glosses, setGlosses] = useState<string[]>([]);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const bufferRef = useRef<string[]>([]);
  const lastAddedAtRef = useRef(0);
  const onPhraseRef = useRef(onPhrase);
  const shouldHoldRef = useRef(shouldHold);

  useEffect(() => {
    onPhraseRef.current = onPhrase;
    shouldHoldRef.current = shouldHold;
  });

  const flush = useCallback(() => {
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = null;
    const phrase = bufferRef.current;
    bufferRef.current = [];
    setGlosses([]);
    if (phrase.length > 0) onPhraseRef.current(phrase);
  }, []);

  const timedFlush = useCallback(() => {
    timerRef.current = null;
    if (shouldHoldRef.current?.()) return;
    flush();
  }, [flush]);

  const resume = useCallback(() => {
    if (timerRef.current || bufferRef.current.length === 0) return;
    if (shouldHoldRef.current?.()) return;
    timerRef.current = setTimeout(timedFlush, PHRASE_GAP_MS);
  }, [timedFlush]);

  const add = useCallback(
    (label: string) => {
      const now = Date.now();
      const decision = nextGloss(bufferRef.current, label, lastAddedAtRef.current, now);
      lastAddedAtRef.current = decision.lastSeenAt;
      if (!decision.changed) return;
      bufferRef.current = decision.glosses;
      setGlosses(bufferRef.current);

      if (timerRef.current) clearTimeout(timerRef.current);

      if (decision.terminate) {
        flush();
        return;
      }

      if (shouldHoldRef.current?.()) {
        timerRef.current = null;
        return;
      }
      timerRef.current = setTimeout(timedFlush, PHRASE_GAP_MS);
    },
    [flush, timedFlush],
  );

  const clear = useCallback(() => {
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = null;
    bufferRef.current = [];
    lastAddedAtRef.current = 0;
    setGlosses([]);
  }, []);

  useEffect(() => () => {
    if (timerRef.current) clearTimeout(timerRef.current);
  }, []);

  const pending = useCallback(() => bufferRef.current.length, []);

  return { glosses, add, flush, clear, resume, pending };
}
