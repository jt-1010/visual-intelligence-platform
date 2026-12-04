'use client';

import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * Collects recognised signs into a phrase before sending it to the agent.
 *
 * Sending each sign the moment it is recognised would be a mistake. "BURGER"
 * alone is ambiguous - the person may be about to sign "TWO", or "NO CHEESE".
 * Firing on the first sign means the agent commits to an interpretation
 * halfway through the sentence and then has to be argued out of it.
 *
 * So we wait for a gap. Signers pause between phrases the same way speakers do,
 * and that pause is the natural sentence boundary. Terminator signs jump the
 * queue because a person who has just signed FINISH should not have to wait
 * out a timer.
 */

/**
 * How long the hands may rest before we treat the phrase as finished.
 *
 * This was 1800ms, which is a fluent signer's rhythm and far too quick for
 * someone using this terminal for the first time. People pause mid-sentence to
 * think, to glance at the menu, to work out how to sign something they have
 * never had to sign before -- and at 1800ms the terminal interrupted them and
 * answered half a request. Being cut off mid-phrase is worse than waiting: the
 * person then has to undo something they never asked for.
 *
 * So it is deliberately slower than feels natural to a fluent signer. The
 * pending signs stay on screen the whole time, so the wait is visible rather
 * than a dead pause.
 */
const PHRASE_GAP_MS = 3500;
const TERMINATORS = new Set(['FINISH', 'DONE', 'THATALL', 'THANKYOU']);

/**
 * The model's labels are lowercase and unhyphenated ("finish", "thankyou"), so
 * comparing them to 'FINISH' / 'THANK-YOU' as-is never matched, and signing
 * FINISH waited out the whole phrase gap instead of sending straight away.
 */
export function isTerminator(label: string): boolean {
  return TERMINATORS.has(label.toUpperCase().replace(/[^A-Z]/g, ''));
}

/**
 * How long the same sign is treated as still being held rather than signed again.
 *
 * The recogniser re-classifies several times a second, so one held sign arrives
 * as a burst of identical labels. Those repeats used to be appended AND to
 * restart the phrase timer, which had two effects: the buffer filled with
 * "want want want want want", and because the timer never ran down, the phrase
 * was never sent at all -- the screen just said "still signing" indefinitely.
 *
 * A deliberate repetition comes after a visible pause, which is longer than
 * this window, so it still gets through.
 */
const REPEAT_WINDOW_MS = 1200;

/**
 * `shouldHold`: while it returns true (a question is on screen waiting for an
 * answer, or the terminal is still replying), signs are collected but NOT sent
 * on the pause timer. A stray sign made while someone reads the options or
 * moves their hands into the answer used to become a phrase of its own 3.5s
 * later, which sent the conversation on and replaced the question before they
 * could choose. The hold is checked when the timer FIRES, not only when a sign
 * is added: a timer started just before the question appeared otherwise sent
 * the answer as a new message. Terminators still send at once. Call `resume`
 * when the hold may have ended, to restart the timer for anything held.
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

  // The pause timer. Re-checks the hold at the moment it fires.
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
      const buffer = bufferRef.current;
      const previous = buffer[buffer.length - 1]?.toLowerCase();
      const next = label.toLowerCase();
      // Relaxing a NO handshape can look like YES (and vice versa). Ignore
      // the trailing flip without delaying the original phrase's timer.
      if (
        (previous === 'no' && next === 'yes') ||
        (previous === 'yes' && next === 'no')
      ) return;

      const stillHolding =
        buffer.length > 0 &&
        buffer[buffer.length - 1] === label &&
        now - lastAddedAtRef.current < REPEAT_WINDOW_MS;

      // Returning BEFORE the timer is cleared is the important part: a held
      // sign must not keep postponing the phrase boundary.
      if (stillHolding) {
        lastAddedAtRef.current = now;
        return;
      }
      lastAddedAtRef.current = now;

      bufferRef.current = [...buffer, label];
      setGlosses(bufferRef.current);

      if (timerRef.current) clearTimeout(timerRef.current);

      if (isTerminator(label)) {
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
    setGlosses([]);
  }, []);

  useEffect(() => () => {
    if (timerRef.current) clearTimeout(timerRef.current);
  }, []);

    /** Signs collected but not yet sent. */
  const pending = useCallback(() => bufferRef.current.length, []);

  return { glosses, add, flush, clear, resume, pending };
}
