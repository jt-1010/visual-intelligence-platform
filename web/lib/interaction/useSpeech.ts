'use client';

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { createRecognitionController, type RecognitionState, type SpeechRecognitionLike } from './speechRecognition';
import { LocalSpeechRecognition } from './localSpeech';

/**
 * Browser text-to-speech. Microphone recognition below uses local Whisper.
 *
 * TTS speaks sentence by sentence as the response streams, rather than waiting
 * for the whole message. On a two-sentence reply that is roughly a second of
 * perceived latency removed for a blind user, who has nothing to look at while
 * the text fills in -- for them the spoken output IS the interface, so its
 * latency is the system's latency.
 */

declare global {
  interface Window {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  }
}

/**
 * Capability detection that survives server rendering.
 *
 * `typeof window` checks during render cause a hydration mismatch, and setting
 * the flag in an effect causes a cascading render. useSyncExternalStore exists
 * for exactly this: it hands React a different snapshot on the server (false)
 * and the client (the real answer) without either problem.
 */
const NEVER_CHANGES = () => () => {};
const serverFalse = () => false;

/** Split off complete sentences, leaving any trailing partial behind. */
function completeSentences(text: string): { sentences: string[]; rest: string } {
  const sentences: string[] = [];
  // A sentence ends at punctuation followed by whitespace, so "$5.49" is not split
  // into "$5." and "49.". The final sentence has no trailing space and waits for flush.
  const re = /[\s\S]*?[.!?]+["')\]]*\s+/g;
  let lastIndex = 0;
  let m: RegExpExecArray | null;

  while ((m = re.exec(text)) !== null) {
    sentences.push(m[0].trim());
    lastIndex = re.lastIndex;
  }

  return { sentences, rest: text.slice(lastIndex) };
}

export function useSpeech() {
  const [speaking, setSpeaking] = useState(false);
  const spoken = useRef({ id: '', upTo: 0 });
  // Utterances queued but not finished: waiting for onstart left a gap where
  // the microphone reopened and heard the terminal's first words.
  const queued = useRef({ count: 0, generation: 0 });

  const supported = useSyncExternalStore(
    NEVER_CHANGES,
    () => 'speechSynthesis' in window,
    serverFalse,
  );

  const enqueue = useCallback((text: string, lang?: string) => {
    if (!text.trim() || typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.02;
    utterance.pitch = 1.0;
    if (lang) {
      utterance.lang = lang;
      // Without a matching voice the browser reads Chinese with an English voice.
      const prefix = lang.split('-')[0];
      const voices = window.speechSynthesis.getVoices();
      const voice =
        voices.find((v) => v.lang.replace('_', '-') === lang) ??
        voices.find((v) => v.lang.toLowerCase().startsWith(prefix));
      if (voice) utterance.voice = voice;
    }
    const generation = queued.current.generation;
    const done = () => {
      if (generation !== queued.current.generation) return;
      queued.current.count = Math.max(0, queued.current.count - 1);
      if (queued.current.count === 0) setSpeaking(false);
    };
    utterance.onend = done;
    utterance.onerror = done;
    queued.current.count++;
    setSpeaking(true);
    window.speechSynthesis.speak(utterance);
  }, []);

  /**
   * Feed the growing assistant message. Speaks each sentence once, the moment
   * it is complete.
   */
  // Progress is per message id: a reply already spoken can never be re-spoken by a
  // re-render, and a new reply always starts from its first character.
  const progress = useCallback((messageId: string) => {
    if (spoken.current.id !== messageId) spoken.current = { id: messageId, upTo: 0 };
    return spoken.current;
  }, []);

  const speakStreaming = useCallback(
    (messageId: string, fullText: string) => {
      const p = progress(messageId);
      const { sentences, rest } = completeSentences(fullText.slice(p.upTo));
      if (sentences.length === 0) return;

      p.upTo = fullText.length - rest.length;
      for (const s of sentences) enqueue(s);
    },
    [enqueue, progress],
  );

  /** Flush whatever is left when the stream ends mid-sentence. */
  const flush = useCallback(
    (messageId: string, fullText: string) => {
      const p = progress(messageId);
      const rest = fullText.slice(p.upTo).trim();
      p.upTo = fullText.length;
      if (rest) enqueue(rest);
    },
    [enqueue, progress],
  );

  const cancel = useCallback(() => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    queued.current = { count: 0, generation: queued.current.generation + 1 };
    setSpeaking(false);
  }, []);

  /** Speak a whole line in another language, e.g. a translation ('es-ES'). */
  const speakIn = useCallback((text: string, lang: string) => enqueue(text, lang), [enqueue]);

  return { speakStreaming, flush, speakIn, cancel, speaking, supported };
}

/**
 * Always-on listening, with the microphone closed while the terminal talks.
 *
 * Pressing a button before speaking is a
 * barrier for exactly the people this terminal is for -- someone with limited
 * motor control, or a blind customer who cannot find the button -- so the
 * caller keeps this true and simply talks.
 *
 * The hard part is that an open microphone hears the terminal's own voice and
 * transcribes it back as a customer utterance, which answers itself, which it
 * then hears again. The caller closes the microphone while speech is playing by
 * passing `enabled: false`, and this hook makes that cheap: the recogniser is
 * stopped and restarted rather than rebuilt, so no audio is captured from the
 * speakers at all. Browser echo cancellation is not enough on its own, because
 * laptop speakers and microphone share a chassis.
 *
 * Local capture survives normal silence. Service or permission failures
 * stay visible until retry() instead of cycling the microphone indefinitely.
 */
export function useSpeechRecognition(
  onTranscript: (text: string) => void,
  enabled = false,
) {
  const [state, setState] = useState<RecognitionState>({ phase: 'paused', error: null });
  const controllerRef = useRef<ReturnType<typeof createRecognitionController> | null>(null);
  const onTranscriptRef = useRef(onTranscript);
  // Read by handlers that outlive the render they were created in.
  const enabledRef = useRef(enabled);

  // Written after render, never during it: a ref mutated mid-render can be
  // read by a concurrent render that then sees a stale callback.
  useEffect(() => {
    onTranscriptRef.current = onTranscript;
  });

  const supported = useSyncExternalStore(
    NEVER_CHANGES,
    () => Boolean(navigator.mediaDevices && 'getUserMedia' in navigator.mediaDevices && window.AudioContext && window.AudioWorkletNode),
    serverFalse,
  );

  useEffect(() => {
    if (!navigator.mediaDevices || !('getUserMedia' in navigator.mediaDevices) || !window.AudioContext || !window.AudioWorkletNode) return;
    const controller = createRecognitionController(new LocalSpeechRecognition(), (text) => onTranscriptRef.current(text), setState);
    controllerRef.current = controller;
    controller.setEnabled(enabledRef.current);
    return () => {
      controller.dispose();
      controllerRef.current = null;
    };
  }, []);

  // Open and close the microphone as the caller asks. This runs whenever
  // `enabled` flips, which is how the terminal stays deaf while it is talking.
  useEffect(() => {
    enabledRef.current = enabled;
    controllerRef.current?.setEnabled(enabled);
  }, [enabled]);

  const retry = useCallback(() => controllerRef.current?.retry(), []);
  return { listening: enabled && state.phase === 'listening', supported, state, retry };
}
