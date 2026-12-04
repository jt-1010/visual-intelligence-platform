export type SpeechRecognitionLike = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  start(): void;
  stop(): void;
  abort(): void;
  onstart: (() => void) | null;
  onresult: ((e: {
    resultIndex?: number;
    results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal?: boolean }>;
  }) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
};

export type RecognitionState = {
  phase: 'paused' | 'starting' | 'listening' | 'restarting' | 'error';
  error: string | null;
};

export function speechErrorMessage(error: string): string {
  switch (error) {
    case 'network': return 'Local voice service could not connect. Try again, or use signing, typing or the menu.';
    case 'activation-required': return 'Select Start microphone to enable voice input.';
    case 'service-not-allowed': return 'Local voice recognition is not ready. Check the speech service and try again.';
    case 'not-allowed': return 'Microphone permission is blocked. Allow it in your browser, then try again.';
    case 'audio-capture': return 'Microphone unavailable. Check that it is connected and try again.';
    default: return 'Voice recognition is unavailable in this browser. Try again, or use signing, typing or the menu.';
  }
}

/** Keep intentional pauses, normal silence, and service failures separate. */
export function createRecognitionController(
  rec: SpeechRecognitionLike,
  onTranscript: (text: string) => void,
  onState: (state: RecognitionState) => void,
) {
  let enabled = false;
  let running = false;
  let stopping = false;
  let disposed = false;
  let failure: string | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let startedAt = 0;
  let emptyEnds = 0;
  let heardSpeech = false;

  const publish = (phase: RecognitionState['phase']) => {
    if (!disposed) onState({ phase: failure ? 'error' : phase, error: failure });
  };
  const clearRestart = () => { clearTimeout(timer); timer = undefined; };
  const abort = () => {
    if (!running || stopping) return;
    stopping = true;
    rec.abort();
  };
  const fail = (error: string) => {
    failure = error;
    clearRestart();
    publish('error');
    abort();
  };
  const start = () => {
    if (disposed || !enabled || failure || running) return;
    clearRestart();
    running = true;
    stopping = false;
    heardSpeech = false;
    startedAt = Date.now();
    publish('starting');
    try { rec.start(); }
    catch (error) {
      running = false;
      fail(error instanceof Error && error.name === 'NotAllowedError' ? 'not-allowed' : 'service-not-allowed');
    }
  };

  rec.lang = 'en-US';
  rec.continuous = true;
  rec.interimResults = false;
  rec.onstart = () => {
    if (!enabled || failure || stopping) { abort(); return; }
    publish('listening');
  };
  rec.onresult = (event) => {
    // A stop/abort can deliver one final result; never echo the terminal's reply.
    if (!enabled || stopping || failure || disposed) return;
    const parts: string[] = [];
    for (let i = event.resultIndex ?? event.results.length - 1; i < event.results.length; i++) {
      const result = event.results[i];
      if (result?.isFinal !== false && result?.[0]?.transcript?.trim()) parts.push(result[0].transcript.trim());
    }
    if (parts.length) { heardSpeech = true; emptyEnds = 0; onTranscript(parts.join(' ')); }
  };
  rec.onerror = ({ error }) => {
    if (disposed || failure || !enabled || stopping) return;
    if (error !== 'no-speech' && error !== 'aborted') fail(error);
  };
  rec.onend = () => {
    if (disposed) return;
    const intentionallyStopped = stopping;
    running = false;
    stopping = false;
    if (failure) { publish('error'); return; }
    if (!enabled) { publish('paused'); return; }
    if (intentionallyStopped) { start(); return; }
    emptyEnds = heardSpeech || Date.now() - startedAt >= 2000 ? 0 : emptyEnds + 1;
    // Some embedded browsers expose the API but immediately end every session.
    if (emptyEnds >= 3) { fail('service-not-allowed'); return; }
    publish('restarting');
    clearRestart();
    timer = setTimeout(start, 500);
  };

  return {
    setEnabled(next: boolean) {
      enabled = next;
      if (next) start();
      else { clearRestart(); publish('paused'); abort(); }
    },
    retry() { failure = null; emptyEnds = 0; start(); },
    dispose() {
      disposed = true;
      enabled = false;
      clearRestart();
      rec.onstart = rec.onresult = rec.onerror = rec.onend = null;
      rec.abort();
    },
  };
}
