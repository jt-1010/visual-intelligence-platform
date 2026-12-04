'use client';

import { useCallback, useEffect, useRef, useState } from 'react';

export type SignEvent = {
  type: 'sign';
  label: string;
  confidence: number;
  motion: number;
  latencyMs: number;
  model: string;
};

export type SignStatus = {
  /** Which predictor the service loaded: "onnx", "stub", or "none". */
  model: string;
  /** False until a real model is trained. The UI must not imply otherwise. */
  ready: boolean;
  /** Every sign the model knows, in the order of `SignDebugWindow.probs`. */
  labels: string[];
  /** Confidence a sign needs before it is sent on. */
  threshold: number;
};

/** One of the model's best guesses for a sign it was not confident about. */
export type SignGuess = { label: string; prob: number };

/** What the model made of one window, sent only when debug is on. */
export type SignDebugWindow = {
  probs: number[];
  motion: number;
  accepted: boolean;
  /** performance.now() when it arrived, to tell a live reading from a stale one. */
  at: number;
};

const WS_URL =
  process.env.NEXT_PUBLIC_SIGN_WS_URL ?? 'ws://127.0.0.1:8000/ws/sign';

/**
 * Streams landmark frames to the recognition service.
 *
 * Two things this deliberately does NOT do:
 *
 * - It does not queue. If the socket is congested we drop the frame instead of
 *   buffering it. A sign recognised from three-second-old landmarks is worse
 *   than no recognition -- the person has already moved on, and stale
 *   predictions are how a terminal starts arguing with someone about an item they
 *   signed ten seconds ago.
 *
 * - It does not retry forever silently. The UI needs to be able to say the
 *   recogniser is offline, because "signing does nothing" with no explanation
 *   is the worst possible experience for the exact user this is built for.
 */
export function useSignSocket(
  onSign: (e: SignEvent) => void,
  debug = false,
  onGuess?: (options: SignGuess[]) => void,
) {
  const [connected, setConnected] = useState(false);
  const [droppedFrames, setDroppedFrames] = useState(0);
  const [status, setStatus] = useState<SignStatus>({ model: 'unknown', ready: false, labels: [], threshold: 0 });
  const [debugWindow, setDebugWindow] = useState<SignDebugWindow | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const onSignRef = useRef(onSign);
  const onGuessRef = useRef(onGuess);
  const retryRef = useRef(0);
  const debugRef = useRef(debug);

  // Assigned after render, not during it.
  useEffect(() => {
    onSignRef.current = onSign;
    onGuessRef.current = onGuess;
  });

  useEffect(() => {
    debugRef.current = debug;
    const ws = socketRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'debug', on: debug }));
  }, [debug]);

  useEffect(() => {
    // Scoped to THIS effect run, not to the component. React StrictMode mounts
    // effects twice in development (mount, clean up, mount again) and a ref
    // would survive that cleanup -- leaving the flag stuck true so the second
    // mount never reconnects, and the terminal reports the recogniser offline
    // while it is running perfectly.
    let cancelled = false;
    let reconnectTimer: ReturnType<typeof setTimeout>;

    const connect = () => {
      if (cancelled) return;

      const ws = new WebSocket(WS_URL);
      socketRef.current = ws;

      ws.onopen = () => {
        setConnected(true);
        retryRef.current = 0;
        if (debugRef.current) ws.send(JSON.stringify({ type: 'debug', on: true }));
      };

      ws.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data.type === 'sign') onSignRef.current(data as SignEvent);
          else if (data.type === 'guess') onGuessRef.current?.(data.options as SignGuess[]);
          else if (data.type === 'debug')
            setDebugWindow({ probs: data.probs, motion: data.motion, accepted: data.accepted, at: performance.now() });
          else if (data.type === 'status')
            setStatus({ model: data.model, ready: data.ready, labels: data.labels ?? [], threshold: data.threshold ?? 0 });
          else if (data.type === 'error') console.warn('[sign] service error:', data.message);
        } catch {
          console.warn('[sign] unparseable message', ev.data);
        }
      };

      ws.onclose = () => {
        setConnected(false);
        if (cancelled) return;
        // Back off to 5s. The service is often just not started yet in dev.
        const delay = Math.min(5000, 500 * 2 ** retryRef.current++);
        reconnectTimer = setTimeout(connect, delay);
      };

      ws.onerror = () => ws.close();
    };

    connect();

    return () => {
      cancelled = true;
      clearTimeout(reconnectTimer);
      socketRef.current?.close();
    };
  }, []);

  const send = useCallback((lm: number[]) => {
    const ws = socketRef.current;
    if (ws?.readyState !== WebSocket.OPEN) return;

    // ~600 bytes/frame at 30fps is nothing, but if the socket is genuinely
    // backed up, skipping is the correct response.
    if (ws.bufferedAmount > 32_000) {
      setDroppedFrames((n) => n + 1);
      return;
    }

    ws.send(JSON.stringify({ lm }));
  }, []);

  const reset = useCallback(() => {
    const ws = socketRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'reset' }));
  }, []);

  /** Re-arm "did you sign" offers without resetting sign recognition itself. */
  const resetGuess = useCallback((picked?: string) => {
    const ws = socketRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'guess_reset', picked }));
  }, []);

  return { connected, send, reset, resetGuess, droppedFrames, status, debugWindow };
}
