'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  parseSignMessage,
  type SignEvent as ProtocolSignEvent,
  type SignFeedback,
} from './protocol';

export type SignEvent = ProtocolSignEvent;

export type SignStatus = {
  /** Which predictor the service loaded: "onnx", "onnx+application", "stub", or "none". */
  model: string;
  /** False until a real model is trained. The UI must not imply otherwise. */
  ready: boolean;
  /** Every sign the model knows, in the order of `SignDebugWindow.probs`. */
  labels: string[];
  /** Confidence a sign needs before it is sent on. */
  threshold: number;
  vocabulary?: string[];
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
 * Drops congested frames instead of queuing stale landmarks, and keeps status /
 * feedback visible so signing never appears silently dead.
 */
export function useSignSocket(
  onSign: (e: SignEvent) => void,
  debug = false,
  onGuess?: (options: SignGuess[]) => void,
) {
  const [connected, setConnected] = useState(false);
  const [droppedFrames, setDroppedFrames] = useState(0);
  const [status, setStatus] = useState<SignStatus>({
    model: 'unknown',
    ready: false,
    labels: [],
    threshold: 0,
  });
  const [debugWindow, setDebugWindow] = useState<SignDebugWindow | null>(null);
  const [feedback, setFeedback] = useState<SignFeedback | null>(null);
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
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'debug', on: debug }));
    }
  }, [debug]);

  useEffect(() => {
    let cancelled = false;
    let reconnectTimer: ReturnType<typeof setTimeout>;

    const connect = () => {
      if (cancelled) return;
      let ready = false;

      const ws = new WebSocket(WS_URL);
      socketRef.current = ws;

      ws.onopen = () => {
        if (cancelled) return;
        setConnected(true);
        retryRef.current = 0;
        ws.send(JSON.stringify({ type: 'configure', feedback: true }));
        if (debugRef.current) ws.send(JSON.stringify({ type: 'debug', on: true }));
      };

      ws.onmessage = (ev) => {
        if (cancelled) return;
        const parsed = parseSignMessage(ev.data);
        if (parsed?.type === 'sign' && ready) {
          onSignRef.current(parsed);
          return;
        }
        if (parsed?.type === 'status') {
          ready = parsed.ready;
          setStatus({
            model: parsed.model,
            ready,
            labels: parsed.vocabulary ?? [],
            threshold: 0,
            vocabulary: parsed.vocabulary,
          });
          return;
        }
        if (parsed?.type === 'feedback' && ready) {
          setFeedback(parsed);
          return;
        }
        if (parsed?.type === 'error') {
          console.warn('[sign] service error:', parsed.message);
          return;
        }
        try {
          const raw = JSON.parse(ev.data);
          if (raw?.type === 'guess' && Array.isArray(raw.options)) {
            onGuessRef.current?.(raw.options as SignGuess[]);
          } else if (raw?.type === 'debug' && Array.isArray(raw.probs)) {
            setDebugWindow({
              probs: raw.probs,
              motion: raw.motion,
              accepted: Boolean(raw.accepted),
              at: performance.now(),
            });
          } else if (raw?.type === 'status') {
            ready = Boolean(raw.ready);
            setStatus({
              model: String(raw.model ?? 'unknown'),
              ready,
              labels: Array.isArray(raw.labels) ? raw.labels : (Array.isArray(raw.vocabulary) ? raw.vocabulary : []),
              threshold: typeof raw.threshold === 'number' ? raw.threshold : 0,
              vocabulary: Array.isArray(raw.vocabulary) ? raw.vocabulary : undefined,
            });
          }
        } catch {
          console.warn('[sign] unparseable message', ev.data);
        }
      };

      ws.onclose = () => {
        if (cancelled) return;
        setConnected(false);
        setStatus({ model: 'unknown', ready: false, labels: [], threshold: 0 });
        setFeedback(null);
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

  const send = useCallback(
    (
      lm: number[],
      timestampMs?: number,
      tracking?: { handsDetected: number; handednessCollisions: number; poseMs?: number; handMs?: number },
    ) => {
      const ws = socketRef.current;
      if (ws?.readyState !== WebSocket.OPEN) return;

      if (ws.bufferedAmount > 32_000) {
        setDroppedFrames((n) => n + 1);
        return;
      }

      ws.send(JSON.stringify({ lm, timestampMs, tracking }));
    },
    [],
  );

  const reset = useCallback(() => {
    setFeedback(null);
    const ws = socketRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'reset' }));
  }, []);

  /** Re-arm "did you sign" offers without resetting sign recognition itself. */
  const resetGuess = useCallback((picked?: string) => {
    const ws = socketRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'guess_reset', picked }));
  }, []);

  return { connected, send, reset, resetGuess, droppedFrames, status, debugWindow, feedback };
}
