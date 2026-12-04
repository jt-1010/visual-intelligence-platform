'use client';

import { useEffect, useMemo, useState } from 'react';
import { rankSigns } from '@/lib/sign/debug';
import type { SignDebugWindow, SignEvent, SignStatus } from '@/lib/sign/useSignSocket';

type Props = {
  connected: boolean;
  status: SignStatus;
  window: SignDebugWindow | null;
  lastSign: SignEvent | null;
};

// The server only scores a window while the wrists are moving; older than this, the hands are at rest.
const STALE_MS = 700;

/** What the sign model thinks of every window, so "it never sees my sign" can be checked. */
export function SignDebugPanel({ connected, status, window: win, lastSign }: Props) {
  const [target, setTarget] = useState('hamburger');
  const [peak, setPeak] = useState<{ target: string; prob: number; rank: number } | null>(null);
  const [now, setNow] = useState(() => performance.now());

  // Re-render while idle so the panel can say the hands have stopped.
  useEffect(() => {
    const id = setInterval(() => setNow(performance.now()), 250);
    return () => clearInterval(id);
  }, []);

  const ranked = useMemo(
    () => (win ? rankSigns(win.probs, status.labels) : []),
    [win, status.labels],
  );
  const targetRow = ranked.find((r) => r.label === target);

  // Best the chosen sign has done since it was picked.
  useEffect(() => {
    if (!targetRow) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setPeak((p) =>
      p && p.target === target && p.prob >= targetRow.prob
        ? p
        : { target, prob: targetRow.prob, rank: targetRow.rank },
    );
  }, [targetRow, target]);

  const live = win !== null && now - win.at < STALE_MS;
  const threshold = status.threshold;
  const shownPeak = peak?.target === target ? peak : null;

  return (
    <section
      aria-label="Sign model debug"
      className="space-y-4 rounded-2xl border border-slate-700 bg-slate-900 px-5 py-4 text-slate-200"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold uppercase tracking-widest text-slate-400">
          Sign model
        </h2>
        <p className="text-sm">
          {connected ? (
            <span className="text-emerald-400">Connected</span>
          ) : (
            <span className="text-rose-400">Sign server offline (port 8000)</span>
          )}
          <span className="text-slate-500"> · model: {status.model}</span>
        </p>
      </div>

      <p className="text-sm">
        {!connected
          ? 'Start services/ml to read signs.'
          : live
            ? `Reading. Hand motion ${win!.motion.toFixed(3)}${win!.accepted ? ' · SIGN SENT' : ''}`
            : 'Hands still: the model only reads while your wrists move.'}
      </p>

      <ol className={['space-y-1.5', live ? '' : 'opacity-40'].join(' ')}>
        {ranked.slice(0, 5).map((r) => (
          <li key={r.label} className="flex items-center gap-3 text-sm">
            <span
              className={[
                'w-28 shrink-0 truncate',
                r.label === target ? 'font-bold text-amber-300' : '',
              ].join(' ')}
            >
              {r.rank}. {r.label}
            </span>
            <span className="relative h-3 flex-1 rounded bg-slate-800">
              <span
                className={[
                  'absolute inset-y-0 left-0 rounded',
                  r.prob >= threshold ? 'bg-emerald-500' : 'bg-slate-500',
                ].join(' ')}
                style={{ width: `${r.prob * 100}%` }}
              />
              {/* The confidence a sign needs before it is sent on. */}
              <span
                aria-hidden="true"
                className="absolute inset-y-[-3px] w-px bg-rose-400"
                style={{ left: `${threshold * 100}%` }}
              />
            </span>
            <span className="tnum w-12 shrink-0 text-right">{r.prob.toFixed(2)}</span>
          </li>
        ))}
        {ranked.length === 0 && (
          <li className="text-sm text-slate-500">No readings yet. Move your hands to sign.</li>
        )}
      </ol>

      <div className="flex flex-wrap items-center gap-3 border-t border-slate-700 pt-3 text-sm">
        <label className="flex items-center gap-2">
          Watching for
          <select
            value={target}
            onChange={(e) => setTarget(e.target.value)}
            className="rounded border border-slate-600 bg-slate-800 px-2 py-1"
          >
            {[...status.labels].sort().map((l) => (
              <option key={l} value={l}>
                {l}
              </option>
            ))}
          </select>
        </label>
        <span>
          now:{' '}
          {targetRow && live ? `#${targetRow.rank} at ${targetRow.prob.toFixed(2)}` : '-'}
        </span>
        <span>
          best:{' '}
          {shownPeak ? `#${shownPeak.rank} at ${shownPeak.prob.toFixed(2)}` : '-'}
        </span>
        <button
          type="button"
          onClick={() => setPeak(null)}
          className="rounded border border-slate-600 px-2 py-0.5 hover:bg-slate-800"
        >
          Reset best
        </button>
      </div>

      <p className="text-sm text-slate-400">
        Last sign sent:{' '}
        {lastSign ? `${lastSign.label} (${lastSign.confidence.toFixed(2)})` : 'none yet'}
      </p>
    </section>
  );
}
