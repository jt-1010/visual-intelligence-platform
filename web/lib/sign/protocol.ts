export type SignEvent = {
  type: 'sign';
  label: string;
  confidence: number;
  motion: number;
  latencyMs: number;
  model: string;
  margin?: number;
  runnerUp?: string;
};

export type SignStatus = { model: string; ready: boolean; vocabulary?: string[] };
export type SignFeedback = {
  type: 'feedback';
  stage: 'no-hands' | 'no-body' | 'collecting' | 'idle' | 'uncertain' | 'stabilizing' | 'held' | 'recognized';
  bufferedFrames: number;
  windowFrames: number;
  motion: number;
  agreeingWindows: number;
  requiredWindows: number;
  frameIntervalMs: number | null;
  captureFps: number | null;
  label?: string;
  confidence?: number;
  margin?: number;
  runnerUp?: string;
};
type SignMessage = SignEvent | SignFeedback | ({ type: 'status' } & SignStatus) | { type: 'error'; message: string };

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const nonnegative = (value: unknown): value is number => finite(value) && value >= 0;

export function parseSignMessage(raw: string): SignMessage | null {
  try {
    const value = JSON.parse(raw);
    if (!value || typeof value !== 'object') return null;
    if (value.type === 'status' && typeof value.model === 'string' && typeof value.ready === 'boolean'
      && (value.vocabulary === undefined || (Array.isArray(value.vocabulary) && value.vocabulary.every((label: unknown) => typeof label === 'string')))) return value;
    if (value.type === 'error' && typeof value.message === 'string') return value;
    if (value.type === 'feedback') {
      if (!['no-hands', 'no-body', 'collecting', 'idle', 'uncertain', 'stabilizing', 'held', 'recognized'].includes(value.stage)
        || !Number.isInteger(value.bufferedFrames) || value.bufferedFrames < 0
        || !Number.isInteger(value.windowFrames) || value.windowFrames < 1 || value.bufferedFrames > value.windowFrames
        || !nonnegative(value.motion) || !Number.isInteger(value.agreeingWindows) || value.agreeingWindows < 0
        || !Number.isInteger(value.requiredWindows) || value.requiredWindows < 1
        || (value.frameIntervalMs !== null && !nonnegative(value.frameIntervalMs))
        || (value.captureFps !== null && !nonnegative(value.captureFps))
        || (value.confidence !== undefined && (!nonnegative(value.confidence) || value.confidence > 1))
        || (value.margin !== undefined && (!nonnegative(value.margin) || !finite(value.confidence) || value.margin > value.confidence))
        || (value.label !== undefined && typeof value.label !== 'string')
        || (value.runnerUp !== undefined && typeof value.runnerUp !== 'string')) return null;
      return value;
    }
    if (value.type !== 'sign' || typeof value.label !== 'string' || !value.label.trim()
      || typeof value.model !== 'string' || !finite(value.confidence) || value.confidence < 0 || value.confidence > 1
      || !finite(value.motion) || value.motion < 0 || !finite(value.latencyMs) || value.latencyMs < 0
      || (value.margin !== undefined && (!finite(value.margin) || value.margin < 0 || value.margin > value.confidence))) return null;
    return value;
  } catch {
    return null;
  }
}
