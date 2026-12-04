/** Keep microphone audio on the configured local ML service, never a browser vendor. */
const BASE = process.env.ML_SERVICE_URL ?? 'http://127.0.0.1:8000';
const MAX_BYTES = 16000 * 2 * 15;

export async function GET() {
  try {
    const result = await fetch(`${BASE}/speech/health`, { signal: AbortSignal.timeout(5000), cache: 'no-store' });
    return Response.json(await result.json(), { status: result.status });
  } catch {
    return Response.json({ ready: false }, { status: 503 });
  }
}

export async function POST(request: Request) {
  if (request.headers.get('content-type') !== 'audio/pcm') return Response.json({ error: 'Expected mono 16 kHz PCM16' }, { status: 415 });
  const reader = request.body?.getReader();
  if (!reader) return Response.json({ error: 'Audio is required' }, { status: 400 });
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > MAX_BYTES) { await reader.cancel(); return Response.json({ error: 'Audio exceeds 15 seconds' }, { status: 413 }); }
    chunks.push(value);
  }
  if (size < 1600 || size % 2) return Response.json({ error: 'Invalid PCM16 audio' }, { status: 400 });
  try {
    const result = await fetch(`${BASE}/speech/transcribe`, { method: 'POST',
      headers: { 'Content-Type': 'audio/pcm' }, body: Buffer.concat(chunks),
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(20000)]) });
    return Response.json(await result.json(), { status: result.status });
  } catch {
    return Response.json({ error: 'Local speech service unavailable' }, { status: 503 });
  }
}
