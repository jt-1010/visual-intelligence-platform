import type { SpeechRecognitionLike } from './speechRecognition';
import { AudioUtterances } from './audio';

/** Implements the existing pause/retry controller with project-local Whisper. */
export class LocalSpeechRecognition implements SpeechRecognitionLike {
  lang = 'en-US'; continuous = true; interimResults = false;
  onstart: SpeechRecognitionLike['onstart'] = null;
  onresult: SpeechRecognitionLike['onresult'] = null;
  onerror: SpeechRecognitionLike['onerror'] = null;
  onend: SpeechRecognitionLike['onend'] = null;
  private generation = 0;
  private stream?: MediaStream;
  private context?: AudioContext;
  private recorder?: AudioWorkletNode;
  private request?: AbortController;
  private pending = false;
  private utterances = new AudioUtterances();

  start() { void this.open(++this.generation); }

  private async open(generation: number) {
    const active = () => generation === this.generation;
    try {
      const context = new AudioContext({ sampleRate: 16000 });
      this.context = context;
      // resume is invoked synchronously from Retry when a browser needs a gesture.
      void context.resume().catch(() => {});
      if (context.state === 'suspended') {
        await Promise.race([context.resume(), new Promise((resolve) => setTimeout(resolve, 1200))]);
        if (!active()) return;
        if ((context.state as AudioContextState) !== 'running') throw new Error('activation-required');
      }
      if (context.sampleRate !== 16000) throw new Error('sample-rate');
      this.request = new AbortController();
      const response = await fetch('/api/speech', { signal: this.request.signal });
      if (!active()) return;
      if (!response.ok || (await response.json()).ready !== true) throw new Error('service-not-allowed');
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }, video: false });
      if (!active()) { stream.getTracks().forEach((track) => track.stop()); return; }
      this.stream = stream;
      await context.audioWorklet.addModule('/worklets/microphone.js');
      if (!active()) return;
      const node = new AudioWorkletNode(context, 'signorder-microphone');
      this.recorder = node;
      context.onstatechange = () => {
        if (active() && context.state !== 'running') this.onerror?.({ error: 'activation-required' });
      };
      node.port.onmessage = (event: MessageEvent<Float32Array>) => {
        if (!active() || this.pending) return;
        const pcm = this.utterances.push(event.data);
        if (pcm) void this.decode(pcm, generation);
      };
      node.onprocessorerror = () => this.onerror?.({ error: 'audio-capture' });
      stream.getAudioTracks().forEach((track) => { track.onended = () => { if (active()) this.onerror?.({ error: 'audio-capture' }); }; });
      context.createMediaStreamSource(stream).connect(node);
      node.connect(context.destination);
      this.onstart?.();
    } catch (error) {
      if (!active()) return;
      const code = error instanceof DOMException && ['NotAllowedError', 'SecurityError'].includes(error.name) ? 'not-allowed'
        : error instanceof DOMException && ['NotFoundError', 'NotReadableError'].includes(error.name) ? 'audio-capture'
        : error instanceof Error && error.message === 'activation-required' ? 'activation-required' : 'service-not-allowed';
      this.onerror?.({ error: code });
    }
  }

  private async decode(pcm: Int16Array, generation: number) {
    this.pending = true;
    this.request = new AbortController();
    try {
      const response = await fetch('/api/speech', { method: 'POST', headers: { 'Content-Type': 'audio/pcm' },
        body: pcm.buffer as ArrayBuffer, signal: AbortSignal.any([this.request.signal, AbortSignal.timeout(20000)]) });
      if (generation !== this.generation) return;
      if (!response.ok) throw new Error('network');
      const result = await response.json();
      if (generation !== this.generation) return;
      if (typeof result.text === 'string' && result.text.trim()) this.onresult?.({ resultIndex: 0,
        results: [Object.assign([{ transcript: result.text.trim() }], { isFinal: true })] });
    } catch {
      if (generation === this.generation) this.onerror?.({ error: 'network' });
    } finally {
      if (generation === this.generation) { this.pending = false; this.utterances.reset(); }
    }
  }

  stop() { this.abort(); }
  abort() {
    this.generation++;
    this.request?.abort();
    this.recorder?.disconnect();
    if (this.recorder) { this.recorder.port.onmessage = null; this.recorder.onprocessorerror = null; }
    this.stream?.getTracks().forEach((track) => { track.onended = null; track.stop(); });
    if (this.context) {
      this.context.onstatechange = null;
      if (this.context.state !== 'closed') void this.context.close().catch(() => {});
    }
    this.stream = undefined; this.context = undefined; this.recorder = undefined;
    this.pending = false;
    this.utterances.reset();
    queueMicrotask(() => this.onend?.());
  }
}
