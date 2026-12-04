/** Segment microphone energy; the server also applies a trained speech VAD. */
export class AudioUtterances {
  private chunks: Float32Array[] = [];
  private lead: Float32Array[] = [];
  private silent = 0;
  private voiced = 0;
  private samples = 0;

  constructor(private readonly rate = 16000) {}

  push(chunk: Float32Array): Int16Array | null {
    const rms = Math.sqrt(chunk.reduce((sum, sample) => sum + sample * sample, 0) / chunk.length);
    const speech = rms >= .008;
    if (!this.chunks.length) {
      this.lead.push(chunk);
      if (this.lead.length > 3) this.lead.shift();
      if (!speech) return null;
      this.chunks = this.lead;
      this.lead = [];
      this.samples = this.chunks.reduce((sum, part) => sum + part.length, 0);
    } else {
      this.chunks.push(chunk);
      this.samples += chunk.length;
    }
    this.voiced += speech ? chunk.length : 0;
    this.silent = speech ? 0 : this.silent + chunk.length;
    if (this.silent < this.rate * .7 && this.samples < this.rate * 12) return null;
    const pcm = this.voiced >= this.rate * .2 ? new Int16Array(this.samples) : null;
    if (pcm) {
      let offset = 0;
      for (const part of this.chunks) for (const sample of part) pcm[offset++] = Math.round(Math.max(-1, Math.min(1, sample)) * (sample < 0 ? 32768 : 32767));
    }
    this.reset();
    return pcm;
  }

  reset() { this.chunks = []; this.lead = []; this.silent = this.voiced = this.samples = 0; }
}
