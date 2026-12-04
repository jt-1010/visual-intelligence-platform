"""Local speech decoding. Audio is processed in memory and is never uploaded."""
from __future__ import annotations

import argparse
import logging
import os
import re
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / 'data/speech-models'
MAX_BYTES = 16000 * 2 * 15
router = APIRouter()
DECODING = threading.Lock()


def repetitive_transcript(text: str) -> bool:
    """Reject decoder loops even when their token probability is misleadingly high."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    if len(words) < 12:
        return False
    for size in (4, 5, 6, 8):
        counts = Counter(tuple(words[i:i + size]) for i in range(len(words) - size + 1))
        most = max(counts.values(), default=0)
        if most >= 3 and most * size >= len(words) * .6:
            return True
    return False


@lru_cache(maxsize=1)
def model():
    from faster_whisper import WhisperModel
    return WhisperModel(os.environ.get('SIGNORDER_SPEECH_MODEL', 'base.en'), device='cpu',
                        compute_type='int8', cpu_threads=4, download_root=str(CACHE), local_files_only=True)


def status():
    try:
        model()
        return {'ready': True, 'model': os.environ.get('SIGNORDER_SPEECH_MODEL', 'base.en'), 'local': True}
    except (ImportError, OSError, ValueError, RuntimeError):
        return {'ready': False, 'model': 'unavailable', 'local': True}


def transcribe(pcm: bytes) -> dict:
    if len(pcm) < 1600 or len(pcm) > MAX_BYTES or len(pcm) % 2:
        raise ValueError('Expected 0.05 to 15 seconds of mono 16 kHz PCM16 audio')
    audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
    # The model's VAD is the second guard after browser energy segmentation.
    # Silence must never produce a fabricated order from Whisper's language prior.
    if np.sqrt(np.mean(audio * audio)) < .002:
        return {'text': '', 'model': 'whisper-local'}
    if not DECODING.acquire(blocking=False):
        raise HTTPException(429, 'Speech service is busy; please try again')
    try:
        segments, _ = model().transcribe(audio, language='en', beam_size=5, temperature=0,
            condition_on_previous_text=False, vad_filter=True,
            vad_parameters={'min_speech_duration_ms': 120, 'min_silence_duration_ms': 500, 'speech_pad_ms': 160})
        text = ' '.join(segment.text.strip() for segment in segments
                        if segment.avg_logprob >= -.8 and segment.no_speech_prob < .6
                        and getattr(segment, 'compression_ratio', 0) <= 2.4).strip()
        if repetitive_transcript(text):
            text = ''
        return {'text': text, 'model': 'whisper-local'}
    finally:
        DECODING.release()


@router.get('/speech/health')
def speech_health():
    return status()


@router.post('/speech/transcribe')
async def speech_transcribe(request: Request):
    if request.headers.get('content-type', '').split(';')[0] != 'audio/pcm':
        raise HTTPException(415, 'Expected audio/pcm: mono signed little-endian PCM16 at 16000 Hz')
    pcm = bytearray()
    async for chunk in request.stream():
        if len(pcm) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, 'Audio exceeds 15 seconds')
        pcm.extend(chunk)
    try:
        return await run_in_threadpool(transcribe, bytes(pcm))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (ImportError, OSError, RuntimeError) as exc:
        logging.exception('Local speech decoding failed')
        raise HTTPException(503, 'Local speech model unavailable; run python -m app.speech --download') from exc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', required=True)
    parser.parse_args()
    from faster_whisper import WhisperModel
    WhisperModel(os.environ.get('SIGNORDER_SPEECH_MODEL', 'base.en'), device='cpu', compute_type='int8', download_root=str(CACHE))
    print('Local speech model ready')
