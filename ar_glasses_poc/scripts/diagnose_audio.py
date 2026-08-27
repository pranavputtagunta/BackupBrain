"""Show what each voice gate does to real microphone audio.

Transcripts pass through three filters before reaching the display, and when
speech goes missing the useful question is *which* one ate it. This records
from the real microphone exactly as `VoiceThread` does and reports every
window unconditionally -- including the ones that were rejected, and why.

Run from ar_glasses_poc/ and talk at the microphone:
    python scripts/diagnose_audio.py
    python scripts/diagnose_audio.py --seconds 20 --no-whisper
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import time
from typing import List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from modules import voice


def diagnose(seconds: int, use_whisper: bool) -> None:
    """Record for `seconds` and print a per-window gate report."""
    import sounddevice as sd

    print(f"default input device : {sd.query_devices(kind='input')['name']}")
    print(f"VAD_RMS_THRESHOLD    : {config.VAD_RMS_THRESHOLD}")
    print(f"window               : {config.AUDIO_CHUNK_SECONDS}s @ {config.AUDIO_SAMPLE_RATE} Hz")

    vad = voice._load_vad()
    print(f"silero VAD           : {'loaded' if vad else 'NOT AVAILABLE'}")

    model = voice._load_whisper_model() if use_whisper else None
    print(f"\nRecording {seconds}s -- TALK NOW.\n")
    print(f"{'#':>3} {'rms':>8} {'gate1':>6} {'speech':>7} {'gate2':>6}  transcript / reason")
    print("-" * 78)

    blocks: "queue.Queue[np.ndarray]" = queue.Queue()

    def on_audio(indata, _frames, _time, status) -> None:
        blocks.put(indata[:, 0].copy())

    chunk_samples = config.AUDIO_SAMPLE_RATE * config.AUDIO_CHUNK_SECONDS
    pending: List[np.ndarray] = []
    pending_n = 0
    index = 0
    deadline = time.monotonic() + seconds

    with sd.InputStream(
        samplerate=config.AUDIO_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=on_audio,
        blocksize=config.AUDIO_BLOCK_SAMPLES,
    ):
        while time.monotonic() < deadline:
            try:
                block = blocks.get(timeout=0.1)
            except queue.Empty:
                continue
            pending.append(block)
            pending_n += len(block)
            if pending_n < chunk_samples:
                continue
            audio = np.concatenate(pending)
            pending, pending_n = [], 0
            index += 1
            _report(index, audio, vad, model)

    print("-" * 78)
    print("If rms is ~0.000 the microphone is not being captured at all.")
    print("If gate1 passes but 'speech' is 0, Silero VAD is rejecting your voice:")
    print("  raise VAD threshold sensitivity by LOWERING VadOptions.threshold (default 0.5).")
    print("If both gates pass but the transcript is empty, Whisper heard nothing.")


def _report(index: int, audio: np.ndarray, vad, model) -> None:
    """Print one window's journey through the gates."""
    rms = voice.rms_energy(audio)
    gate1 = rms >= config.VAD_RMS_THRESHOLD

    regions: Optional[list] = None
    if vad is not None:
        get_speech_timestamps, options = vad
        try:
            regions = get_speech_timestamps(audio, options)
        except Exception as exc:  # noqa: BLE001
            print(f"{index:>3} {rms:>8.4f} {'-':>6} {'ERR':>7} {'-':>6}  VAD raised {type(exc).__name__}")
            return
    n_speech = len(regions) if regions is not None else -1
    gate2 = n_speech != 0

    if not gate1:
        print(f"{index:>3} {rms:>8.4f} {'DROP':>6} {n_speech:>7} {'-':>6}  below VAD_RMS_THRESHOLD")
        return
    if not gate2:
        print(f"{index:>3} {rms:>8.4f} {'pass':>6} {n_speech:>7} {'DROP':>6}  Silero VAD found no speech")
        return
    if model is None:
        print(f"{index:>3} {rms:>8.4f} {'pass':>6} {n_speech:>7} {'pass':>6}  (whisper skipped)")
        return

    result = model.transcribe(audio, fp16=False, language="en")
    text = str(result.get("text", "")).strip()
    segments = result.get("segments") or []
    worst = min((s.get("avg_logprob", 0.0) for s in segments), default=0.0)
    nsp = max((s.get("no_speech_prob", 0.0) for s in segments), default=0.0)
    verdict = "DROP3" if voice.is_hallucination(result) else "pass"
    print(
        f"{index:>3} {rms:>8.4f} {'pass':>6} {n_speech:>7} {verdict:>6}  "
        f"{text[:38]!r} (logprob {worst:.2f}, no_speech {nsp:.2f})"
    )


def main() -> None:
    """Parse args and run the diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--no-whisper", action="store_true", help="gates only, much faster to start")
    args = parser.parse_args()
    diagnose(args.seconds, use_whisper=not args.no_whisper)


if __name__ == "__main__":
    main()
