"""Microphone capture + Whisper transcription module.

Captures audio continuously with `sounddevice`, gates it through three
increasingly expensive filters, and transcribes what survives with a local
Whisper model. Transcripts are pushed to `transcript_queue` for the display
thread, and mirrored into an optional `LatestValue` holder so the RAG pipeline
can use the live conversation as its retrieval query without consuming from
the queue.

Each transcript is also tagged with whoever the recognition thread currently
has on camera (`latest_identity`) and handed to the memory writer thread via
`memory_queue`, which persists it into that person's memory file — so today's
conversations improve tomorrow's prompts.

**Capture is continuous.** An earlier version recorded a chunk, waited, then
transcribed, so nothing was being recorded during transcription and any word
spanning that gap was clipped. Audio now arrives on a PortAudio callback
thread into a queue that this thread drains, so recording never pauses.

**Three gates, cheapest first**, because everything that gets through becomes
a retrieval query *and* is written verbatim into someone's permanent memory
file. A false positive here is expensive and hard to notice.

1. `rms_energy` — near-free; rejects digital silence without loading anything.
2. Silero VAD — a real neural voice-activity model (~5ms). This is the gate
   that matters: Whisper confabulates fluent text from room tone that clears
   any reasonable energy threshold. A live session produced "regular oven",
   "Crack-pitch-up." and "I can't see any momentum. In your dog reaction."
   from an empty room, all of which passed the RMS gate.
3. `is_hallucination` — Whisper's own per-segment confidence, as a backstop
   for speech-like noise that reaches the decoder anyway.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, List, Optional, Tuple

import numpy as np

import config
from shared_state import LatestValue

logger = logging.getLogger(__name__)


def _load_whisper_model() -> Optional[Any]:
    """Load the local Whisper model; None if the library is unavailable."""
    try:
        import whisper
    except ImportError:
        logger.warning(
            "openai-whisper is not installed — voice transcription disabled. "
            "Install with: pip install openai-whisper"
        )
        return None
    logger.info("Loading Whisper model '%s' (first load may download weights)...", config.WHISPER_MODEL)
    model = whisper.load_model(config.WHISPER_MODEL, device=_whisper_device())
    logger.info("Whisper model loaded on %s", next(model.parameters()).device)
    return model


def _whisper_device() -> Optional[str]:
    """Resolve the configured device, falling back to CPU without CUDA.

    Left explicit rather than relying on Whisper's implicit auto-select: this
    process shares 6 GB of VRAM with two ollama models, so being able to pin
    transcription to CPU (0.48s per chunk, still 6x faster than real time) is
    a useful escape hatch.
    """
    configured = getattr(config, "WHISPER_DEVICE", "auto")
    if configured != "auto":
        return configured
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return None


def _load_vad() -> Optional[Any]:
    """Load Silero VAD; None if faster-whisper isn't installed.

    Only the VAD is borrowed from faster-whisper. Its transcription engine
    measured 0.774s per chunk on CPU against openai-whisper's 0.079s on GPU,
    and putting it on the GPU would need CUDA 12 libraries alongside this
    project's CUDA 13 torch.
    """
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError:
        logger.warning(
            "faster-whisper not installed — falling back to energy-only voice "
            "detection, which lets Whisper hallucinate on room tone. "
            "Install with: pip install faster-whisper"
        )
        return None
    return (get_speech_timestamps, VadOptions())


def rms_energy(audio: np.ndarray) -> float:
    """Root-mean-square energy of a float32 audio buffer."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def has_speech(audio: np.ndarray, vad: Optional[Any]) -> bool:
    """Does this buffer contain human speech, per Silero VAD?

    Returns True when the VAD is unavailable — failing open keeps
    transcription working (with weaker filtering) rather than silently
    muting the microphone.
    """
    if vad is None:
        return True
    get_speech_timestamps, options = vad
    try:
        return bool(get_speech_timestamps(audio, options))
    except Exception:  # noqa: BLE001 - a VAD fault must not stop transcription
        logger.debug("VAD failed; passing audio through", exc_info=True)
        return True


def is_hallucination(result: Any) -> bool:
    """Does this transcription look invented rather than heard?

    Whisper reports its own doubt per segment, so use that rather than
    guessing at a stricter energy threshold:

    - `no_speech_prob` is the model's estimate that a segment is not speech.
    - `avg_logprob` is its mean token confidence; confabulated text scores
      far lower than genuine speech.

    A segment failing either check is discarded, and a chunk with no
    surviving segments is treated as noise. Missing metadata fails open.
    """
    segments = result.get("segments") or []
    if not segments:
        return False
    confident = [
        s for s in segments
        if s.get("no_speech_prob", 0.0) < config.WHISPER_MAX_NO_SPEECH_PROB
        and s.get("avg_logprob", 0.0) > config.WHISPER_MIN_AVG_LOGPROB
    ]
    return not confident


class VoiceThread(threading.Thread):
    """Continuously records, gates, and transcribes microphone audio."""

    def __init__(
        self,
        transcript_queue: "queue.Queue[str]",
        shutdown_event: threading.Event,
        latest_transcript: Optional[LatestValue] = None,
        latest_identity: Optional[LatestValue] = None,
        memory_queue: "Optional[queue.Queue[Tuple[str, str]]]" = None,
    ) -> None:
        super().__init__(name="VoiceThread", daemon=True)
        self._transcript_queue = transcript_queue
        self._shutdown = shutdown_event
        # Falls back to private holders so run() can write unconditionally.
        self._latest_transcript = latest_transcript if latest_transcript is not None else LatestValue()
        self._latest_identity = latest_identity if latest_identity is not None else LatestValue()
        self._memory_queue = memory_queue

    def run(self) -> None:
        """Voice loop: continuous capture -> gates -> Whisper -> queues."""
        model = _load_whisper_model()
        if model is None:
            return
        vad = _load_vad()

        try:
            import sounddevice as sd
        except (ImportError, OSError):
            logger.warning("sounddevice/PortAudio unavailable — voice transcription disabled")
            return

        chunk_samples = int(config.AUDIO_SAMPLE_RATE * config.AUDIO_CHUNK_SECONDS)
        blocks: "queue.Queue[np.ndarray]" = queue.Queue()

        def on_audio(indata, _frames, _time_info, status) -> None:
            """PortAudio callback. Must return fast and never block."""
            if status:
                logger.debug("Audio input status: %s", status)
            blocks.put(indata[:, 0].copy())

        logger.info(
            "Voice capture started (continuous, %ds windows at %d Hz, VAD %s)",
            config.AUDIO_CHUNK_SECONDS,
            config.AUDIO_SAMPLE_RATE,
            "on" if vad else "OFF - energy only",
        )
        try:
            with sd.InputStream(
                samplerate=config.AUDIO_SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=on_audio,
                blocksize=config.AUDIO_BLOCK_SAMPLES,
            ):
                self._consume(blocks, chunk_samples, model, vad)
        except Exception:
            logger.exception("Audio capture failed; stopping voice thread")
            return
        logger.info("Voice thread exited")

    def _consume(
        self,
        blocks: "queue.Queue[np.ndarray]",
        chunk_samples: int,
        model: Any,
        vad: Optional[Any],
    ) -> None:
        """Assemble captured blocks into windows and transcribe each one."""
        pending: List[np.ndarray] = []
        pending_samples = 0
        while not self._shutdown.is_set():
            try:
                block = blocks.get(timeout=config.QUEUE_GET_TIMEOUT)
            except queue.Empty:
                continue
            pending.append(block)
            pending_samples += len(block)
            if pending_samples < chunk_samples:
                continue

            audio = np.concatenate(pending)
            pending, pending_samples = [], 0
            self._process(audio, model, vad)

    def _process(self, audio: np.ndarray, model: Any, vad: Optional[Any]) -> None:
        """Run one audio window through the gates and, if it survives, Whisper."""
        energy = rms_energy(audio)
        if energy < config.VAD_RMS_THRESHOLD:
            logger.debug("Window below energy threshold (%.4f); skipping", energy)
            return
        if not has_speech(audio, vad):
            logger.debug("VAD found no speech (energy %.4f); skipping", energy)
            return

        try:
            # fp16 is a no-op at this model size (measured 0.077s vs 0.080s),
            # so it stays off for parity with CPU runs.
            result = model.transcribe(audio, fp16=False, language="en")
        except Exception:
            logger.exception("Whisper transcription failed")
            return

        text = str(result.get("text", "")).strip()
        if not text:
            return
        if is_hallucination(result):
            # INFO, not DEBUG: this is the gate most likely to need tuning
            # against a particular microphone, and it is invisible otherwise.
            logger.info("Discarded low-confidence transcript: %r", text)
            return

        logger.info("Transcript: %s", text)
        self._latest_transcript.set(text)
        self._enqueue_memory_event(text)
        try:
            self._transcript_queue.put_nowait(text)
        except queue.Full:
            try:
                self._transcript_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._transcript_queue.put_nowait(text)
            except queue.Full:
                pass

    def _enqueue_memory_event(self, text: str) -> None:
        """Hand the transcript to the writer, tagged with who is on camera.

        Attribution limitation: this records what was said *while this person
        was present*, not what this person said — the patient's own speech is
        attributed to whoever they are looking at. Real speaker diarization is
        out of scope for the PoC.
        """
        if self._memory_queue is None:
            return
        name = str(self._latest_identity.get() or "")
        if not name:
            return
        try:
            self._memory_queue.put_nowait((name, text))
        except queue.Full:
            # Drop the newest rather than evicting an older unwritten line:
            # stored memory is append-only history, and the writer will drain.
            logger.warning("Memory queue full; dropping transcript for '%s'", name)
