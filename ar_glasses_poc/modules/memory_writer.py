"""Transcript -> per-person memory persistence module.

Closes the loop that `append_memory_event` was written for: the voice
thread already drives retrieval with live transcripts, but nothing in
the desktop PoC ever wrote those transcripts back to disk. This thread
consumes `(name, text)` pairs from `memory_queue` and appends each one
to `data/memories/{name}.json`.

Writes happen on their own thread because they touch the filesystem
(and occasionally rebuild a conversation summary) — doing that inline
in the voice loop would stall audio capture during the next chunk.

Attribution limitation: the `name` is simply whoever the recognition
thread currently has on camera, so EVERY transcript in a session gets
attributed to that person — including the patient's own speech, and
including anything said by someone standing off-frame. Real speaker
diarization (voice-print clustering / per-speaker embeddings) is out of
scope for this PoC; treat stored `recent_conversations` as "things said
while this person was present", not "things this person said".
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Tuple

import config
from modules.rag_pipeline import append_memory_event

logger = logging.getLogger(__name__)

# Sentinel the recognition thread publishes for a face it cannot place;
# transcripts recorded against it have no memory file to belong to.
UNKNOWN_NAME = "Unknown"


class MemoryWriterThread(threading.Thread):
    """Persists live transcripts into the speaker's memory file.

    Queue payload: `(name, text)` — `name` as published by the
    recognition thread (already streak-gated, `""` when nobody trusted
    is on camera), `text` as transcribed by Whisper.

    Events for an empty or "Unknown" name are dropped here; empty text
    and consecutive duplicates are rejected by `append_memory_event`
    itself, so this thread deliberately does not re-check them.
    """

    def __init__(
        self,
        memory_queue: "queue.Queue[Tuple[str, str]]",
        shutdown_event: threading.Event,
        memories_dir: str = config.MEMORIES_DIR,
    ) -> None:
        super().__init__(name="MemoryWriterThread", daemon=True)
        self._memory_queue = memory_queue
        self._shutdown = shutdown_event
        self._memories_dir = memories_dir

    def run(self) -> None:
        """Writer loop: drain transcript events until shutdown."""
        while not self._shutdown.is_set():
            try:
                name, text = self._memory_queue.get(timeout=config.QUEUE_GET_TIMEOUT)
            except queue.Empty:
                continue

            if not self._is_attributable(name):
                logger.debug("Skipping transcript with no trusted speaker: %.60r", text)
                continue

            try:
                append_memory_event(
                    name=name,
                    transcript_text=text,
                    memories_dir=self._memories_dir,
                )
            except Exception:
                # A bad write must never take down the writer thread —
                # the next transcript should still get a chance.
                logger.exception("Failed to persist memory event for '%s'", name)
        logger.info("Memory writer thread exited")

    @staticmethod
    def _is_attributable(name: str) -> bool:
        """True when this name identifies a real person we can store against."""
        clean = str(name or "").strip()
        return bool(clean) and clean.lower() != UNKNOWN_NAME.lower()
