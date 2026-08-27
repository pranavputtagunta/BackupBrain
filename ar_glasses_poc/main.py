"""BackupBrain Phase 1 desktop PoC — entry point.

Wires the pipeline modules together with queues and threads:

    [capture] --frame_queue--> [recognition] --result_queue--> [display]
    [voice]   --transcript_queue-------------------------------^
    [voice]   --latest_transcript (LatestValue)--> [rag]  (retrieval query)
    [recognition] --rag_queue--> [rag] --prompt_queue--> [display]
    [recognition] --calibration_queue--> [display]
    [display] --calibration_result_queue--> [recognition]
    [recognition] --latest_identity (LatestValue)--> [voice]  (speaker tag)
    [voice] --memory_queue--> [memory_writer] --> data/memories/*.json

Modules never import each other; all wiring happens here. The
latest_transcript holder exists because transcript_queue is consumed by
the display thread — the RAG thread reads the same information through
a non-consuming shared value instead of competing for queue items.
latest_identity works the same way in the other direction: recognition
publishes the (streak-gated) person on camera, and the voice thread
reads it to tag each transcript before handing it to the memory writer,
which persists it — closing the loop so today's conversation becomes
tomorrow's retrieval context.
Run with: python main.py   (press 'q' in a window, or Ctrl+C, to quit)
"""

from __future__ import annotations

import logging
import queue
import threading
import time

from dotenv import load_dotenv

import config
from shared_state import LatestValue
from modules import providers
from modules.capture import CaptureThread, WebcamSource
from modules.display import DisplayThread
from modules.face_recognition_module import FaceRecognitionThread
from modules.memory_writer import MemoryWriterThread
from modules.rag_pipeline import RagThread
from modules.voice import VoiceThread

logger = logging.getLogger(__name__)


def _warm_up_local_backend() -> None:
    """Check the local model is present, and absorb its cold-load cost.

    Two distinct problems, one fix. First, a configured-but-unpulled model
    404s on every call, silently disabling the entire fallback tier -- the
    previous default named a model that was never installed, so that tier had
    never once run. Second, the first generation after a cold start takes
    19-65s, and every observed ollama crash happened during exactly that cold
    load. Paying it here means the first recognized face does not, and a
    crash happens at startup where it is retryable rather than mid-session.
    """
    present = providers.model_is_available(config.OLLAMA_MODEL)
    if present is None:
        logger.warning(
            "Ollama not reachable at %s - local fallback unavailable this run",
            config.OLLAMA_TAGS_URL,
        )
        return
    if not present:
        logger.warning(
            "Ollama model %r is NOT pulled - the local fallback tier will fail. "
            "Run: ollama pull %s",
            config.OLLAMA_MODEL,
            config.OLLAMA_MODEL,
        )
        return
    logger.info("Warming up %s (cold load can take up to a minute)...", config.OLLAMA_MODEL)
    started = time.monotonic()
    if providers.OllamaGenerator().generate("Say ready.", "Reply with one word.", 120):
        logger.info("Local backend warm in %.1fs", time.monotonic() - started)
    else:
        logger.warning("Local backend warm-up failed; it may still recover on demand")


def main() -> None:
    """Start all pipeline threads and block until shutdown."""
    load_dotenv()  # GEMINI_API_KEY (optional) from .env
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format=config.LOG_FORMAT,
    )

    _warm_up_local_backend()

    shutdown_event = threading.Event()

    frame_queue: "queue.Queue" = queue.Queue(maxsize=config.FRAME_QUEUE_SIZE)
    result_queue: "queue.Queue" = queue.Queue(maxsize=config.RESULT_QUEUE_SIZE)
    transcript_queue: "queue.Queue" = queue.Queue(maxsize=config.TRANSCRIPT_QUEUE_SIZE)
    rag_queue: "queue.Queue" = queue.Queue(maxsize=config.RAG_QUEUE_SIZE)
    prompt_queue: "queue.Queue" = queue.Queue(maxsize=config.RAG_QUEUE_SIZE)
    # One memory event per transcript, so it bounds like transcript_queue.
    memory_queue: "queue.Queue" = queue.Queue(maxsize=config.TRANSCRIPT_QUEUE_SIZE)
    # Only one confirm/reject calibration prompt is ever in flight at a time.
    calibration_queue: "queue.Queue" = queue.Queue(maxsize=1)
    calibration_result_queue: "queue.Queue" = queue.Queue(maxsize=1)
    latest_transcript = LatestValue()
    latest_identity = LatestValue()

    threads = [
        CaptureThread(WebcamSource(), frame_queue, shutdown_event),
        FaceRecognitionThread(
            frame_queue,
            result_queue,
            rag_queue,
            calibration_queue,
            calibration_result_queue,
            shutdown_event,
            latest_identity=latest_identity,
        ),
        RagThread(rag_queue, prompt_queue, shutdown_event, latest_transcript=latest_transcript),
        VoiceThread(
            transcript_queue,
            shutdown_event,
            latest_transcript=latest_transcript,
            latest_identity=latest_identity,
            memory_queue=memory_queue,
        ),
        MemoryWriterThread(memory_queue, shutdown_event),
        DisplayThread(
            result_queue,
            prompt_queue,
            transcript_queue,
            calibration_queue,
            calibration_result_queue,
            shutdown_event,
        ),
    ]

    logger.info("Starting %d pipeline threads", len(threads))
    for thread in threads:
        thread.start()

    try:
        # Block until the display thread signals shutdown ('q') or Ctrl+C.
        while not shutdown_event.is_set():
            shutdown_event.wait(timeout=0.5)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down")
        shutdown_event.set()

    for thread in threads:
        thread.join(timeout=5)
        if thread.is_alive():
            logger.warning("Thread %s did not exit cleanly", thread.name)
    logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
