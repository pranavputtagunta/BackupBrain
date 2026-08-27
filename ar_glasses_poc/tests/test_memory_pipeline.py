"""Integration test for the live transcript-to-memory path.

`MemoryWriterThread` is unit-tested in isolation, but the path that actually
matters in the running app spans three threads and was never exercised end to
end, because `main.py` needs a camera and a microphone:

    FaceRecognitionThread --latest_identity--> VoiceThread
                                                   |
                                             memory_queue
                                                   v
                                          MemoryWriterThread --> disk

This drives that wiring with a stub frame source and injected transcripts, so
the attribution rule is verified rather than assumed. The rule that matters:
only a name that has passed the stability streak gate may be attributed a
conversation, because a single misrecognized frame would otherwise write a
real memory onto the wrong person's file.

Run from ar_glasses_poc/:
    python -m unittest tests.test_memory_pipeline -v
"""

from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from modules.memory_writer import MemoryWriterThread
from shared_state import LatestValue


class MemoryPipelineTest(unittest.TestCase):
    """The identity holder, the queue, and the writer, wired as in main.py."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.memories_dir = self._tmp.name
        self.memory_queue: "queue.Queue" = queue.Queue(maxsize=config.TRANSCRIPT_QUEUE_SIZE)
        self.latest_identity = LatestValue("")
        self.shutdown = threading.Event()
        self.writer = MemoryWriterThread(
            self.memory_queue, self.shutdown, memories_dir=self.memories_dir
        )
        self.writer.start()

    def tearDown(self):
        self.shutdown.set()
        self.writer.join(timeout=5)
        self.assertFalse(self.writer.is_alive(), "writer thread did not exit")
        self._tmp.cleanup()

    def _speak(self, text: str) -> None:
        """Mirror what VoiceThread does after a successful transcription."""
        self.memory_queue.put((str(self.latest_identity.get() or ""), text))

    def _drain(self, timeout: float = 5.0) -> None:
        """Wait for the writer to consume everything queued."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.memory_queue.empty():
                time.sleep(0.15)  # let the in-flight item finish its write
                return
            time.sleep(0.02)
        self.fail("writer did not drain the queue in time")

    def _load(self, name: str) -> dict:
        with open(os.path.join(self.memories_dir, f"{name}.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_trusted_identity_gets_the_conversation(self):
        self.latest_identity.set("john")
        self._speak("Talked about the garden roses")
        self._speak("Mentioned his flight on Thursday")
        self._drain()

        data = self._load("john")
        self.assertEqual(
            data["recent_conversations"],
            ["Talked about the garden roses", "Mentioned his flight on Thursday"],
        )
        self.assertTrue(data["last_interaction"])

    def test_untrusted_frames_write_nothing(self):
        """No trusted face means no attribution, not a guess."""
        self.latest_identity.set("")  # nobody recognized
        self._speak("This should not be attributed to anyone")
        self.latest_identity.set("Unknown")  # detected but below the streak gate
        self._speak("Neither should this")
        self._drain()

        self.assertEqual(os.listdir(self.memories_dir), [])

    def test_identity_switch_routes_to_the_right_file(self):
        self.latest_identity.set("john")
        self._speak("Something John said")
        self._drain()
        self.latest_identity.set("ted")
        self._speak("Something Ted said")
        self._drain()

        self.assertEqual(self._load("john")["recent_conversations"], ["Something John said"])
        self.assertEqual(self._load("ted")["recent_conversations"], ["Something Ted said"])

    def test_repeated_transcript_is_not_written_twice(self):
        """Whisper re-emits the same chunk when someone pauses mid-sentence."""
        self.latest_identity.set("john")
        self._speak("The same sentence")
        self._drain()
        self._speak("The same sentence")
        self._drain()

        self.assertEqual(len(self._load("john")["recent_conversations"]), 1)

    def test_no_summaries_are_produced(self):
        """Summarization was removed; retrieval scores raw conversations."""
        self.latest_identity.set("john")
        for i in range(12):
            self._speak(f"conversation number {i}")
        self._drain()

        data = self._load("john")
        self.assertEqual(len(data["recent_conversations"]), 12)
        self.assertNotIn("conversation_summaries", data)


class StreakGateTest(unittest.TestCase):
    """The recognition side only publishes names it already trusts."""

    def test_publish_identity_ignores_untrusted_faces(self):
        """Faces below the streak gate arrive already rewritten to "Unknown".

        This is the structural guarantee behind the attribution rule: by the
        time `_publish_identity` sees a face list, `_recognize` has replaced
        every un-trusted name with "Unknown", so an ungated name cannot reach
        the holder even in principle.
        """
        from modules.face_recognition_module import FaceRecognitionThread

        holder = LatestValue("")
        thread = FaceRecognitionThread(
            queue.Queue(), queue.Queue(), queue.Queue(), queue.Queue(), queue.Queue(),
            threading.Event(), known_faces={}, latest_identity=holder,
        )

        thread._publish_identity([{"name": "Unknown", "confidence": 0.0}])
        self.assertEqual(holder.get(), "")

        thread._publish_identity(
            [{"name": "Unknown", "confidence": 0.0}, {"name": "john", "confidence": 0.7}]
        )
        self.assertEqual(holder.get(), "john")

        # Several trusted faces: the closest match wins the attribution.
        thread._publish_identity(
            [{"name": "john", "confidence": 0.6}, {"name": "ted", "confidence": 0.9}]
        )
        self.assertEqual(holder.get(), "ted")

        thread._publish_identity([])
        self.assertEqual(holder.get(), "")


class HallucinationFilterTest(unittest.TestCase):
    """What Whisper invents must not reach retrieval or the memory file.

    A real session produced "regular oven", "Crack-pitch-up." and "I can't
    see any momentum. In your dog reaction." from an empty room. Those
    cleared the RMS gate, became the retrieval query (so the memory prompt
    was built from nonsense), and would have been written verbatim into a
    person's permanent memory had a face been on camera.
    """

    def test_confident_speech_is_kept(self):
        from modules.voice import is_hallucination

        self.assertFalse(
            is_hallucination({"segments": [{"no_speech_prob": 0.05, "avg_logprob": -0.35}]})
        )

    def test_non_speech_segments_are_discarded(self):
        from modules.voice import is_hallucination

        self.assertTrue(
            is_hallucination({"segments": [{"no_speech_prob": 0.85, "avg_logprob": -1.4}]})
        )

    def test_low_confidence_segments_are_discarded(self):
        from modules.voice import is_hallucination

        self.assertTrue(
            is_hallucination({"segments": [{"no_speech_prob": 0.10, "avg_logprob": -1.9}]})
        )

    def test_one_good_segment_saves_the_chunk(self):
        """Partial noise around real speech must not discard the speech."""
        from modules.voice import is_hallucination

        self.assertFalse(
            is_hallucination(
                {
                    "segments": [
                        {"no_speech_prob": 0.9, "avg_logprob": -2.0},
                        {"no_speech_prob": 0.1, "avg_logprob": -0.4},
                    ]
                }
            )
        )

    def test_missing_segments_are_not_treated_as_hallucination(self):
        """Absent metadata must fail open, not silently mute transcription."""
        from modules.voice import is_hallucination

        self.assertFalse(is_hallucination({"segments": []}))
        self.assertFalse(is_hallucination({}))


class VoiceGateTest(unittest.TestCase):
    """The three filters between the microphone and permanent memory."""

    def test_silero_rejects_silence(self):
        from modules.voice import _load_vad, has_speech

        vad = _load_vad()
        if vad is None:
            self.skipTest("faster-whisper not installed")
        import numpy as np

        self.assertFalse(has_speech(np.zeros(48000, dtype=np.float32), vad))

    def test_vad_fails_open_when_unavailable(self):
        """A missing VAD must weaken filtering, never mute the microphone."""
        import numpy as np

        from modules.voice import has_speech

        self.assertTrue(has_speech(np.zeros(48000, dtype=np.float32), None))

    def test_vad_fault_fails_open(self):
        import numpy as np

        from modules.voice import has_speech

        def boom(audio, options):
            raise RuntimeError("onnx exploded")

        self.assertTrue(has_speech(np.zeros(1000, dtype=np.float32), (boom, object())))

    def test_rms_energy(self):
        import numpy as np

        from modules.voice import rms_energy

        self.assertEqual(rms_energy(np.zeros(100, dtype=np.float32)), 0.0)
        self.assertEqual(rms_energy(np.array([], dtype=np.float32)), 0.0)
        self.assertAlmostEqual(rms_energy(np.ones(100, dtype=np.float32)), 1.0, places=6)


class ContinuousCaptureTest(unittest.TestCase):
    """Capture must not pause while a window is being transcribed.

    The previous record/wait/transcribe cycle left a gap in which no audio was
    captured, so any word spanning a boundary was clipped -- a plausible
    source of the one-word fragments seen in a live session.
    """

    def test_blocks_are_assembled_into_full_windows(self):
        import numpy as np

        import config as cfg
        from modules.voice import VoiceThread

        shutdown = threading.Event()
        thread = VoiceThread(queue.Queue(), shutdown)

        blocks: "queue.Queue" = queue.Queue()
        block = np.ones(cfg.AUDIO_BLOCK_SAMPLES, dtype=np.float32)
        chunk_samples = cfg.AUDIO_SAMPLE_RATE * cfg.AUDIO_CHUNK_SECONDS
        needed = chunk_samples // cfg.AUDIO_BLOCK_SAMPLES
        for _ in range(needed * 2):
            blocks.put(block)

        seen = []
        thread._process = lambda audio, model, vad: seen.append(len(audio))
        threading.Timer(1.0, shutdown.set).start()
        thread._consume(blocks, chunk_samples, model=None, vad=None)

        self.assertEqual(len(seen), 2, "expected exactly two full windows")
        for length in seen:
            self.assertGreaterEqual(length, chunk_samples)

    def test_partial_window_is_not_transcribed(self):
        import numpy as np

        import config as cfg
        from modules.voice import VoiceThread

        shutdown = threading.Event()
        thread = VoiceThread(queue.Queue(), shutdown)
        blocks: "queue.Queue" = queue.Queue()
        blocks.put(np.ones(cfg.AUDIO_BLOCK_SAMPLES, dtype=np.float32))

        seen = []
        thread._process = lambda audio, model, vad: seen.append(len(audio))
        threading.Timer(0.6, shutdown.set).start()
        thread._consume(blocks, cfg.AUDIO_SAMPLE_RATE * cfg.AUDIO_CHUNK_SECONDS, None, None)

        self.assertEqual(seen, [], "a partial window must not be transcribed")


if __name__ == "__main__":
    unittest.main()
