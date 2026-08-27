"""Unit tests for the transcript -> memory writer thread.

Run from ar_glasses_poc/:
    python -m unittest tests.test_memory_writer -v

No network, no microphone and no webcam: the thread is driven by hand
through its queue, and `append_memory_event` runs for real against a
temporary memories directory, so these tests prove the whole write path
(queue -> filter -> JSON on disk) rather than just the filter.

Skip assertions use a sentinel trick: because one thread drains the
queue in FIFO order, the appearance of a later event's file proves the
earlier ones were consumed and deliberately dropped — no sleeps needed.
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

from modules.memory_writer import MemoryWriterThread

WAIT_TIMEOUT_SECONDS = 5.0
POLL_INTERVAL_SECONDS = 0.01


def _wait_until(predicate, timeout: float = WAIT_TIMEOUT_SECONDS) -> bool:
    """Poll `predicate` until it is true or the timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(POLL_INTERVAL_SECONDS)
    return bool(predicate())


class MemoryWriterThreadTest(unittest.TestCase):
    """Persistence, unknown-speaker filtering, and clean shutdown."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.memories_dir = self._tmp.name
        self.memory_queue: "queue.Queue" = queue.Queue()
        self.shutdown_event = threading.Event()
        self.thread = MemoryWriterThread(
            self.memory_queue, self.shutdown_event, memories_dir=self.memories_dir
        )

    def tearDown(self):
        self.shutdown_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=WAIT_TIMEOUT_SECONDS)
        self._tmp.cleanup()

    def _path(self, name: str) -> str:
        return os.path.join(self.memories_dir, f"{name}.json")

    def _conversations(self, name: str):
        with open(self._path(name), "r", encoding="utf-8") as f:
            return json.load(f)["recent_conversations"]

    def test_known_name_is_persisted(self):
        self.thread.start()
        self.memory_queue.put(("john", "We talked about the garden"))

        self.assertTrue(_wait_until(lambda: os.path.isfile(self._path("john"))))
        self.assertIn("We talked about the garden", self._conversations("john"))

    def test_unknown_and_empty_names_are_skipped(self):
        self.thread.start()
        self.memory_queue.put(("Unknown", "Said by a stranger"))
        self.memory_queue.put(("", "Said by nobody on camera"))
        self.memory_queue.put(("   ", "Said while the name was whitespace"))
        # Sentinel: once this lands, everything queued before it was handled.
        self.memory_queue.put(("john", "Sentinel event"))

        self.assertTrue(_wait_until(lambda: os.path.isfile(self._path("john"))))
        self.assertEqual(self._conversations("john"), ["Sentinel event"])
        written = sorted(os.listdir(self.memories_dir))
        self.assertEqual(written, ["john.json"])

    def test_exits_cleanly_on_shutdown(self):
        self.thread.start()
        self.assertTrue(_wait_until(self.thread.is_alive))
        self.shutdown_event.set()
        self.thread.join(timeout=WAIT_TIMEOUT_SECONDS)
        self.assertFalse(self.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
