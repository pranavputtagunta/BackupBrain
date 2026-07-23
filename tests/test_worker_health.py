import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

if "face_recognition" not in sys.modules:
    face_recognition_stub = ModuleType("face_recognition")
    face_recognition_stub.face_locations = lambda *args, **kwargs: []
    face_recognition_stub.face_encodings = lambda *args, **kwargs: []
    face_recognition_stub.face_distance = lambda *args, **kwargs: []
    face_recognition_stub.load_image_file = lambda *args, **kwargs: None
    sys.modules["face_recognition"] = face_recognition_stub

import main  # noqa: E402


class WorkerHealthTests(unittest.TestCase):
    def test_health_includes_contract_and_metrics(self) -> None:
        payload = main.health().body.decode("utf-8")
        self.assertIn("contract_version", payload)
        self.assertIn("metrics", payload)
        self.assertIn("auth_required", payload)

    def test_memory_event_writeback_updates_metrics(self) -> None:
        original_metrics = dict(main.state.metrics)
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(main, "MEMORIES_DIR", tmpdir):
                result = main.memory_event(
                    main.MemoryEventRequest(name="jane", text="We talked about gardening."),
                )
                self.assertTrue(result.accepted)
                self.assertIn(result.updated, (True, False))
                self.assertGreaterEqual(
                    main.state.metrics["memory_events_received"],
                    original_metrics["memory_events_received"] + 1,
                )
        main.state.metrics.update(original_metrics)


if __name__ == "__main__":
    unittest.main()
