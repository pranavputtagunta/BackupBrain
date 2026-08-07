"""Unit tests for the confirm/reject face-calibration flow.

Covers the pure logic in FaceRecognitionThread: when a calibration prompt
should be requested, frame cropping bounds, and folding a confirmed
snapshot into the live known-faces state. Does not exercise the OpenCV
windows or keyboard handling in display.py.
"""

from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from modules.face_recognition_module import FaceRecognitionThread


def _make_thread(known=None, known_faces_dir=None):
    return FaceRecognitionThread(
        frame_queue=queue.Queue(),
        result_queue=queue.Queue(),
        rag_queue=queue.Queue(),
        calibration_queue=queue.Queue(maxsize=1),
        calibration_result_queue=queue.Queue(maxsize=1),
        shutdown_event=threading.Event(),
        known_faces=known if known is not None else {},
        known_faces_dir=known_faces_dir or tempfile.mkdtemp(),
    )


class CalibrationGatingTest(unittest.TestCase):
    def test_needs_calibration_below_target(self):
        thread = _make_thread(known={"john": [np.zeros(128)]})
        self.assertTrue(thread._needs_calibration("john"))

    def test_needs_calibration_false_once_target_reached(self):
        photos = [np.zeros(128) for _ in range(config.FACE_CALIBRATION_TARGET_PHOTOS)]
        thread = _make_thread(known={"john": photos})
        self.assertFalse(thread._needs_calibration("john"))

    def test_crop_face_clamped_to_frame_bounds(self):
        thread = _make_thread()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        crop = thread._crop_face(frame, (0, 100, 100, 0))
        self.assertEqual(crop.shape[0], 100)
        self.assertEqual(crop.shape[1], 100)

    def test_maybe_request_calibration_skips_when_pending(self):
        thread = _make_thread(known={"john": [np.zeros(128)]})
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        box = (10, 60, 60, 10)
        thread._maybe_request_calibration("john", frame, box)
        self.assertEqual(thread._pending_calibration_name, "john")
        self.assertFalse(thread._calibration_queue.empty())

        thread._calibration_queue.get_nowait()  # drain so a Full queue isn't the reason
        thread._maybe_request_calibration("john", frame, box)
        self.assertTrue(thread._calibration_queue.empty())  # still skipped: one already pending

    def test_maybe_request_calibration_skips_once_target_reached(self):
        photos = [np.zeros(128) for _ in range(config.FACE_CALIBRATION_TARGET_PHOTOS)]
        thread = _make_thread(known={"john": photos})
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        thread._maybe_request_calibration("john", frame, (10, 60, 60, 10))
        self.assertIsNone(thread._pending_calibration_name)
        self.assertTrue(thread._calibration_queue.empty())


class AddCalibrationPhotoTest(unittest.TestCase):
    def test_saves_photo_and_updates_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            thread = _make_thread(known={}, known_faces_dir=tmpdir)
            fake_encoding = np.ones(128)
            with patch(
                "modules.face_recognition_module.face_recognition.face_encodings",
                return_value=[fake_encoding],
            ):
                thread._add_calibration_photo("john", np.zeros((50, 50, 3), dtype=np.uint8))

            person_dir = Path(tmpdir) / "john"
            self.assertTrue(any(person_dir.glob("calibrated*.jpg")))
            self.assertEqual(thread._photo_counts["john"], 1)
            self.assertIn("john", thread._known_names)

    def test_skips_when_no_face_in_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            thread = _make_thread(known={}, known_faces_dir=tmpdir)
            with patch(
                "modules.face_recognition_module.face_recognition.face_encodings",
                return_value=[],
            ):
                thread._add_calibration_photo("john", np.zeros((50, 50, 3), dtype=np.uint8))
            self.assertEqual(thread._photo_counts.get("john", 0), 0)
            self.assertNotIn("john", thread._known_names)

    def test_drain_calibration_result_applies_accept(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            thread = _make_thread(known={}, known_faces_dir=tmpdir)
            thread._pending_calibration_name = "john"
            thread._calibration_result_queue.put_nowait(
                {"name": "john", "image": np.zeros((50, 50, 3), dtype=np.uint8), "accepted": True}
            )
            with patch(
                "modules.face_recognition_module.face_recognition.face_encodings",
                return_value=[np.ones(128)],
            ):
                thread._drain_calibration_result()
            self.assertIsNone(thread._pending_calibration_name)
            self.assertEqual(thread._photo_counts["john"], 1)

    def test_drain_calibration_result_applies_reject(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            thread = _make_thread(known={}, known_faces_dir=tmpdir)
            thread._pending_calibration_name = "john"
            thread._calibration_result_queue.put_nowait(
                {"name": "john", "image": np.zeros((50, 50, 3), dtype=np.uint8), "accepted": False}
            )
            thread._drain_calibration_result()
            self.assertIsNone(thread._pending_calibration_name)
            self.assertEqual(thread._photo_counts.get("john", 0), 0)


if __name__ == "__main__":
    unittest.main()
