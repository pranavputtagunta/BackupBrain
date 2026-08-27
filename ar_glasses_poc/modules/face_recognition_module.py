"""Face detection and recognition module.

Loads a known-faces database from disk, consumes RGB frames from
`frame_queue`, runs recognition every Nth frame, and pushes annotated
results (frame + face list) to `result_queue`. Newly recognized faces
(first sighting, or reappearance after the cooldown window) are also
pushed to `rag_queue` so the RAG pipeline can generate a memory prompt.

The name of whoever is currently on camera is additionally mirrored
into an optional `LatestValue` holder, so the voice thread can tag its
transcripts with a speaker without consuming from `result_queue`.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import face_recognition
import numpy as np

import config
from shared_state import LatestValue

logger = logging.getLogger(__name__)

BoundingBox = Tuple[int, int, int, int]  # (top, right, bottom, left)


def load_known_faces(known_faces_dir: str = config.KNOWN_FACES_DIR) -> Dict[str, List[np.ndarray]]:
    """Walk `data/known_faces/<name>/*.jpg` and encode every photo.

    Returns a mapping of person name -> list of face encodings (one per
    photo that contained a detectable face).
    """
    known: Dict[str, List[np.ndarray]] = {}
    if not os.path.isdir(known_faces_dir):
        logger.warning("Known faces directory %s does not exist", known_faces_dir)
        return known

    for name in sorted(os.listdir(known_faces_dir)):
        person_dir = os.path.join(known_faces_dir, name)
        if not os.path.isdir(person_dir):
            continue
        encodings: List[np.ndarray] = []
        for filename in sorted(os.listdir(person_dir)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(person_dir, filename)
            try:
                image = face_recognition.load_image_file(path)
                found = face_recognition.face_encodings(image)
            except Exception:
                logger.exception("Failed to encode %s", path)
                continue
            if not found:
                logger.warning("No face found in %s; skipping", path)
                continue
            encodings.append(found[0])
        if encodings:
            known[name] = encodings
            logger.info("Loaded %d encoding(s) for '%s'", len(encodings), name)
        else:
            logger.warning("No usable photos for '%s'", name)

    if not known:
        logger.warning(
            "No known faces loaded — all detections will be 'Unknown'. "
            "Add people with: python setup_faces.py <name> <photo>"
        )
    return known


class FaceRecognitionThread(threading.Thread):
    """Consumes frames, recognizes faces, and emits results.

    Result queue payload (one per frame, so the display stays at capture
    rate even on skipped frames):
        {"frame": <RGB ndarray>, "faces": [
            {"name": str, "box": (top, right, bottom, left),
             "confidence": float, "new_detection": bool}, ...]}

    Calibration: the first few times a known person is re-detected (until
    their enrolled-photo count reaches `config.FACE_CALIBRATION_TARGET_PHOTOS`),
    a confirm/reject request is pushed to `calibration_queue` for the display
    thread to ask the user about. A "yes" answer comes back on
    `calibration_result_queue` with the snapshot frame, which is encoded and
    folded into the live known-faces set (and saved to disk) immediately.
    """

    def __init__(
        self,
        frame_queue: "queue.Queue[np.ndarray]",
        result_queue: "queue.Queue[Dict[str, Any]]",
        rag_queue: "queue.Queue[str]",
        calibration_queue: "queue.Queue[Dict[str, Any]]",
        calibration_result_queue: "queue.Queue[Dict[str, Any]]",
        shutdown_event: threading.Event,
        known_faces: Optional[Dict[str, List[np.ndarray]]] = None,
        known_faces_dir: str = config.KNOWN_FACES_DIR,
        latest_identity: Optional[LatestValue] = None,
    ) -> None:
        super().__init__(name="FaceRecognitionThread", daemon=True)
        self._frame_queue = frame_queue
        self._result_queue = result_queue
        self._rag_queue = rag_queue
        self._calibration_queue = calibration_queue
        self._calibration_result_queue = calibration_result_queue
        self._shutdown = shutdown_event
        # Falls back to a private holder so _recognize() can publish
        # unconditionally even when no consumer was wired up.
        self._latest_identity = latest_identity if latest_identity is not None else LatestValue()
        self._known_faces_dir = known_faces_dir
        self._known = known_faces if known_faces is not None else load_known_faces(known_faces_dir)
        # Flat arrays for fast vectorized distance comparison.
        self._known_names: List[str] = []
        self._known_encodings: List[np.ndarray] = []
        for name, encodings in self._known.items():
            for encoding in encodings:
                self._known_names.append(name)
                self._known_encodings.append(encoding)
        self._photo_counts: Dict[str, int] = {name: len(encs) for name, encs in self._known.items()}
        self._pending_calibration_name: Optional[str] = None
        self._last_seen: Dict[str, float] = {}  # name -> last RAG-trigger time.monotonic() reading
        self._name_streaks: Dict[str, int] = {}  # name -> consecutive processed-frame hits
        self._frame_count = 0
        self._last_faces: List[Dict[str, Any]] = []

    def run(self) -> None:
        """Recognition loop: process every Nth frame, reuse results between."""
        while not self._shutdown.is_set():
            try:
                frame = self._frame_queue.get(timeout=config.QUEUE_GET_TIMEOUT)
            except queue.Empty:
                self._drain_calibration_result()
                continue

            self._frame_count += 1
            if self._frame_count % config.INFERENCE_EVERY_N_FRAMES == 0:
                self._last_faces = self._recognize(frame)

            self._drain_calibration_result()

            result = {"frame": frame, "faces": self._last_faces}
            try:
                self._result_queue.put_nowait(result)
            except queue.Full:
                try:
                    self._result_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._result_queue.put_nowait(result)
                except queue.Full:
                    pass
        logger.info("Face recognition thread exited")

    def _recognize(self, rgb_frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect and identify all faces in one RGB frame."""
        boxes = face_recognition.face_locations(rgb_frame, model=config.FACE_DETECTION_MODEL)
        if not boxes:
            self._update_name_streaks(set())
            self._latest_identity.set("")
            return []
        encodings = face_recognition.face_encodings(rgb_frame, boxes)

        raw_faces: List[Tuple[BoundingBox, str, float]] = []
        known_names_in_frame: Set[str] = set()
        for box, encoding in zip(boxes, encodings):
            raw_name, raw_confidence = self._match(encoding)
            raw_faces.append((box, raw_name, raw_confidence))
            if raw_name != "Unknown":
                known_names_in_frame.add(raw_name)

        self._update_name_streaks(known_names_in_frame)

        faces: List[Dict[str, Any]] = []
        now = time.monotonic()
        for box, name, confidence in raw_faces:
            stable_name = name
            stable_confidence = confidence
            new_detection = False
            if name != "Unknown":
                streak = self._name_streaks.get(name, 0)
                if streak < config.FACE_STABILITY_MIN_STREAK:
                    stable_name = "Unknown"
                    stable_confidence = 0.0
                else:
                    last = self._last_seen.get(name, 0.0)
                    if now - last >= config.FACE_COOLDOWN_SECONDS:
                        new_detection = True
                        self._last_seen[name] = now
                        self._trigger_rag(name)
                        self._maybe_request_calibration(name, rgb_frame, box)
            faces.append(
                {
                    "name": stable_name,
                    "box": box,
                    "confidence": stable_confidence,
                    "new_detection": new_detection,
                }
            )
        self._publish_identity(faces)
        return faces

    def _publish_identity(self, faces: List[Dict[str, Any]]) -> None:
        """Mirror the currently-trusted person's name into `latest_identity`.

        Only streak-gated names reach here: anything that has not yet hit
        `config.FACE_STABILITY_MIN_STREAK` consecutive hits was already
        rewritten to "Unknown" in `_recognize`, so a single misrecognized
        frame can never misattribute a conversation to the wrong person.
        With several trusted people in frame the closest match wins; ""
        means nobody trusted is on camera.

        Attribution limitation: downstream this tags EVERY transcript with
        whoever is on camera — including the patient's own words, and
        including speech from someone standing off-frame. Real speaker
        diarization is out of scope for this PoC.
        """
        trusted = [face for face in faces if face["name"] != "Unknown"]
        if not trusted:
            self._latest_identity.set("")
            return
        self._latest_identity.set(max(trusted, key=lambda face: face["confidence"])["name"])

    def _update_name_streaks(self, known_names_in_frame: Set[str]) -> None:
        """Maintain per-name consecutive-hit counters for temporal smoothing."""
        for name in known_names_in_frame:
            self._name_streaks[name] = self._name_streaks.get(name, 0) + 1
        for tracked in list(self._name_streaks.keys()):
            if tracked not in known_names_in_frame:
                self._name_streaks.pop(tracked, None)

    def _match(self, encoding: np.ndarray) -> Tuple[str, float]:
        """Match one encoding against the known database.

        Returns ("Unknown", 0.0) when no known face is within tolerance;
        otherwise (name, confidence) where confidence = 1 - distance.
        """
        if not self._known_encodings:
            return "Unknown", 0.0
        distances = face_recognition.face_distance(self._known_encodings, encoding)
        best = int(np.argmin(distances))
        if distances[best] > config.FACE_MATCH_TOLERANCE:
            return "Unknown", 0.0
        return self._known_names[best], float(1.0 - distances[best])

    def _trigger_rag(self, name: str) -> None:
        """Ask the RAG pipeline (async, own thread) for a memory prompt."""
        logger.info("New detection: '%s' — triggering RAG", name)
        try:
            self._rag_queue.put_nowait(name)
        except queue.Full:
            logger.warning("RAG queue full; dropping trigger for '%s'", name)

    def _needs_calibration(self, name: str) -> bool:
        """True until this person has enough enrolled photos."""
        return self._photo_counts.get(name, 0) < config.FACE_CALIBRATION_TARGET_PHOTOS

    def _crop_face(self, rgb_frame: np.ndarray, box: BoundingBox) -> Optional[np.ndarray]:
        """Crop a face region with a small margin, clamped to frame bounds."""
        top, right, bottom, left = box
        height, width = rgb_frame.shape[:2]
        margin_y = int((bottom - top) * 0.25)
        margin_x = int((right - left) * 0.25)
        top = max(0, top - margin_y)
        left = max(0, left - margin_x)
        bottom = min(height, bottom + margin_y)
        right = min(width, right + margin_x)
        if bottom <= top or right <= left:
            return None
        return rgb_frame[top:bottom, left:right].copy()

    def _maybe_request_calibration(self, name: str, rgb_frame: np.ndarray, box: BoundingBox) -> None:
        """Queue a confirm/reject prompt so the display thread can ask the user.

        Only one calibration request is outstanding at a time, and only for
        people who haven't yet reached the target enrolled-photo count.
        """
        if self._pending_calibration_name is not None or not self._needs_calibration(name):
            return
        crop = self._crop_face(rgb_frame, box)
        if crop is None:
            return
        try:
            self._calibration_queue.put_nowait({"name": name, "image": crop})
        except queue.Full:
            return
        self._pending_calibration_name = name

    def _drain_calibration_result(self) -> None:
        """Apply the display thread's confirm/reject answer, if one arrived."""
        try:
            result = self._calibration_result_queue.get_nowait()
        except queue.Empty:
            return
        self._pending_calibration_name = None
        if result.get("accepted"):
            self._add_calibration_photo(result["name"], result["image"])

    def _add_calibration_photo(self, name: str, rgb_image: np.ndarray) -> None:
        """Save a confirmed snapshot to disk and fold it into the live encodings."""
        encodings = face_recognition.face_encodings(rgb_image)
        if not encodings:
            logger.warning("Calibration snapshot for '%s' had no detectable face; skipping", name)
            return

        person_dir = os.path.join(self._known_faces_dir, name)
        os.makedirs(person_dir, exist_ok=True)
        existing = len(
            [f for f in os.listdir(person_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        )
        dest = os.path.join(person_dir, f"calibrated{existing + 1}.jpg")
        cv2.imwrite(dest, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))

        self._known_names.append(name)
        self._known_encodings.append(encodings[0])
        self._photo_counts[name] = self._photo_counts.get(name, 0) + 1
        logger.info(
            "Calibration: saved photo for '%s' (%d/%d) -> %s",
            name,
            self._photo_counts[name],
            config.FACE_CALIBRATION_TARGET_PHOTOS,
            dest,
        )
