"""BackupBrain Vision Worker — Phase 2 backend API.

FastAPI service that exposes the Phase 1 AI pipeline (face recognition,
RAG memory prompts, Whisper transcription) over HTTP so the Phase 2
React Native iOS app (`ar_glasses_app/`) can use the laptop as its
"API-based AI" backend per the project spec.

Run with:
    uvicorn main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health                 — liveness + pipeline status
    POST /recognize              — JPEG upload -> recognized faces
    GET  /memory-prompt/{name}   — RAG memory prompt (cached per cooldown;
                                   optional ?transcript= drives retrieval)
    POST /transcribe             — audio upload -> Whisper transcript
    POST /memory-event           — persist transcript snippet to memory store
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import face_recognition
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Reuse the Phase 1 pipeline modules.
POC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ar_glasses_poc")
sys.path.insert(0, POC_DIR)

import config  # noqa: E402  (ar_glasses_poc/config.py)
from modules.face_recognition_module import load_known_faces  # noqa: E402
from modules.rag_pipeline import append_memory_event  # noqa: E402
from modules.rag_pipeline import generate_memory_prompt  # noqa: E402
from modules.voice import rms_energy  # noqa: E402

KNOWN_FACES_DIR = os.path.join(POC_DIR, "data", "known_faces")
MEMORIES_DIR = os.path.join(POC_DIR, "data", "memories")
API_CONTRACT_VERSION = "2026-08-26"
WORKER_API_TOKEN = os.environ.get("BACKUPBRAIN_API_TOKEN", "").strip()


def _parse_allowed_origins() -> List[str]:
    """Read a comma-separated CORS allowlist from env.

    Set BACKUPBRAIN_CORS_ORIGINS to explicit origins, e.g.
    "http://localhost:3000,https://example.com".
    """
    raw = os.environ.get("BACKUPBRAIN_CORS_ORIGINS", "").strip()
    if not raw:
        # Secure-by-default for browser callers while keeping local dev viable.
        return ["http://localhost", "http://127.0.0.1"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _require_api_token(x_backupbrain_token: Optional[str] = Header(default=None)) -> None:
    """Enforce worker token auth when BACKUPBRAIN_API_TOKEN is configured."""
    if not WORKER_API_TOKEN:
        return
    if x_backupbrain_token != WORKER_API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing worker token")

load_dotenv()
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger("vision_worker")

app = FastAPI(title="BackupBrain Vision Worker")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Response models -------------------------------------------------------

class FaceResult(BaseModel):
    """One recognized (or unknown) face in the uploaded image."""

    name: str
    box: Tuple[int, int, int, int]  # (top, right, bottom, left) in image pixels
    confidence: float


class RecognizeResponse(BaseModel):
    """All faces found in the uploaded image, plus its pixel dimensions."""

    faces: List[FaceResult]
    image_width: int
    image_height: int
    contract_version: str


class PromptResponse(BaseModel):
    """RAG-generated memory prompt for one person."""

    name: str
    prompt: str
    cached: bool
    contract_version: str


class TranscribeResponse(BaseModel):
    """Whisper transcript of an uploaded audio chunk."""

    text: str
    voiced: bool  # False when the chunk failed the VAD energy gate
    contract_version: str


class MemoryEventRequest(BaseModel):
    """Transcript snippet associated with a recognized person."""

    name: str
    text: str


class MemoryEventResponse(BaseModel):
    """Result of attempting to persist one memory event."""

    accepted: bool
    updated: bool
    contract_version: str


# --- Shared pipeline state (loaded once at startup) ------------------------

class PipelineState:
    """Holds the known-faces DB, whisper model, and prompt cache."""

    def __init__(self) -> None:
        self.known_names: List[str] = []
        self.known_encodings: List[np.ndarray] = []
        self.whisper_model: Optional[Any] = None
        self.whisper_error: Optional[str] = None
        # Keyed by (name, retrieval transcript) — the transcript is part of
        # the key because it changes what the RAG pipeline retrieves, so a
        # cold-start prompt must never be served for a live transcript.
        self.prompt_cache: Dict[Tuple[str, str], Tuple[str, float]] = {}
        self.prompt_lock = threading.Lock()
        self.metrics: Dict[str, int] = {
            "recognize_requests": 0,
            "recognize_faces_found": 0,
            "transcribe_requests": 0,
            "transcribe_voiced": 0,
            "memory_events_received": 0,
            "memory_events_updated": 0,
            "memory_events_ignored": 0,
        }

    def load_faces(self) -> None:
        """(Re)load the known-faces database from the Phase 1 data dir."""
        known = load_known_faces(KNOWN_FACES_DIR)
        names: List[str] = []
        encodings: List[np.ndarray] = []
        for name, encs in known.items():
            for enc in encs:
                names.append(name)
                encodings.append(enc)
        self.known_names = names
        self.known_encodings = encodings
        logger.info("Vision worker loaded %d encoding(s) for %d people", len(encodings), len(known))

    def load_whisper(self) -> None:
        """Load Whisper in the background so startup isn't blocked."""
        if shutil.which("ffmpeg") is None:
            self.whisper_error = "ffmpeg not found on PATH — /transcribe disabled"
            logger.warning(self.whisper_error)
            return
        try:
            import whisper

            logger.info("Loading Whisper model '%s'...", config.WHISPER_MODEL)
            self.whisper_model = whisper.load_model(config.WHISPER_MODEL)
            logger.info("Whisper model ready")
        except Exception as exc:  # pragma: no cover - depends on host setup
            self.whisper_error = f"Whisper failed to load: {exc}"
            logger.exception("Whisper failed to load")


state = PipelineState()


@app.on_event("startup")
def startup() -> None:
    """Load known faces synchronously; load Whisper in the background."""
    state.load_faces()
    threading.Thread(target=state.load_whisper, name="WhisperLoader", daemon=True).start()


# --- Endpoints --------------------------------------------------------------

@app.get("/health")
def health() -> JSONResponse:
    """Liveness probe with pipeline readiness details."""
    return JSONResponse(
        {
            "status": "ok",
            "contract_version": API_CONTRACT_VERSION,
            "auth_required": bool(WORKER_API_TOKEN),
            "metrics": state.metrics,
            "known_people": sorted(set(state.known_names)),
            "whisper_ready": state.whisper_model is not None,
            "whisper_error": state.whisper_error,
        }
    )


@app.post("/recognize", response_model=RecognizeResponse)
async def recognize(
    image: UploadFile = File(...),
    _auth: None = Depends(_require_api_token),
) -> RecognizeResponse:
    """Detect and identify faces in an uploaded JPEG/PNG frame."""
    state.metrics["recognize_requests"] += 1
    data = await image.read()
    buffer = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb, model=config.FACE_DETECTION_MODEL)
    faces: List[FaceResult] = []
    if boxes:
        encodings = face_recognition.face_encodings(rgb, boxes)
        for box, encoding in zip(boxes, encodings):
            name, confidence = _match(encoding)
            faces.append(FaceResult(name=name, box=box, confidence=confidence))
    state.metrics["recognize_faces_found"] += len(faces)
    return RecognizeResponse(
        faces=faces,
        image_width=rgb.shape[1],
        image_height=rgb.shape[0],
        contract_version=API_CONTRACT_VERSION,
    )


@app.get("/memory-prompt/{name}", response_model=PromptResponse)
def memory_prompt(
    name: str,
    transcript: str = "",
    _auth: None = Depends(_require_api_token),
) -> PromptResponse:
    """Generate (or serve cached) RAG memory prompt for a known person.

    The optional `?transcript=` query parameter is the latest live
    conversation snippet; when supplied it becomes the semantic retrieval
    query, so the prompt reflects what is being discussed right now.
    Omitting it keeps the previous cold-start behaviour.
    """
    name = name.strip().lower()
    # Same normalization generate_memory_prompt applies, so keys that
    # produce identical retrieval collapse onto one cache entry.
    transcript = transcript.strip()
    cache_key = (name, transcript)
    now = time.time()
    with state.prompt_lock:
        cached = state.prompt_cache.get(cache_key)
        if cached and now - cached[1] < config.FACE_COOLDOWN_SECONDS:
            return PromptResponse(
                name=name,
                prompt=cached[0],
                cached=True,
                contract_version=API_CONTRACT_VERSION,
            )

    prompt = generate_memory_prompt(name, memories_dir=MEMORIES_DIR, transcript=transcript)
    with state.prompt_lock:
        state.prompt_cache[cache_key] = (prompt, now)
    return PromptResponse(
        name=name,
        prompt=prompt,
        cached=False,
        contract_version=API_CONTRACT_VERSION,
    )


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    audio: UploadFile = File(...),
    _auth: None = Depends(_require_api_token),
) -> TranscribeResponse:
    """Transcribe an uploaded audio chunk (m4a/wav) with local Whisper."""
    state.metrics["transcribe_requests"] += 1
    if state.whisper_model is None:
        detail = state.whisper_error or "Whisper model still loading — retry shortly"
        raise HTTPException(status_code=503, detail=detail)

    suffix = os.path.splitext(audio.filename or "chunk.m4a")[1] or ".m4a"
    data = await audio.read()
    # Whisper decodes via ffmpeg, which needs a real file path.
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(data)
        tmp.close()
        try:
            import whisper

            waveform = whisper.load_audio(tmp.name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}")
        if rms_energy(waveform) < config.VAD_RMS_THRESHOLD:
            return TranscribeResponse(
                text="",
                voiced=False,
                contract_version=API_CONTRACT_VERSION,
            )
        result = state.whisper_model.transcribe(waveform, fp16=False, language="en")
        state.metrics["transcribe_voiced"] += 1
        return TranscribeResponse(
            text=str(result.get("text", "")).strip(),
            voiced=True,
            contract_version=API_CONTRACT_VERSION,
        )
    finally:
        os.unlink(tmp.name)


@app.post("/memory-event", response_model=MemoryEventResponse)
def memory_event(
    payload: MemoryEventRequest,
    _auth: None = Depends(_require_api_token),
) -> MemoryEventResponse:
    """Persist one transcript event to the per-person memory JSON file."""
    state.metrics["memory_events_received"] += 1
    name = payload.name.strip().lower()
    text = payload.text.strip()
    if not name or not text:
        raise HTTPException(status_code=400, detail="Both 'name' and 'text' are required")

    updated = append_memory_event(name=name, transcript_text=text, memories_dir=MEMORIES_DIR)
    if updated:
        state.metrics["memory_events_updated"] += 1
        with state.prompt_lock:
            # Cache keys are (name, transcript), so drop every transcript
            # variant for this person — their memory file just changed.
            for key in [k for k in state.prompt_cache if k[0] == name]:
                state.prompt_cache.pop(key, None)
    else:
        state.metrics["memory_events_ignored"] += 1
    return MemoryEventResponse(
        accepted=True,
        updated=updated,
        contract_version=API_CONTRACT_VERSION,
    )


def _match(encoding: np.ndarray) -> Tuple[str, float]:
    """Match one face encoding against the known DB (same rule as Phase 1)."""
    if not state.known_encodings:
        return "Unknown", 0.0
    distances = face_recognition.face_distance(state.known_encodings, encoding)
    best = int(np.argmin(distances))
    if distances[best] > config.FACE_MATCH_TOLERANCE:
        return "Unknown", 0.0
    return state.known_names[best], float(1.0 - distances[best])
