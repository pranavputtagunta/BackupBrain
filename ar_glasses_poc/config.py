"""Central configuration for the Phase 1 desktop PoC.

Every tuneable constant lives here. Modules must import from this file
rather than hardcoding values, so that Phase 2/3 ports only need to
touch one place.
"""

# --- Webcam capture ---
WEBCAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAPTURE_FPS = 30
FLIP_HORIZONTAL = True  # Mirror the feed to match real-world perspective

# --- Face recognition ---
INFERENCE_EVERY_N_FRAMES = 5      # Run recognition on every Nth frame
FACE_COOLDOWN_SECONDS = 10        # Re-trigger RAG only after this many seconds
FACE_STABILITY_MIN_STREAK = 2     # Require this many consecutive hits before identity is trusted
FACE_MATCH_TOLERANCE = 0.6        # face_recognition distance threshold (lower = stricter)
FACE_DETECTION_MODEL = "hog"      # "hog" (CPU-friendly) or "cnn" (GPU)
KNOWN_FACES_DIR = "data/known_faces"

# --- Face calibration (confirm-and-snapshot) ---
FACE_CALIBRATION_TARGET_PHOTOS = 4          # stop asking once a person has this many enrolled photos
FACE_CALIBRATION_PROMPT_TIMEOUT_SECONDS = 8  # auto-decline if the user doesn't answer in time

# --- RAG / LLM ---
MEMORIES_DIR = "data/memories"
GEMINI_MODEL = "gemini-3.5-flash"  # Google Gemini model
OLLAMA_MODEL = "llama3.2"         # Fallback local model served by ollama
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_TIMEOUT_SECONDS = 20
MEMORY_SUMMARIZE_AFTER_EVENTS = 5  # Create a compact summary every N transcript events
LLM_SYSTEM_PROMPT = (
    "You are a memory assistant for an Alzheimer's patient. Given facts about "
    "the person in front of them, generate a single warm, clear, 1-2 sentence "
    "memory prompt. Use simple language. Start with who the person is."
)

# --- RAG retrieval / embeddings ---
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONALITY = 768        # Matryoshka truncation from default 3072;
                                      # small candidate pools don't need full
                                      # precision, and it keeps cache files small
EMBEDDING_TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
EMBEDDING_TASK_TYPE_QUERY = "RETRIEVAL_QUERY"
EMBEDDING_TIMEOUT_SECONDS = 20        # mirrors LLM_TIMEOUT_SECONDS
EMBEDDING_CACHE_SUFFIX = ".embeddings.json"
RAG_TOP_K = 5                         # max ranked candidates (facts + conversations
                                      # + related people combined) in the context
RAG_MIN_SIMILARITY_THRESHOLD = 0.5    # cosine floor; excludes weak matches even
                                      # when fewer than RAG_TOP_K candidates exist.
                                      # Starting guess — tune against live queries.
RAG_OFFLINE_RECENT_CONVERSATIONS = 3  # "recent-N" for the no-API-key fallback
RAG_COLD_START_QUERY_TEMPLATE = (
    "General relevant background about {name} to share with "
    "an Alzheimer's patient right now."
)

# --- Voice / Whisper ---
WHISPER_MODEL = "base"
AUDIO_SAMPLE_RATE = 16000         # Whisper expects 16 kHz mono
AUDIO_CHUNK_SECONDS = 3           # Length of each transcription chunk
VAD_RMS_THRESHOLD = 0.01          # Skip chunks quieter than this (avoid hallucination)

# --- Simulated AR display (matches the physical 1.8" SPI TFT) ---
AR_DISPLAY_WIDTH = 240
AR_DISPLAY_HEIGHT = 320
AR_FONT_SCALE_PROMPT = 0.45       # Line 1: memory prompt (large)
AR_FONT_SCALE_NAME = 0.4          # Line 2: recognized name (medium)
AR_FONT_SCALE_TRANSCRIPT = 0.35   # Line 3: transcript snippet (small)
AR_TEXT_MARGIN_PX = 6
AR_LINE_SPACING_PX = 6

# --- Window names ---
MAIN_WINDOW_NAME = "BackupBrain - Main Feed"
AR_WINDOW_NAME = "BackupBrain - AR Display (1.8\" simulation)"

# --- Queues / threading ---
FRAME_QUEUE_SIZE = 2              # Small: drop stale frames rather than backlog
RESULT_QUEUE_SIZE = 2
TRANSCRIPT_QUEUE_SIZE = 8
RAG_QUEUE_SIZE = 8
QUEUE_GET_TIMEOUT = 0.1           # Seconds; keeps threads responsive to shutdown

# --- Logging ---
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s [%(threadName)s] %(levelname)s %(name)s: %(message)s"
