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

# Generation backends, tried in this order. Gemini phrases best when it is
# healthy; the local model is what makes the fallback tier actually work.
LLM_BACKEND_ORDER = ("gemini", "ollama")

GEMINI_MODEL = "gemini-3.6-flash"  # 3.5 is stale; 3.7 currently returns 503
OLLAMA_MODEL = "gemma4:e2b"        # Local fallback. MUST be a pulled model —
                                   # the previous value ("llama3.2") was never
                                   # installed, so this whole tier 404'd and
                                   # every Gemini failure fell to the template.
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_KEEP_ALIVE = "10m"          # Keep resident; cold load costs 19-65s
OLLAMA_THINK = False               # gemma4 is a reasoner; thinking is wasted here

LLM_TIMEOUT_SECONDS = 20           # Ceiling for the last backend in the chain

# The Gemini API REJECTS a deadline below 10s outright:
#   400 INVALID_ARGUMENT - "Manually set deadline 5s is too short.
#                           Minimum allowed deadline is 10s."
# That is not a timeout, it is an argument error returned instantly, so a
# sub-minimum value does not "fail fast to local" — it disables the backend
# entirely while looking like a normal fallback in the logs. Do not lower this
# below GEMINI_MIN_DEADLINE_SECONDS; providers.py clamps and warns if you do.
GEMINI_MIN_DEADLINE_SECONDS = 10
LLM_PRIMARY_TIMEOUT_SECONDS = 10   # Measured Gemini latency: 8-23s, median ~18s
                                   # when degraded, so most calls will exhaust
                                   # this and hand off to the local model.

# Circuit breaker. Without it, a degraded Gemini costs LLM_PRIMARY_TIMEOUT_SECONDS
# on *every* call while never winning — a permanent tax for quality rarely
# received. Set to 1 because that tax is now a full 10s: one failure is enough
# evidence to prefer the local model for a while, and the post-cooldown probe
# restores Gemini as soon as it is healthy again.
LLM_BREAKER_FAILURES = 1
LLM_BREAKER_COOLDOWN_SECONDS = 120

# Who reads the output is the whole ballgame: the PATIENT reads it, ABOUT the
# person in front of them. Leaving that implicit made local models write *to*
# the recognized person ("Hey Pranav, remember how you showed me...") and, in
# one case, tell the patient "You are Pranav." Naming the reader explicitly
# took llama3.2:3b from 0/3 to 3/3 and gemma4:e2b to 8/8.
LLM_SYSTEM_PROMPT = (
    "You write memory aids for a person with Alzheimer's who wears AR glasses. "
    "You are given facts about someone standing in FRONT of the patient. "
    "Write 1-2 short sentences that the PATIENT reads. "
    'Address the patient as "you". Refer to the other person in the third person, by name. '
    "NEVER address that person or speak as them. Start by naming who they are to the patient. "
    "Use simple, warm, everyday words. Output only the sentences: no preamble, no quotation marks.\n\n"
    "Example: This is your son John. He lives in Austin and called you on Tuesday about Thanksgiving."
)

# --- Memory store ---
MEMORY_MAX_RECENT_CONVERSATIONS = 500  # Retention ceiling per person. Entries
                                       # beyond this are dropped, so this is the
                                       # memory horizon. Retrieval is a single
                                       # matvec, so a large value costs nothing
                                       # at query time; RAG_TOP_K still bounds
                                       # what reaches the LLM.

# --- RAG retrieval / embeddings ---
# Embedding backends, tried in order. A provider is chosen ONCE per retrieval
# and used for both query and candidates — cosine between vectors from two
# different models is meaningless.
EMBEDDING_BACKEND_ORDER = ("gemini", "ollama", "tfidf")

EMBEDDING_MODEL = "gemini-embedding-001"
OLLAMA_EMBEDDING_MODEL = "embeddinggemma:300m"
EMBEDDING_DIMENSIONALITY = 768        # Matryoshka truncation from Gemini's 3072;
                                      # embeddinggemma emits 768 natively, so both
                                      # providers agree without conversion
EMBEDDING_TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
EMBEDDING_TASK_TYPE_QUERY = "RETRIEVAL_QUERY"
EMBEDDING_TIMEOUT_SECONDS = 20
EMBEDDING_CACHE_SUFFIX = ".embeddings.json"
EMBEDDING_BATCH_SIZE = 50             # Chunk large cold-cache rebuilds. Measured
                                      # local cost: ~2s fixed + ~0.23s per text.

RAG_TOP_K = 5                         # max ranked candidates (facts + conversations
                                      # + related people combined) in the context

# Cosine floors are PROVIDER-SPECIFIC — the usable range differs by model, so a
# single global constant is wrong by construction. Measured on real memory data:
#   gemini-embedding-001  scores land in 0.548-0.708  -> 0.60 discriminates
#   embeddinggemma:300m   scores land in 0.132-0.474  -> 0.35 discriminates
# The previous global 0.5 sat below Gemini's noise floor and never rejected
# anything, leaving RAG_TOP_K to do all the filtering.
RAG_MIN_SIMILARITY_GEMINI = 0.60
RAG_MIN_SIMILARITY_OLLAMA = 0.35
RAG_MIN_SIMILARITY_TFIDF = 0.10       # lexical overlap; sparse by nature

# A real LLM prompt is cached until its INPUTS change (person, transcript, or
# the memory file's mtime) rather than on a timer: regenerating unchanged
# inputs can only produce the same sentence, and the recognition thread
# re-triggers every FACE_COOLDOWN_SECONDS whether or not anything happened.
RAG_PROMPT_CACHE_ENTRIES = 64         # bound on distinct (person, transcript) keys
RAG_FALLBACK_CACHE_SECONDS = 3        # degraded answers DO expire on a timer, so a
                                      # transient failure cannot pin the template
                                      # on the display until something changes.
RAG_OFFLINE_RECENT_CONVERSATIONS = 3  # "recent-N" for the last-resort fallback
RAG_COLD_START_QUERY_TEMPLATE = (
    "General relevant background about {name} to share with "
    "an Alzheimer's patient right now."
)

# --- Voice / Whisper ---
WHISPER_MODEL = "base"
AUDIO_SAMPLE_RATE = 16000         # Whisper expects 16 kHz mono
AUDIO_CHUNK_SECONDS = 3           # Length of each transcription chunk
WHISPER_DEVICE = "auto"           # "auto" | "cuda" | "cpu". Explicit escape
                                  # hatch: this process shares 6 GB of VRAM
                                  # with two ollama models, and CPU still runs
                                  # ~6x faster than real time (0.48s / 3s chunk).
AUDIO_BLOCK_SAMPLES = 1600        # 100 ms callback blocks. Capture is
                                  # continuous, so transcription never creates
                                  # a recording gap that clips a word.

# Gate 1 of 3: a cheap pre-filter whose ONLY job is to skip the VAD call on
# digital silence. Silero (gate 2) makes the real speech/not-speech decision,
# so this should sit just above the noise floor -- not near speech level.
#
# Measured on the Logi C310 webcam mic with scripts/diagnose_audio.py:
#     room tone / silence   0.0000 - 0.0028
#     normal speech         0.0115 - 0.0202
# The previous 0.0100 sat almost AT speech level, so anything slightly quieter
# than a clear sentence -- leaning back, turning away, a soft phrase -- was
# discarded before Silero ever saw it. 0.004 sits cleanly between the two.
# Re-measure with scripts/diagnose_audio.py when changing microphones.
VAD_RMS_THRESHOLD = 0.004         # Skip windows quieter than this

# Gate 2 is Silero VAD (a real neural speech detector, ~5 ms), borrowed from
# faster-whisper. It has no tunables here; see modules/voice.py.
#
# Gate 3: Whisper's own per-segment confidence, as a backstop for speech-like
# noise that reaches the decoder anyway. These transcripts become the retrieval
# query AND are written verbatim into a person's permanent memory file, so a
# false positive is expensive and easy to miss.
WHISPER_MAX_NO_SPEECH_PROB = 0.6  # discard segments Whisper thinks aren't speech
WHISPER_MIN_AVG_LOGPROB = -1.0    # discard low-confidence (invented) segments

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
