# Phase 1 PoC — Architecture & Workflows

Internals reference for the desktop PoC: how the pieces fit together and how
data actually moves through them. For install steps see
[../README.md](../README.md); for a step-by-step run guide see
[../USAGE.md](../USAGE.md). This doc doesn't repeat either — it explains the
*why* and *how* behind the code, with a diagram for every major workflow.

## 1. Overview

The PoC validates one continuous loop: a webcam feed is watched for known
faces; a recognized face triggers a RAG pipeline that retrieves stored facts
about that person and asks an LLM to phrase a warm memory prompt; that prompt
is rendered on a simulated 1.8" AR display next to a live Whisper transcript
of the conversation. Recognition also improves itself over time — the first
few times a person is re-detected, the app asks for a quick yes/no
confirmation and folds the confirmed photo back into its own model. This is
Phase 1 of a three-phase roadmap (see the root
[README.md](../../README.md)): Phase 2 ports the same pipeline logic to a
React Native iPhone app, and Phase 3 adds ESP32-based glasses hardware.
Notably, this porting has already started in one direction — the repo-root
FastAPI worker imports these modules directly today (see
[§7](#7-reuse-beyond-the-poc)).

## 2. System architecture

All wiring happens in [`main.py`](../main.py) — five daemon threads
connected by bounded queues plus one non-consuming shared value. Modules
never import each other; only `main.py` knows about all of them.

```mermaid
flowchart LR
    CT["CaptureThread<br/>WebcamSource"]
    FR["FaceRecognitionThread"]
    RT["RagThread"]
    VT["VoiceThread"]
    DT["DisplayThread<br/>Main Feed + AR sim"]

    MW["MemoryWriterThread"]

    CT -->|frame_queue| FR
    FR -->|result_queue| DT
    FR -->|"rag_queue: name"| RT
    RT -->|prompt_queue| DT
    VT -->|transcript_queue| DT
    VT -.->|"LatestValue: transcript"| RT
    FR -.->|"LatestValue: identity"| VT
    VT -->|"memory_queue: name, text"| MW
    MW -->|append| MEM[("data/memories/*.json")]
    FR -->|"calibration_queue: crop, name"| DT
    DT -->|"calibration_result_queue: accept/reject"| FR
```

`MemoryWriterThread` closes the learning loop: what gets said while a
recognized person is present becomes part of that person's stored memory, and
therefore part of what retrieval can surface next time. It runs on its own
thread so JSON writes never block the cv2 GUI loop.

The calibration pair (bottom two edges) is the newest addition to this
architecture — a closed loop where the display thread hands a user decision
back *upstream* to the recognition thread, unlike every other edge which
only flows forward toward display.

**Two shared-state patterns, used deliberately:**
- **Bounded drop-oldest queues** (`frame_queue`, `result_queue`,
  `transcript_queue`) — under backpressure, the oldest item is discarded and
  the newest is enqueued instead (`capture.py:119-130`,
  `face_recognition_module.py:141-151`, `voice.py:118-128`). The pipeline
  always works on the freshest data rather than building a backlog; a slow
  consumer causes dropped frames, never unbounded memory growth or lag.
- **`LatestValue`** ([`shared_state.py`](../shared_state.py)) — a
  lock-protected single-value holder for the live transcript. `RagThread`
  needs the latest transcript as its retrieval query, but `transcript_queue`
  is already being *consumed* by `DisplayThread` — if RAG also pulled from
  that queue, the two threads would compete for the same items and each
  would only see some of the transcript. `LatestValue` lets any number of
  readers see the most recent write without consuming it.

**Swappable capture interface:** the pipeline only ever calls `.read()` on a
`FrameSource` ([`capture.py:28-42`](../modules/capture.py)). Phase 1 uses
`WebcamSource` (OpenCV); Phase 3 swaps in an ESP32/OV2640 WebSocket source
without touching anything downstream — recognition, RAG, and display never
know where frames came from.

**Color space:** OpenCV reads BGR; `face_recognition` needs RGB. The
conversion happens exactly once, inside `WebcamSource.read()`
(`capture.py:83-84`), before a frame ever enters a queue. Every module
downstream of capture assumes RGB — reconverting back to BGR only happens
right before `cv2.imshow()` in `display.py`.

## 3. Module reference

| Module | Responsibility | Consumes | Produces | Key config |
|---|---|---|---|---|
| [`capture.py`](../modules/capture.py) | Read webcam frames, flip, BGR→RGB | — | `frame_queue` | `WEBCAM_INDEX`, `FRAME_WIDTH/HEIGHT`, `FLIP_HORIZONTAL` |
| [`face_recognition_module.py`](../modules/face_recognition_module.py) | Detect + match faces, temporal smoothing, trigger RAG, run calibration | `frame_queue`, `calibration_result_queue` | `result_queue`, `rag_queue`, `calibration_queue` | `INFERENCE_EVERY_N_FRAMES`, `FACE_MATCH_TOLERANCE`, `FACE_STABILITY_MIN_STREAK`, `FACE_COOLDOWN_SECONDS`, `FACE_CALIBRATION_TARGET_PHOTOS` |
| [`rag_pipeline.py`](../modules/rag_pipeline.py) | Load memories, rank retrieval candidates, drive the backend chain, cache by provenance | `rag_queue` | `prompt_queue` | `RAG_TOP_K`, `RAG_PROMPT_CACHE_SECONDS`, `LLM_BACKEND_ORDER` |
| [`providers.py`](../modules/providers.py) | Swappable generation + embedding backends, per-provider cache, circuit breaker | — | — | `LLM_BACKEND_ORDER`, `EMBEDDING_BACKEND_ORDER`, `LLM_BREAKER_*` |
| [`text_ranking.py`](../modules/text_ranking.py) | Word-level tokenizer + TF-IDF ranking (no dependencies, no network) | — | — | — |
| [`memory_writer.py`](../modules/memory_writer.py) | Persist transcripts to the speaker's memory file | `memory_queue` | `data/memories/*.json` | `MEMORY_MAX_RECENT_CONVERSATIONS` |
| [`voice.py`](../modules/voice.py) | Capture audio, VAD gate, transcribe | — | `transcript_queue`, `LatestValue` | `WHISPER_MODEL`, `AUDIO_CHUNK_SECONDS`, `VAD_RMS_THRESHOLD` |
| [`display.py`](../modules/display.py) | Render both windows, handle keys, drive shutdown | `result_queue`, `prompt_queue`, `transcript_queue`, `calibration_queue` | `calibration_result_queue`, `shutdown_event` | `AR_DISPLAY_WIDTH/HEIGHT`, `FACE_CALIBRATION_PROMPT_TIMEOUT_SECONDS` |

Two config groups are worth calling out as recent additions:
- **`FACE_STABILITY_MIN_STREAK`** — a person must be matched on this many
  *consecutive* processed frames before their identity is trusted (shown as
  their name instead of "Unknown", and eligible to trigger RAG/calibration).
  This smooths over single-frame misrecognitions rather than reacting to
  every flicker.
- **`FACE_CALIBRATION_*`** — `TARGET_PHOTOS` (how many enrolled photos stop
  the calibration prompts) and `PROMPT_TIMEOUT_SECONDS` (how long a prompt
  waits before auto-declining). See the calibration workflow below.

## 4. Data model

```mermaid
flowchart LR
    subgraph KF["data/known_faces/&lt;name&gt;/"]
        KFF["photo1.jpg, photo2.jpg, ...<br/>calibrated1.jpg, calibrated2.jpg, ..."]
    end
    subgraph MM["data/memories/&lt;name&gt;.json"]
        MMF["name, relationship, last_interaction<br/>facts, recent_conversations<br/>related_people"]
    end
    subgraph EE["data/memories/&lt;name&gt;.embeddings.json"]
        EEF["models: { model key: {<br/>dimensionality,<br/>sha256(text) -&gt; vector } }"]
    end

    KFF -->|"same &lt;name&gt; key"| MMF
    MMF -->|"candidate texts embedded, cached by hash"| EEF
```

- **`known_faces/<name>/*.jpg`** — every photo is encoded at startup
  ([`load_known_faces`](../modules/face_recognition_module.py), lines 30-71).
  `photo{n}.*` files come from `setup_faces.py`; `calibrated{n}.jpg` files
  come from the live calibration flow. Both are treated identically on the
  next startup, but calibration photos are also folded into the *running*
  in-memory encoding list immediately, without a restart.
- **`memories/<name>.json`** — every array field accepts old-style bare
  strings or richer objects, mixed freely, via the normalization helpers
  (`rag_pipeline.py:68-93`): `facts` (`{text, important}`),
  `recent_conversations` (`{text, timestamp}`), `related_people`
  (`{name, note, primary}`). `conversation_summaries` is a legacy field: still
  read if a file has one, never written any more (see §5.5).
- **`memories/<name>.embeddings.json`** — a sidecar cache with **one section
  per embedding model**, each mapping `sha256(text)` to its vector and tagged
  with the dimensionality it was built at. Sectioning matters because the
  pipeline may alternate providers: the earlier single-model layout discarded
  the entire cache whenever the configured model changed, so alternating would
  have forced a full re-embed on every switch. A dimensionality mismatch now
  discards only the affected section. Legacy single-model files are migrated on
  first read.

## 5. Runtime workflows

### 5.1 Enrollment (offline, via `setup_faces.py`)

```mermaid
flowchart TD
    A["python setup_faces.py &lt;name&gt; &lt;photo&gt;"] --> B{"photo has exactly<br/>1 detectable face?"}
    B -- "0 faces" --> C["error: use a clearer photo"]
    B -- "2+ faces" --> D["error: photo must have only one person"]
    B -- "1 face" --> E["copy photo -&gt; known_faces/&lt;name&gt;/photo{n}.ext"]
    E --> F{"memories/&lt;name&gt;.json<br/>already exists?"}
    F -- yes --> G["leave it alone"]
    F -- no --> H["write starter memory JSON<br/>(empty facts/conversations)"]
    G --> I["ready on next main.py run"]
    H --> I
```

This is the only enrollment path that runs *before* the pipeline starts.
Nothing else touches `known_faces/` until the calibration flow (§5.3) runs
live.

### 5.2 Face recognition → memory prompt

```mermaid
sequenceDiagram
    participant Cam as Webcam frame
    participant FR as FaceRecognitionThread
    participant RT as RagThread
    participant LLM as Gemini / ollama
    participant DT as DisplayThread

    Cam->>FR: RGB frame (every INFERENCE_EVERY_N_FRAMES)
    FR->>FR: face_locations + face_encodings
    FR->>FR: _match() -> name, confidence
    FR->>FR: _update_name_streaks()
    alt streak < FACE_STABILITY_MIN_STREAK
        FR->>DT: result_queue: name shown as "Unknown"
    else streak >= FACE_STABILITY_MIN_STREAK
        FR->>DT: result_queue: real name + confidence
        alt cooldown elapsed (FACE_COOLDOWN_SECONDS)
            FR->>RT: rag_queue.put(name)
            alt cached prompt still fresh
                RT->>RT: reuse cached prompt
            else cache miss/expired
                RT->>RT: _select_context() — see 5.2.1
                RT->>LLM: generate prompt from context
                LLM-->>RT: prompt text (or offline template)
            end
            RT->>DT: prompt_queue.put({name, prompt})
            FR->>DT: calibration_queue (if still under target photos) — see 5.3
        end
    end
    DT->>DT: render_main_feed() + render_ar_display()
```

A name only becomes "trusted" (shown, eligible for RAG/calibration) after
`FACE_STABILITY_MIN_STREAK` consecutive processed-frame hits — a single
misrecognized frame doesn't flicker the display or fire a spurious RAG call.

#### 5.2.1 RAG retrieval internals

Retrieval and generation are two independent backend chains. Each tries its
providers in configured order and stops at the first that answers.

```mermaid
flowchart TD
    A["generate_memory_prompt_detailed(name, transcript)"] --> B["load_memories(name)"]
    B --> C["_build_candidates():<br/>always-include lines vs. candidate pool"]
    C --> D{"any candidates?"}
    D -- no --> Z["context = always-include lines only"]
    D -- yes --> E["_rank_candidates(): try EMBEDDING_BACKEND_ORDER"]
    E --> F["GeminiEmbedder<br/>floor 0.60"]
    F -- fails --> G["OllamaEmbedder (embeddinggemma)<br/>floor 0.35"]
    G -- fails --> H["TfidfRanker (lexical, always works)<br/>floor 0.10"]
    F & G & H --> I["keep top RAG_TOP_K above THAT provider's floor"]
    I --> K["_format_context()"]
    Z --> L["context string + selected candidates"]
    K --> L
    L --> M["try LLM_BACKEND_ORDER"]
    M --> N["GeminiGenerator (10s, breaker)"]
    N -- fails --> O["OllamaGenerator (gemma4:e2b, ~2.5s)"]
    O -- fails --> P["_generate_fallback(memories, selected)<br/>template filled from top-ranked candidate"]
    N & O & P --> Q["PromptResult(text, source)"]
```

Three properties of this design are load-bearing:

**A provider is chosen once per retrieval, for both query and candidates.** A
cosine between a Gemini query vector and an embeddinggemma candidate vector is
a number but not a similarity, so a mid-flight failure re-does *both* sides
with the next provider rather than blending vector spaces.

**The similarity floor belongs to the provider, not the pipeline.** Measured on
real memory data, `gemini-embedding-001` scores land in 0.548-0.708 while
`embeddinggemma:300m` spreads over 0.132-0.474. A single global constant cannot
suit both — the previous global 0.5 sat *below* Gemini's noise floor, so it
never rejected a candidate and `RAG_TOP_K` silently did all the filtering.

**The result carries its provenance.** `PromptResult.source` tells the caller
whether a real model or the template answered, which is what lets `RagThread`
cache a good answer for 90s but a degraded one for only 3s. Without that
distinction, a single API timeout pinned the template on the display for a full
cooldown.

The always-include block (name, relationship, last interaction, and any fact
flagged `"important": true`) bypasses ranking entirely. Only remaining facts,
conversation history, and related-people notes compete for the ranked slots,
which is what keeps an unrelated family member out of the prompt unless the
live conversation is actually about them.

**Circuit breaker.** A slow primary is worse than an absent one: with a fixed
deadline against a service whose median response exceeds it, every call pays
the full timeout and never gets an answer. After `LLM_BREAKER_FAILURES`
consecutive failures the backend is skipped for `LLM_BREAKER_COOLDOWN_SECONDS`,
then one probe call tests recovery. Errors known to be permanent (429 quota,
400 argument) open it immediately, since retrying cannot help.

> **Deadline trap:** the Gemini API rejects any deadline below **10s** with a
> `400 INVALID_ARGUMENT`, returned instantly. A sub-minimum value does not
> "fail fast to the local model" — it disables Gemini outright while looking
> like an ordinary fallback in the logs. `config.GEMINI_MIN_DEADLINE_SECONDS`
> records the floor and `providers.py` clamps to it with a warning.

### 5.3 Calibration (confirm-and-learn) — already implemented

```mermaid
sequenceDiagram
    participant FR as FaceRecognitionThread
    participant DT as DisplayThread
    participant U as Person at the desktop

    FR->>FR: stable detection, photo_count < FACE_CALIBRATION_TARGET_PHOTOS
    FR->>FR: _crop_face() with 25% margin, clamped to frame
    FR->>DT: calibration_queue.put({name, image})
    DT->>DT: overlay "Is this &lt;name&gt;? [y]es / [n]o" on Main Feed window
    Note over DT: deadline = now + FACE_CALIBRATION_PROMPT_TIMEOUT_SECONDS
    par
        U->>DT: presses 'y'
        DT->>FR: calibration_result_queue: accepted=true
        FR->>FR: _add_calibration_photo():<br/>save calibrated{n}.jpg, append encoding
    and
        U->>DT: presses 'n'
        DT->>FR: calibration_result_queue: accepted=false
    and
        DT->>DT: deadline reached, no key pressed
        DT->>FR: calibration_result_queue: accepted=false (auto-decline)
    end
    FR->>FR: _pending_calibration_name = None — ready for the next prompt
```

Deliberately **not** shown on the AR simulation window — that window
represents what the patient sees, and only one confirm/reject prompt is ever
outstanding at a time (`calibration_queue`/`calibration_result_queue` are
both `maxsize=1`, `main.py:54-55`). Confirmed photos are folded into the
*live* `_known_encodings` list immediately (`face_recognition_module.py:290-292`)
— recognition improves within the same run, no restart needed. The whole
loop stops once a person reaches `FACE_CALIBRATION_TARGET_PHOTOS` enrolled
photos.

### 5.4 Voice transcription

```mermaid
sequenceDiagram
    participant Mic as Microphone
    participant CB as PortAudio callback
    participant VT as VoiceThread
    participant W as Whisper (GPU)
    participant DT as DisplayThread
    participant MW as MemoryWriterThread

    loop continuously, never pausing
        Mic->>CB: 100 ms block
        CB->>VT: blocks queue
    end
    VT->>VT: accumulate to AUDIO_CHUNK_SECONDS
    VT->>VT: gate 1 - rms_energy
    alt below VAD_RMS_THRESHOLD
        VT->>VT: drop (digital silence)
    else
        VT->>VT: gate 2 - Silero VAD (~5 ms)
        alt no speech regions
            VT->>VT: drop (room tone / noise)
        else
            VT->>W: model.transcribe()
            W-->>VT: text + per-segment confidence
            VT->>VT: gate 3 - is_hallucination()
            alt low confidence
                VT->>VT: drop, log at INFO
            else
                VT->>DT: transcript_queue
                VT->>MW: memory_queue (tagged with latest_identity)
                VT->>VT: LatestValue.set() for retrieval
            end
        end
    end
```

**Capture is continuous.** Audio arrives on a PortAudio callback thread while
this thread transcribes, so nothing is missed. The previous design recorded a
window, waited, then transcribed — leaving a gap in which no audio was
captured, clipping any word that spanned it.

**Three gates, cheapest first.** Everything that survives becomes a retrieval
query *and* is written verbatim into a person's permanent memory file, so a
false positive is expensive and easy to miss.

| gate | cost | catches |
|---|---|---|
| `rms_energy` | ~free | digital silence |
| Silero VAD | ~5 ms | room tone that clears any energy threshold |
| `is_hallucination` | free (reuses Whisper output) | speech-like noise that reached the decoder |

**Gate 1 must be calibrated to the microphone, and set LOW.** Its only job is
to avoid paying for a VAD call on digital silence; Silero makes the real
decision. Setting it near speech level silently discards audio before the VAD
ever sees it. Measured on the Logi C310 webcam mic with
[`scripts/diagnose_audio.py`](../scripts/diagnose_audio.py):

| | RMS |
|---|---|
| room tone / silence | 0.0000 - 0.0028 |
| normal speech | 0.0115 - 0.0202 |
| **threshold** | **0.004** |

The original 0.0100 sat almost *at* speech level on this mic, so anything
softer than a clear sentence vanished with no log line. Re-run the diagnostic
after changing microphones and set the value between the two measured bands.

Gate 2 is the one that matters. A live session produced "regular oven",
"Crack-pitch-up." and "I can't see any momentum. In your dog reaction." from an
empty room; all cleared the RMS gate. Silero VAD is a real neural speech
detector rather than an energy heuristic, and 30 seconds of quiet-room audio
now yields zero transcripts where it previously yielded fluent nonsense.

**Why openai-whisper and not faster-whisper.** Only faster-whisper's *VAD* is
used; its transcription engine is deliberately unused. Measured on this
hardware:

| engine | device | per 3 s chunk |
|---|---|---|
| openai-whisper | GPU | **0.079 s** |
| faster-whisper | CPU float32 | 0.774 s |
| faster-whisper | CPU int8 | 3.536 s |

Putting faster-whisper on the GPU needs CUDA 12 cuBLAS (~1.2 GB) alongside
this project's CUDA 13 torch, for a gain on a stage that is ~1.7% of pipeline
latency. Both gates fail *open*: a missing or broken VAD weakens filtering
rather than silently muting the microphone.

> **Dependency pin:** `huggingface-hub` must stay on 0.x. Version 1.x requires
> `click>=8.4.2`, while `platformio` (the Phase 3 ESP32 toolchain) requires
> `click<8.4` — mutually exclusive. hub 0.x has no click dependency and
> satisfies faster-whisper's `huggingface-hub>=0.21`.

### 5.5 Memory write-back (`append_memory_event`)

```mermaid
flowchart TD
    A["VoiceThread transcribes a chunk"] --> B{"latest_identity is a<br/>streak-gated name?"}
    B -- "no / Unknown" --> Z0["drop - never guess an attribution"]
    B -- yes --> C["memory_queue.put((name, text))"]
    C --> D["MemoryWriterThread"]
    D --> E{"name or text empty?"}
    E -- yes --> Z1["return False"]
    E -- no --> F["load memories, or seed a starter dict"]
    F --> G{"last entry == new text?"}
    G -- yes --> Z2["return False - dedupe consecutive repeats"]
    G -- no --> H["append, trim to MEMORY_MAX_RECENT_CONVERSATIONS,<br/>update last_interaction"]
    H --> I["write data/memories/&lt;name&gt;.json"]
```

This loop is **wired into the running PoC** (`main.py` starts
`MemoryWriterThread` as a sixth thread). It is also still called by the Phase 2
FastAPI worker's `POST /memory-event`.

**Conversations are stored raw and never summarized.** An earlier design wrote
periodic compact summaries, which was removed for three reasons: retrieval
scores each conversation individually, so summaries add nothing a ranked query
cannot reach; a summary could only enter the prompt through the *always-include*
block, i.e. unranked, so it injected noise into every prompt regardless of
relevance; and the trigger was derived from a list length that the retention
trim clamps, so it silently stopped firing forever once a person reached the
cap. Retention is now the memory horizon on its own, and it is deliberately
large — scoring N candidates is a single matvec, and `RAG_TOP_K` still bounds
what reaches the LLM.

Files written by the old scheme still load: `conversation_summaries` is read if
present, just never written.

**Attribution limitation.** `latest_identity` is published only on frames where
recognition actually runs (every `INFERENCE_EVERY_N_FRAMES`), and only for names
that already passed `FACE_STABILITY_MIN_STREAK`. That gate is what stops a
single misrecognized frame from writing a real memory onto the wrong person's
file. But it means the identity attached to a transcript can lag a real-world
speaker change, and it compounds with `AUDIO_CHUNK_SECONDS`: a 3-second chunk
spanning someone walking out of frame is attributed to whoever was on camera
when the chunk *ended*. More fundamentally, this records **what was said while
this person was present**, not **what this person said** — the patient's own
speech is attributed to whoever they are looking at. Real speaker diarization is
out of scope for the PoC.

### 5.6 Display render loop & shutdown

```mermaid
sequenceDiagram
    participant Main as main()
    participant DT as DisplayThread
    participant Threads as Capture / Recognition / RAG / Voice

    Main->>Threads: start() all 5 threads
    loop every tick, until shutdown_event is set
        DT->>DT: pull latest result_queue frame (or reuse previous)
        DT->>DT: drain prompt_queue, transcript_queue, calibration_queue
        DT->>DT: render_main_feed() (+ calibration overlay if pending)
        DT->>DT: render_ar_display()
        DT->>DT: cv2.waitKey(1)
        alt key == 'q'
            DT->>Main: shutdown_event.set()
        else pending calibration and key in {'y','n'} or timeout
            DT->>Threads: calibration_result_queue.put(...)
        end
    end
    Main->>Main: KeyboardInterrupt also sets shutdown_event
    Main->>Threads: join(timeout=5) each thread
    Main->>Main: warn if any thread didn't exit cleanly
```

## 6. Planned: caregiver-facing calibration

The calibration flow in §5.3 already works end-to-end, but today its
confirm/reject prompt appears on the shared desktop **Main Feed window** —
fine for the PoC, where one person is sitting at the laptop administering
setup, but not the right long-term surface. That window is meant to
represent whatever anyone standing near the setup sees, not a surface
specifically for the caregiver.

Once Phase 2 (the React Native iPhone app, [`ar_glasses_app/`](../../ar_glasses_app/))
is the primary interface, this confirmation UX should move to a
caregiver-facing screen in that app instead. The reasoning carries over
directly: a wrong "yes" from a confused Alzheimer's patient would poison the
recognition model with a mislabeled photo, so confirming a new face should
be a deliberate caregiver action on a screen the patient doesn't interact
with — not something that can happen accidentally on a shared display. No
code change is proposed here; this is a forward-looking note for the Phase 2
port, not a PoC redesign.

## 7. Reuse beyond the PoC

The repo-root [`main.py`](../../main.py) is a FastAPI service (the "Vision
Worker") that imports this PoC's modules directly — via a `sys.path`
insertion pointing at `ar_glasses_poc/` — to expose the same pipeline over
HTTP for the Phase 2 app: `load_known_faces`, `generate_memory_prompt`,
`append_memory_event`, and `rms_energy` are all called from there today.
That makes it a second live consumer of these functions' signatures, not
just a future porting target — a signature change in `rag_pipeline.py`,
`face_recognition_module.py`, or `voice.py` needs to be checked against both
the PoC's own `main.py` and the worker's `main.py`. This doc doesn't cover
the worker's own architecture in depth; that would be a separate reference
if it's needed.
