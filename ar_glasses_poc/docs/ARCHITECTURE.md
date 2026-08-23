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

    CT -->|frame_queue| FR
    FR -->|result_queue| DT
    FR -->|"rag_queue: name"| RT
    RT -->|prompt_queue| DT
    VT -->|transcript_queue| DT
    VT -.->|"LatestValue: transcript"| RT
    FR -->|"calibration_queue: crop, name"| DT
    DT -->|"calibration_result_queue: accept/reject"| FR
```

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
| [`rag_pipeline.py`](../modules/rag_pipeline.py) | Load memories, rank retrieval candidates, call an LLM, cache per cooldown | `rag_queue` | `prompt_queue` | `RAG_TOP_K`, `RAG_MIN_SIMILARITY_THRESHOLD`, `GEMINI_MODEL`, `OLLAMA_MODEL` |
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
        MMF["name, relationship, last_interaction<br/>facts, recent_conversations<br/>conversation_summaries, related_people"]
    end
    subgraph EE["data/memories/&lt;name&gt;.embeddings.json"]
        EEF["sha256(candidate text) -&gt; vector<br/>model, dimensionality"]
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
  (`{name, note, primary}`). `conversation_summaries` is a plain list of
  strings, machine-written by `append_memory_event` (§5) — never
  hand-authored.
- **`memories/<name>.embeddings.json`** — a sidecar cache mapping
  `sha256(text)` to its embedding vector, tagged with the embedding model
  and dimensionality it was built with. A model/dimension mismatch
  invalidates the whole cache rather than risk mixing incompatible vectors
  (`rag_pipeline.py:131-154`).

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

The retrieval step is the least linear part of the pipeline — it has three
possible paths (online-ranked, embedding-failed-fallback, no-key-fallback)
that converge before generation:

```mermaid
flowchart TD
    A["generate_memory_prompt(name, transcript)"] --> B["load_memories(name)"]
    B --> C["_build_candidates():<br/>always-include lines vs. candidate pool"]
    C --> D{"any candidates?"}
    D -- no --> Z["context = always-include lines only"]
    D -- yes --> E{"GEMINI_API_KEY set?"}
    E -- no --> F["_select_offline():<br/>recent-N conversations + 1 related person"]
    E -- yes --> G["embed query text + candidate texts<br/>(cache-first, batched)"]
    G --> H{"embedding call succeeded?"}
    H -- no --> F
    H -- yes --> I["cosine similarity<br/>(dot product, both L2-normalized)"]
    I --> J["keep top RAG_TOP_K<br/>above RAG_MIN_SIMILARITY_THRESHOLD"]
    F --> K["_format_context(always_lines, selected)"]
    J --> K
    Z --> L["context string"]
    K --> L
    L --> M{"Gemini call succeeds?"}
    M -- yes --> N["return Gemini-phrased prompt"]
    M -- no --> O{"ollama reachable?"}
    O -- yes --> P["return ollama-phrased prompt"]
    O -- no --> Q["return offline template<br/>e.g. 'This is John, your son.'"]
```

The "always-include" lines (name, relationship, last interaction, and any
fact flagged `"important": true`) bypass ranking entirely — they're in every
prompt regardless of what's being discussed. Only the remaining facts,
conversation history, and related-people notes compete for the ranked slots,
which is what keeps an unrelated family member out of the prompt unless the
live conversation is actually about them.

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
    participant VT as VoiceThread
    participant W as Whisper (local model)
    participant DT as DisplayThread
    participant RT as RagThread

    loop every AUDIO_CHUNK_SECONDS
        Mic->>VT: sd.rec() chunk
        VT->>VT: rms_energy(audio)
        alt energy < VAD_RMS_THRESHOLD
            VT->>VT: skip chunk (avoids hallucinated text on silence)
        else energy >= VAD_RMS_THRESHOLD
            VT->>W: model.transcribe(audio, fp16=False)
            W-->>VT: text
            VT->>DT: transcript_queue.put(text)
            VT->>RT: LatestValue.set(text) — non-consuming
        end
    end
```

### 5.5 Memory write-back (`append_memory_event`)

```mermaid
flowchart TD
    A["append_memory_event(name, transcript_text)"] --> B{"name or text empty?"}
    B -- yes --> Z1["return False — no write"]
    B -- no --> C["load memories, or seed a starter dict"]
    C --> D["normalize recent_conversations to plain text"]
    D --> E{"last entry == new text?"}
    E -- yes --> Z2["return False — dedupe consecutive repeats"]
    E -- no --> F["append text, trim to last max_recent,<br/>update last_interaction timestamp"]
    F --> G{"len(conversations) %<br/>MEMORY_SUMMARIZE_AFTER_EVENTS == 0?"}
    G -- yes --> H["_summarize_recent_conversations():<br/>compact into conversation_summaries, trim to 10"]
    G -- no --> I["write JSON to data/memories/&lt;name&gt;.json"]
    H --> I
    I --> J["return True"]
```

**This function exists in `rag_pipeline.py` but the PoC's own `main.py` and
`voice.py` never call it** — the desktop demo's live transcript is displayed
and used for retrieval, but never written back into a person's memory file.
The only current caller is the Phase 2 FastAPI worker (§7), which calls it
from a `POST /memory-event` endpoint. Something to be aware of if extending
the PoC: the write-back capability already exists, it's just not wired into
the live desktop loop yet.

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
