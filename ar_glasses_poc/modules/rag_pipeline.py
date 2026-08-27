"""RAG pipeline: memory retrieval + LLM memory-prompt generation.

Loads per-person memory files from `data/memories/{name}.json`, selects
the entries most relevant to the current moment, and asks an LLM to
phrase a warm 1-2 sentence memory prompt.

Retrieval (the context-selection step):
- The person's name/relationship/last interaction, plus any facts
  flagged `"important": true`, are always included.
- Everything else — remaining facts, conversation history, and
  `related_people` entries — becomes a ranked candidate. Candidates are
  embedded once (cached in a sidecar `{name}.embeddings.json`) and
  scored by cosine similarity against the live conversation transcript
  (or a generic cold-start query when nothing has been said yet), so
  only what's relevant right now reaches the LLM. Related people
  compete in the same ranked pool — they surface only when the current
  conversation actually touches them, never as a blanket list.
- Without a GEMINI_API_KEY (or if an embedding call fails), selection
  degrades to recency/importance rules with zero network calls.

LLM backends for the final phrasing, tried in order:
1. Gemini API (if GEMINI_API_KEY is set in the environment / .env)
2. Local ollama server (if reachable)
3. Offline template fallback — so the demo always produces a prompt

Results are cached per person for the cooldown duration so the API is
never called on every detection.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from modules import providers
from shared_state import LatestValue

logger = logging.getLogger(__name__)


def load_memories(name: str, memories_dir: str = config.MEMORIES_DIR) -> Optional[Dict[str, Any]]:
    """Load `data/memories/{name}.json`; None if missing or malformed."""
    path = os.path.join(memories_dir, f"{name}.json")
    if not os.path.isfile(path):
        logger.warning("No memory file for '%s' at %s", name, path)
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.exception("Failed to read memory file %s", path)
        return None


# --- Schema normalization ---------------------------------------------------
# Memory arrays accept both the old flat-string entries and the new object
# form, mixed freely, so hand-edited files never need migration.

def _normalize_fact(raw: Any) -> Tuple[str, bool]:
    """Return (text, important) from a fact entry; empty text = skip."""
    if isinstance(raw, str):
        return raw.strip(), False
    if isinstance(raw, dict):
        return str(raw.get("text", "")).strip(), bool(raw.get("important", False))
    return "", False


def _normalize_conversation(raw: Any) -> Tuple[str, Optional[str]]:
    """Return (text, iso_timestamp) from a conversation entry."""
    if isinstance(raw, str):
        return raw.strip(), None
    if isinstance(raw, dict):
        return str(raw.get("text", "")).strip(), raw.get("timestamp")
    return "", None


def _normalize_related(raw: Any) -> Tuple[Optional[str], Optional[str], bool]:
    """Return (lookup_key, note, primary) from a related_people entry."""
    if isinstance(raw, str):
        return raw.strip().lower() or None, None, False
    if isinstance(raw, dict):
        key = str(raw.get("name", "")).strip().lower() or None
        return key, raw.get("note"), bool(raw.get("primary", False))
    return None, None, False


@dataclass
class Candidate:
    """One ranked-retrieval candidate (fact, conversation, or related person)."""

    text: str
    kind: str  # "fact" | "conversation" | "related_person"
    important: bool = False  # related_person: offline-fallback preference only
    timestamp: Optional[str] = None
    source_name: Optional[str] = None
    display: Optional[str] = None


# --- Candidate building and selection ---------------------------------------

def _summarize_person(memories: Dict[str, Any]) -> str:
    """One-hop auto-derived summary of a related person from their own file."""
    display = memories.get("name", "")
    relationship = memories.get("relationship", "someone")
    summary = f"{display} is the patient's {relationship}" if display else f"The patient's {relationship}"
    chosen_fact = ""
    for raw in memories.get("facts") or []:
        text, important = _normalize_fact(raw)
        if text and (important or not chosen_fact):
            chosen_fact = text
            if important:
                break
    if chosen_fact:
        summary += f"; {chosen_fact}"
    return summary


def _build_candidates(
    name: str, memories: Dict[str, Any], memories_dir: str = config.MEMORIES_DIR
) -> Tuple[List[str], List[Candidate]]:
    """Split a memory file into always-include lines and ranked candidates.

    Facts, conversations, and related people all become plain candidates
    in one pool — relevance ranking treats them uniformly, which is what
    keeps unrelated people out of the prompt.
    """
    always: List[str] = [
        f"Name: {memories.get('name', 'Unknown')}",
        f"Relationship: {memories.get('relationship', 'unknown')}",
        f"Last interaction: {memories.get('last_interaction', 'unknown')}",
    ]
    candidates: List[Candidate] = []

    for raw in memories.get("facts") or []:
        text, important = _normalize_fact(raw)
        if not text:
            continue
        if important:
            always.append(f"Important fact: {text}")
        else:
            candidates.append(Candidate(text=text, kind="fact"))

    summaries = memories.get("conversation_summaries") or []
    if summaries:
        always.append("Conversation summaries: " + " | ".join(summaries))

    for raw in memories.get("recent_conversations") or []:
        text, timestamp = _normalize_conversation(raw)
        if text:
            candidates.append(Candidate(text=text, kind="conversation", timestamp=timestamp))

    for raw in memories.get("related_people") or []:
        key, note, primary = _normalize_related(raw)
        if key is None:
            continue
        display = key.capitalize()
        if note:
            text = str(note).strip()
        else:
            # Exactly one shallow hop into the referenced person's own
            # file — never recursive, so cross-reference cycles are
            # structurally impossible.
            related = load_memories(key, memories_dir)
            if related is None:
                logger.warning("related_people entry '%s' (in '%s') has no memory file; skipping", key, name)
                continue
            display = related.get("name", display)
            text = _summarize_person(related)
        if text:
            candidates.append(
                Candidate(
                    text=text,
                    kind="related_person",
                    important=primary,
                    source_name=key,
                    display=display,
                )
            )
    return always, candidates


def _select_offline(candidates: List[Candidate], recent_n: int) -> List[Candidate]:
    """No-network selection: recent-N conversations + at most one related person.

    Used both when GEMINI_API_KEY is absent and when an embedding call
    fails mid-flight. Non-important facts are dropped entirely here.
    A related person flagged `"primary": true` wins the single slot;
    the flag never bypasses ranking in the online path.
    """
    conversations = sorted(
        (c for c in candidates if c.kind == "conversation"),
        key=lambda c: c.timestamp or "",
        reverse=True,
    )[:recent_n]
    related = [c for c in candidates if c.kind == "related_person"]
    primary = [c for c in related if c.important]
    chosen_related = primary[:1] or related[:1]
    return conversations + chosen_related


def _format_context(always_lines: List[str], selected: List[Candidate]) -> str:
    """Assemble the final flat context string fed to the LLM."""
    lines = list(always_lines)
    facts = [c.text for c in selected if c.kind == "fact"]
    if facts:
        lines.append("Relevant facts: " + "; ".join(facts))
    conversations = [c.text for c in selected if c.kind == "conversation"]
    if conversations:
        lines.append("Relevant recent conversations: " + "; ".join(conversations))
    for candidate in selected:
        if candidate.kind == "related_person":
            label = candidate.display or candidate.source_name or "A related person"
            lines.append(f"Also relevant: {label} — {candidate.text}")
    return "\n".join(lines)


def _rank_candidates(
    name: str,
    candidates: List[Candidate],
    query_text: str,
    memories_dir: str,
    apply_floor: bool = True,
) -> Optional[List[Candidate]]:
    """Score and filter candidates with the first working provider.

    Providers are tried in `config.EMBEDDING_BACKEND_ORDER`. Each attempt
    embeds the query and the candidates together, so a single retrieval never
    mixes vector spaces; if a provider fails, the next one redoes *both*
    sides. Returns None only when every provider failed.

    The floor comes from the provider rather than a global constant: the
    usable cosine range differs by model (Gemini clusters at 0.548-0.708,
    embeddinggemma spreads over 0.132-0.474), so one number cannot fit both.
    """
    texts = [c.text for c in candidates]
    for provider in providers.build_similarity_providers():
        scores = provider.similarities(name, query_text, texts, memories_dir)
        if scores is None:
            continue
        floor = provider.min_similarity_threshold if apply_floor else 0.0
        selected = [
            candidates[i]
            for i in np.argsort(-scores)[: config.RAG_TOP_K]
            if scores[i] >= floor
        ]
        logger.info(
            "Retrieval for '%s' via %s: kept %d/%d (floor %.2f%s, best %.3f)",
            name, provider.name, len(selected), len(candidates), floor,
            "" if apply_floor else " - cold start, floor waived", float(scores.max()),
        )
        return selected
    return None


def _select_context(
    name: str,
    memories: Dict[str, Any],
    query_text: str,
    memories_dir: str = config.MEMORIES_DIR,
    has_query: bool = True,
) -> Tuple[str, List[Candidate]]:
    """Assemble the LLM context, returning it with the candidates it chose.

    `has_query` is False on a cold start (nobody has spoken yet). The
    similarity floor is then waived: with no conversation to be relevant to,
    ranking still orders the candidates sensibly but the absolute scores are
    meaningless, and applying a floor to them returns nothing at all.

    The selected candidates come back alongside the string because the
    offline template needs them too — it used to discard retrieval entirely
    and fall back to name/relationship, wasting the work just done.
    """
    always_lines, candidates = _build_candidates(name, memories, memories_dir)
    if not candidates:
        return "\n".join(always_lines), []

    selected = _rank_candidates(
        name, candidates, query_text, memories_dir, apply_floor=has_query
    )
    if selected is None:
        logger.info("All similarity providers failed; recency selection for '%s'", name)
        selected = _select_offline(candidates, config.RAG_OFFLINE_RECENT_CONVERSATIONS)
    return _format_context(always_lines, selected), selected


# --- Prompt generation ------------------------------------------------------

@dataclass
class PromptResult:
    """A generated prompt plus which backend produced it.

    The source matters downstream: a template fallback must not be cached as
    long as a real answer, or one transient API failure pins a degraded
    prompt on the patient's display for a full cooldown.
    """

    text: str
    source: str  # "gemini" | "ollama" | "template"

    @property
    def from_llm(self) -> bool:
        """True when a language model produced this, not the template."""
        return self.source != "template"


def _generate_fallback(memories: Dict[str, Any], selected: Sequence[Candidate] = ()) -> str:
    """Deterministic template used when no LLM answers.

    Fills from the highest-ranked retrieval candidate rather than discarding
    it. Full sentences are deliberate: a switch to terse keywords mid-session
    is jarring for a cognitively impaired reader, and this template cannot
    fabricate anything because it only interpolates stored fields.
    """
    name = memories.get("name", "someone you know")
    relationship = memories.get("relationship")
    prompt = f"This is {name}"
    if relationship:
        prompt += f", your {relationship}"
    prompt += "."

    for candidate in selected:
        if candidate.kind == "conversation":
            prompt += f" You last talked about {_lower_first(candidate.text)}."
            return prompt
    for candidate in selected:
        if candidate.kind == "fact":
            prompt += f" {name.split()[0]} {_lower_first(candidate.text)}."
            return prompt

    last = memories.get("last_interaction")
    if last:
        prompt += f" You last connected: {last}."
    return prompt


def _lower_first(text: str) -> str:
    """Lowercase the first letter so a stored line reads mid-sentence."""
    stripped = text.strip().rstrip(".")
    return stripped[:1].lower() + stripped[1:] if stripped else stripped


def generate_memory_prompt_detailed(
    name: str, memories_dir: str = config.MEMORIES_DIR, transcript: str = ""
) -> PromptResult:
    """Full RAG flow for one person: load -> retrieve -> generate.

    `transcript` is the latest live conversation snippet; when present it
    drives retrieval so the prompt reflects what is being discussed right
    now. An empty transcript (cold start) uses a generic query instead.

    Generation backends are tried in `config.LLM_BACKEND_ORDER`. The first
    gets `LLM_PRIMARY_TIMEOUT_SECONDS` so a slow primary fails fast to the
    next rather than stalling the display; the last gets the full
    `LLM_TIMEOUT_SECONDS` because there is nothing after it but the template.
    """
    memories = load_memories(name, memories_dir)
    if memories is None:
        return PromptResult(f"This is {name}.", "template")

    spoken = transcript.strip()
    query_text = spoken or config.RAG_COLD_START_QUERY_TEMPLATE.format(
        name=memories.get("name", name)
    )
    context, selected = _select_context(
        name, memories, query_text, memories_dir, has_query=bool(spoken)
    )

    chain = providers.build_generators()
    for index, generator in enumerate(chain):
        is_last = index == len(chain) - 1
        timeout = config.LLM_TIMEOUT_SECONDS if is_last else config.LLM_PRIMARY_TIMEOUT_SECONDS
        text = generator.generate(context, config.LLM_SYSTEM_PROMPT, timeout)
        if text:
            logger.info("Prompt for '%s' generated via %s", name, generator.name)
            return PromptResult(text, generator.name)

    logger.info("No LLM available; using offline template for '%s'", name)
    return PromptResult(_generate_fallback(memories, selected), "template")


def generate_memory_prompt(
    name: str, memories_dir: str = config.MEMORIES_DIR, transcript: str = ""
) -> str:
    """Backward-compatible wrapper returning just the prompt text.

    The repo-root FastAPI worker imports this signature; keep it stable.
    """
    return generate_memory_prompt_detailed(name, memories_dir, transcript).text


def append_memory_event(
    name: str,
    transcript_text: str,
    memories_dir: str = config.MEMORIES_DIR,
    max_recent: int = config.MEMORY_MAX_RECENT_CONVERSATIONS,
) -> bool:
    """Persist one transcript event into the person's memory JSON.

    Returns True when the memory file was updated, False when the input
    was empty or duplicate and no write was needed.

    Conversations are stored raw and never summarized. Retrieval scores
    them individually, and a summary would have to enter the prompt through
    the always-include block -- unranked -- so summarizing actively hurt
    precision while losing detail. `max_recent` is therefore the real memory
    horizon, and it is large: scoring N candidates is a single matvec, and
    RAG_TOP_K still bounds what reaches the LLM.
    """
    normalized_name = name.strip().lower()
    clean_text = transcript_text.strip()
    if not normalized_name or not clean_text:
        return False

    os.makedirs(memories_dir, exist_ok=True)
    path = os.path.join(memories_dir, f"{normalized_name}.json")
    memories = load_memories(normalized_name, memories_dir) or {
        "name": normalized_name.capitalize(),
        "relationship": "",
        "last_interaction": "",
        "facts": [],
        "recent_conversations": [],
    }

    # Normalize to plain text: existing entries may be old-style bare strings
    # or richer {"text": ..., "timestamp": ...} objects (hand-authored seed
    # data). This function only ever appends plain strings, so once touched
    # here an entry's timestamp (if any) isn't preserved.
    conversations = [
        text for text, _ in (_normalize_conversation(raw) for raw in memories.get("recent_conversations") or [])
        if text
    ]
    if conversations and conversations[-1].strip().lower() == clean_text.lower():
        return False

    conversations.append(clean_text)
    memories["recent_conversations"] = conversations[-max_recent:]
    memories["last_interaction"] = time.strftime("%Y-%m-%d %H:%M")

    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(memories, f, indent=2)
    except OSError:
        logger.exception("Failed to write memory file %s", path)
        return False

    logger.info("Saved memory event for '%s'", normalized_name)
    return True


def memories_fingerprint(name: str, memories_dir: str = config.MEMORIES_DIR) -> float:
    """Modification time of a person's memory file; 0.0 if absent.

    Used as a cheap change token so a cached prompt survives exactly as long
    as its inputs do. `append_memory_event` rewrites the file, so any new
    conversation bumps this and invalidates the prompt built without it.
    """
    try:
        return os.path.getmtime(os.path.join(memories_dir, f"{name}.json"))
    except OSError:
        return 0.0


class RagThread(threading.Thread):
    """Async RAG worker.

    Consumes person names from `rag_queue` (pushed by the recognition thread
    on new detections), generates a memory prompt -- using the latest live
    transcript as the retrieval query when available -- and pushes
    {"name": ..., "prompt": ...} to `prompt_queue` for the display.

    Caching is keyed on everything that can change the answer: the person,
    the transcript driving retrieval, and the memory file's mtime. While all
    three hold steady the cached prompt is reused indefinitely, because
    regenerating identical inputs can only produce the same sentence. The
    recognition thread re-triggers every FACE_COOLDOWN_SECONDS regardless, so
    without this a person simply sitting in frame would cost a model call
    every cooldown forever.

    Template fallbacks are the one exception: they expire after
    `RAG_FALLBACK_CACHE_SECONDS` so a transient backend failure cannot pin a
    degraded prompt on the display. That is what used to happen -- a timeout
    left "This is Pranav, your friend." on screen until an unrelated new
    detection happened to fire.
    """

    def __init__(
        self,
        rag_queue: "queue.Queue[str]",
        prompt_queue: "queue.Queue[Dict[str, str]]",
        shutdown_event: threading.Event,
        latest_transcript: Optional[LatestValue] = None,
        memories_dir: str = config.MEMORIES_DIR,
    ) -> None:
        super().__init__(name="RagThread", daemon=True)
        self._rag_queue = rag_queue
        self._prompt_queue = prompt_queue
        self._shutdown = shutdown_event
        self._latest_transcript = latest_transcript if latest_transcript is not None else LatestValue()
        self._memories_dir = memories_dir
        # (name, transcript, memories mtime) -> (result, monotonic timestamp)
        self._cache: Dict[Tuple[str, str, float], Tuple[PromptResult, float]] = {}

    def run(self) -> None:
        """Worker loop: serve prompt requests until shutdown."""
        while not self._shutdown.is_set():
            try:
                name = self._rag_queue.get(timeout=config.QUEUE_GET_TIMEOUT)
            except queue.Empty:
                continue

            transcript = str(self._latest_transcript.get() or "").strip()
            key = (name, transcript, memories_fingerprint(name, self._memories_dir))
            result = self._lookup(key)
            if result is None:
                result = generate_memory_prompt_detailed(
                    name, self._memories_dir, transcript=transcript
                )
                # Re-read the fingerprint: generation is slow enough that a
                # conversation may have been written while it ran, and storing
                # under the stale key would serve an outdated prompt.
                fresh_key = (name, transcript, memories_fingerprint(name, self._memories_dir))
                self._cache[fresh_key] = (result, time.monotonic())
                self._prune()

            try:
                self._prompt_queue.put_nowait({"name": name, "prompt": result.text})
            except queue.Full:
                logger.warning("Prompt queue full; dropping prompt for '%s'", name)
        logger.info("RAG thread exited")

    def _lookup(self, key: Tuple[str, str, float]) -> Optional[PromptResult]:
        """Return the cached prompt for these exact inputs, if still valid."""
        entry = self._cache.get(key)
        if entry is None:
            return None
        result, stored_at = entry
        if not result.from_llm:
            # Degraded answer: retry soon rather than waiting for a change.
            if time.monotonic() - stored_at >= config.RAG_FALLBACK_CACHE_SECONDS:
                return None
        logger.info(
            "Reusing %s prompt for '%s' (inputs unchanged)", result.source, key[0]
        )
        return result

    def _prune(self) -> None:
        """Bound the cache; every new transcript adds a key."""
        if len(self._cache) <= config.RAG_PROMPT_CACHE_ENTRIES:
            return
        for stale in sorted(self._cache, key=lambda k: self._cache[k][1])[
            : len(self._cache) - config.RAG_PROMPT_CACHE_ENTRIES
        ]:
            del self._cache[stale]
