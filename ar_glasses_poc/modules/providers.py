"""Swappable generation and retrieval backends.

The pipeline used to hardcode a Gemini-then-ollama if/else chain. That made
three things impossible: pointing a deployment at a different provider, using a
local model for retrieval as well as generation, and telling *which* backend
produced a given prompt (so a degraded fallback got cached exactly like a good
answer). This module puts both concerns behind small protocols.

Two independent chains, each ordered by config:

- `TextGenerator`      — phrases the final memory prompt.
  `GeminiGenerator` -> `OllamaGenerator`, then the caller's template.
- `SimilarityProvider` — scores retrieval candidates against the live query.
  `GeminiEmbedder` -> `OllamaEmbedder` -> `TfidfRanker` (no network at all).

Two invariants worth stating plainly, because violating either fails silently
rather than loudly:

1. **Never mix providers inside one retrieval.** A cosine between a Gemini query
   vector and an embeddinggemma candidate vector is a number, but it is not a
   similarity. `similarities()` therefore embeds query and candidates together,
   and a failure returns None so the caller drops to the next provider wholesale
   rather than blending two vector spaces.
2. **The similarity floor is a property of the provider, not of the pipeline.**
   Measured on real memory data, gemini-embedding-001 scores land in 0.548-0.708
   while embeddinggemma:300m lands in 0.132-0.474. One global constant cannot be
   right for both — the old global 0.5 sat below Gemini's noise floor and never
   rejected anything.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Protocol, Sequence

import numpy as np

import config
from modules import text_ranking

logger = logging.getLogger(__name__)


# --- Circuit breaker --------------------------------------------------------

class CircuitBreaker:
    """Stops calling a backend that is reliably failing.

    A slow primary is worse than an absent one: with a 5s timeout against an
    18s median, every call pays the timeout and never gets an answer. After
    `failure_threshold` consecutive failures the breaker opens and the backend
    is skipped entirely until `cooldown_seconds` elapse, then one call is let
    through to test recovery.

    `open_now()` exists for failures that are known to be persistent rather
    than transient — a 429 means the quota is gone, so the next call cannot
    succeed either and there is no point spending a timeout to learn that.
    """

    def __init__(self, failure_threshold: int, cooldown_seconds: float) -> None:
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None

    def allows(self) -> bool:
        """True if a call should be attempted now."""
        with self._lock:
            if self._opened_at is None:
                return True
            if time.monotonic() - self._opened_at >= self._cooldown:
                # Probe: let one call through without resetting the counter, so
                # a still-broken backend re-opens immediately instead of
                # burning `threshold` more timeouts.
                self._opened_at = None
                return True
            return False

    def record_success(self) -> None:
        """Clear the failure streak."""
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        """Count a failure, opening the breaker at the threshold."""
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._threshold:
                self._opened_at = time.monotonic()

    def open_now(self) -> None:
        """Open immediately, for a failure known to be persistent."""
        with self._lock:
            self._consecutive_failures = self._threshold
            self._opened_at = time.monotonic()

    @property
    def is_open(self) -> bool:
        """True while the backend is being skipped."""
        with self._lock:
            return self._opened_at is not None


# --- Generation -------------------------------------------------------------

class TextGenerator(Protocol):
    """Phrases the final memory prompt from an assembled context block."""

    name: str

    def generate(self, context: str, system: str, timeout: float) -> Optional[str]:
        """Return the phrased prompt, or None if this backend could not answer."""


class GeminiGenerator:
    """Google Gemini. Best phrasing when healthy; slow and quota-limited when not."""

    name = "gemini"

    def __init__(self) -> None:
        self.breaker = CircuitBreaker(
            config.LLM_BREAKER_FAILURES, config.LLM_BREAKER_COOLDOWN_SECONDS
        )

    def generate(self, context: str, system: str, timeout: float) -> Optional[str]:
        """Call Gemini; None on any failure, with 429 opening the breaker at once."""
        if not os.environ.get("GEMINI_API_KEY"):
            return None
        if not self.breaker.allows():
            logger.debug("Gemini breaker open; skipping")
            return None
        try:
            from google import genai
            from google.genai import types

            # Clamp: a deadline under the API minimum is rejected as a 400
            # argument error, which would disable this backend while looking
            # like an ordinary fallback in the logs.
            if timeout < config.GEMINI_MIN_DEADLINE_SECONDS:
                logger.warning(
                    "Gemini deadline %.0fs is below the API minimum; using %ds",
                    timeout, config.GEMINI_MIN_DEADLINE_SECONDS,
                )
                timeout = config.GEMINI_MIN_DEADLINE_SECONDS
            client = genai.Client(http_options=types.HttpOptions(timeout=int(timeout * 1000)))
            response = client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=context,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    # Caps hidden reasoning tokens (measured 638 -> 357). This
                    # trims cost, NOT latency — that is dominated by service
                    # queueing. Deliberately no max_output_tokens: thinking
                    # counts against it, and capping it returned truncated
                    # fragments like "This is" that pass an `or None` check
                    # and would reach the patient's display.
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                ),
            )
            text = (response.text or "").strip()
        except Exception as exc:  # noqa: BLE001 - any fault means "try the next backend"
            if _is_permanent_error(exc):
                logger.warning(
                    "Gemini returned a permanent error; skipping it for %ss (%s)",
                    config.LLM_BREAKER_COOLDOWN_SECONDS, str(exc)[:90],
                )
                self.breaker.open_now()
            else:
                logger.info("Gemini call failed (%s); falling back", type(exc).__name__)
                self.breaker.record_failure()
            return None
        if not text:
            self.breaker.record_failure()
            return None
        self.breaker.record_success()
        return text


class OllamaGenerator:
    """Local model via ollama. Slower to load, but steady (~2.5s) once warm."""

    name = "ollama"

    def __init__(self) -> None:
        self.breaker = CircuitBreaker(
            config.LLM_BREAKER_FAILURES, config.LLM_BREAKER_COOLDOWN_SECONDS
        )

    def generate(self, context: str, system: str, timeout: float) -> Optional[str]:
        """Call the local server, retrying once on a 500.

        The retry is not superstition: every observed ollama crash
        (0xc0000409, stack buffer overrun) happened during a *cold* model load,
        never during warm inference, and the reload that follows usually
        succeeds.
        """
        if not self.breaker.allows():
            return None
        for attempt in (1, 2):
            text = self._call(context, system, timeout)
            if text is not None:
                self.breaker.record_success()
                return text
            if attempt == 1:
                logger.info("Ollama call failed; retrying once (cold-load crashes recur here)")
        self.breaker.record_failure()
        return None

    def _call(self, context: str, system: str, timeout: float) -> Optional[str]:
        """One /api/generate round trip."""
        payload: Dict[str, Any] = {
            "model": config.OLLAMA_MODEL,
            "system": system,
            "prompt": context,
            "stream": False,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
        }
        if config.OLLAMA_THINK is not None:
            payload["think"] = config.OLLAMA_THINK
        try:
            body = _post_json(config.OLLAMA_URL, payload, timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            # Models without a thinking mode reject the field outright; retry
            # without it rather than losing the whole backend over one flag.
            if "think" in detail.lower():
                payload.pop("think", None)
                try:
                    body = _post_json(config.OLLAMA_URL, payload, timeout)
                except Exception:  # noqa: BLE001
                    return None
            else:
                logger.info("Ollama HTTP %s: %s", exc.code, detail)
                return None
        except Exception:  # noqa: BLE001
            logger.debug("Ollama unreachable", exc_info=True)
            return None
        return (body.get("response") or "").strip() or None


def model_is_available(model: str) -> Optional[bool]:
    """Is `model` pulled locally? None if the server cannot be reached.

    Worth checking at startup: a configured-but-absent model 404s on every
    call, which silently disables the entire fallback tier. That is exactly
    what "llama3.2" did here — the tier had never once run.
    """
    try:
        request = urllib.request.Request(config.OLLAMA_TAGS_URL)
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return any(entry.get("name") == model for entry in body.get("models") or [])


# --- Retrieval scoring ------------------------------------------------------

class SimilarityProvider(Protocol):
    """Scores candidate texts against a query, higher meaning more relevant."""

    name: str
    min_similarity_threshold: float

    def similarities(
        self, person: str, query: str, texts: Sequence[str], memories_dir: str
    ) -> Optional[np.ndarray]:
        """Scores aligned to `texts`, or None if this provider is unavailable."""


class _CachedEmbeddingProvider:
    """Shared caching for providers that score via embedding vectors.

    Candidate vectors are cached on disk by sha256 of their text, so a given
    fact is embedded once ever. Only the query is embedded per call.
    """

    name = "embedding"
    model_key = ""
    min_similarity_threshold = 0.0

    def embed(self, texts: List[str], task_type: str) -> Optional[List[np.ndarray]]:
        """Embed texts, returning L2-normalized vectors. None on failure."""
        raise NotImplementedError

    def available(self) -> bool:
        """Cheap precondition check before doing any work."""
        return True

    def similarities(
        self, person: str, query: str, texts: Sequence[str], memories_dir: str
    ) -> Optional[np.ndarray]:
        """Embed query and candidates with THIS provider only, then dot them."""
        if not self.available():
            return None
        query_vectors = self.embed([query], config.EMBEDDING_TASK_TYPE_QUERY)
        if not query_vectors:
            return None
        vectors = self._cached_or_embed(person, list(texts), memories_dir)
        if vectors is None:
            return None
        matrix = np.stack([vectors[text] for text in texts])
        # Both sides are L2-normalized, so the dot product is the cosine.
        return matrix @ query_vectors[0]

    def _cached_or_embed(
        self, person: str, texts: List[str], memories_dir: str
    ) -> Optional[Dict[str, np.ndarray]]:
        """Resolve every text to a vector, embedding only cache misses."""
        cache = load_cache(person, memories_dir)
        section = _cache_section(cache, self.model_key, self.dimensionality)
        vectors: Dict[str, np.ndarray] = {}
        misses: List[str] = []
        for text in texts:
            stored = section["vectors"].get(_hash_text(text))
            if stored is not None:
                vectors[text] = np.asarray(stored, dtype=np.float64)
            elif text not in misses:
                misses.append(text)

        for chunk in _chunks(misses, config.EMBEDDING_BATCH_SIZE):
            embedded = self.embed(chunk, config.EMBEDDING_TASK_TYPE_DOCUMENT)
            if embedded is None:
                # Partial state would mean mixing this provider's vectors with
                # whatever the caller falls back to. Abandon wholesale instead.
                return None
            for text, vector in zip(chunk, embedded):
                vectors[text] = vector
                section["vectors"][_hash_text(text)] = vector.tolist()
        if misses:
            save_cache(person, cache, memories_dir)
        return vectors


class GeminiEmbedder(_CachedEmbeddingProvider):
    """gemini-embedding-001. Scores cluster high (0.548-0.708 measured)."""

    name = "gemini"
    min_similarity_threshold = config.RAG_MIN_SIMILARITY_GEMINI

    def __init__(self) -> None:
        self.model_key = config.EMBEDDING_MODEL
        self.dimensionality = config.EMBEDDING_DIMENSIONALITY

    def available(self) -> bool:
        """Requires an API key."""
        return bool(os.environ.get("GEMINI_API_KEY"))

    def embed(self, texts: List[str], task_type: str) -> Optional[List[np.ndarray]]:
        """Batched Gemini embedding call, normalized.

        Gemini does not pre-normalize output truncated below 3072 dims, and
        normalizing an already-unit vector is a no-op, so always normalize.
        """
        if not self.available():
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                http_options=types.HttpOptions(timeout=config.EMBEDDING_TIMEOUT_SECONDS * 1000)
            )
            response = client.models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=config.EMBEDDING_DIMENSIONALITY,
                ),
            )
            return [_normalize(np.asarray(e.values, dtype=np.float64)) for e in response.embeddings]
        except Exception:  # noqa: BLE001
            logger.info("Gemini embedding failed; falling back")
            return None


class OllamaEmbedder(_CachedEmbeddingProvider):
    """embeddinggemma via ollama. Wider score spread (0.132-0.474 measured)."""

    name = "ollama"
    min_similarity_threshold = config.RAG_MIN_SIMILARITY_OLLAMA

    def __init__(self) -> None:
        self.model_key = config.OLLAMA_EMBEDDING_MODEL
        self.dimensionality = config.EMBEDDING_DIMENSIONALITY

    def embed(self, texts: List[str], task_type: str) -> Optional[List[np.ndarray]]:
        """Batched local embedding call. `task_type` has no ollama equivalent."""
        payload = {
            "model": config.OLLAMA_EMBEDDING_MODEL,
            "input": list(texts),
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
        }
        try:
            body = _post_json(config.OLLAMA_EMBED_URL, payload, config.EMBEDDING_TIMEOUT_SECONDS)
        except Exception:  # noqa: BLE001
            logger.debug("Ollama embedding unreachable", exc_info=True)
            return None
        embeddings = body.get("embeddings")
        if not embeddings or len(embeddings) != len(texts):
            return None
        # embeddinggemma returns unit vectors already; normalizing is a no-op
        # that also protects against a future model that does not.
        return [_normalize(np.asarray(v, dtype=np.float64)) for v in embeddings]


class TfidfRanker:
    """Lexical last resort. No network, no model, no cache.

    Strictly weaker than embeddings — it matches "hackathon" to "hackathon" but
    not to "competition" — yet far better than the recency-only rule it
    replaces, and it always works.
    """

    name = "tfidf"
    min_similarity_threshold = config.RAG_MIN_SIMILARITY_TFIDF

    def similarities(
        self, person: str, query: str, texts: Sequence[str], memories_dir: str
    ) -> Optional[np.ndarray]:
        """TF-IDF cosine of the query against each candidate."""
        if not texts:
            return None
        return text_ranking.similarity(query, list(texts))


# --- Embedding cache (per provider) -----------------------------------------
# Sidecar per person:
#   {"models": {"<model key>": {"dimensionality": N, "vectors": {sha256: [...]}}}}
# One section per model, because the pipeline may alternate providers. The old
# single-model format wiped the entire cache whenever the configured model
# changed, so alternating would have forced a full re-embed on every switch.

def _hash_text(text: str) -> str:
    """Stable cache key for one candidate text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_path(person: str, memories_dir: str = config.MEMORIES_DIR) -> str:
    """Path of the per-person embedding sidecar."""
    return os.path.join(memories_dir, f"{person}{config.EMBEDDING_CACHE_SUFFIX}")


def load_cache(person: str, memories_dir: str = config.MEMORIES_DIR) -> Dict[str, Any]:
    """Load the sidecar, migrating the legacy single-model layout if present."""
    path = cache_path(person, memories_dir)
    if not os.path.isfile(path):
        return {"models": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.warning("Malformed embedding cache %s; rebuilding", path)
        return {"models": {}}
    if isinstance(raw.get("models"), dict):
        return raw
    # Legacy: {"model": ..., "dimensionality": ..., "vectors": {...}}
    legacy_model = raw.get("model")
    if legacy_model and isinstance(raw.get("vectors"), dict):
        logger.info("Migrating embedding cache %s to per-provider layout", path)
        migrated = {
            "models": {
                legacy_model: {
                    "dimensionality": raw.get("dimensionality"),
                    "vectors": raw["vectors"],
                }
            }
        }
        # Persist right away. Callers only save when something was embedded,
        # so a fully-cached legacy file would otherwise re-migrate on every
        # call -- doing the work forever and logging it every time.
        save_cache(person, migrated, memories_dir)
        return migrated
    return {"models": {}}


def _cache_section(cache: Dict[str, Any], model_key: str, dimensionality: int) -> Dict[str, Any]:
    """Get (or create) this model's section, discarding it on a dim change."""
    section = cache["models"].get(model_key)
    if (
        not isinstance(section, dict)
        or not isinstance(section.get("vectors"), dict)
        or section.get("dimensionality") != dimensionality
    ):
        section = {"dimensionality": dimensionality, "vectors": {}}
        cache["models"][model_key] = section
    return section


def save_cache(person: str, cache: Dict[str, Any], memories_dir: str = config.MEMORIES_DIR) -> None:
    """Persist the sidecar; failures are logged, never fatal."""
    path = cache_path(person, memories_dir)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except OSError:
        logger.exception("Failed to write embedding cache %s", path)


# --- Chain construction -----------------------------------------------------

_GENERATORS = {"gemini": GeminiGenerator, "ollama": OllamaGenerator}
_SIMILARITY = {"gemini": GeminiEmbedder, "ollama": OllamaEmbedder, "tfidf": TfidfRanker}

# Instances are reused for the life of the process. This is required, not an
# optimization: a CircuitBreaker exists precisely to remember failures across
# calls, so rebuilding the chain every call would reset it and a
# quota-exhausted backend would be retried on every prompt forever.
_instances: Dict[str, Any] = {}
_instances_lock = threading.Lock()


def _get(registry: Dict[str, Any], name: str) -> Any:
    """Return the process-wide instance for `name`, creating it once."""
    key = f"{id(registry)}:{name}"
    with _instances_lock:
        if key not in _instances:
            _instances[key] = registry[name]()
        return _instances[key]


def build_generators(order: Sequence[str] = ()) -> List[TextGenerator]:
    """The configured generation chain, in order (shared instances)."""
    return [_get(_GENERATORS, n) for n in (order or config.LLM_BACKEND_ORDER) if n in _GENERATORS]


def build_similarity_providers(order: Sequence[str] = ()) -> List[SimilarityProvider]:
    """The configured retrieval-scoring chain, in order (shared instances)."""
    return [
        _get(_SIMILARITY, n)
        for n in (order or config.EMBEDDING_BACKEND_ORDER)
        if n in _SIMILARITY
    ]


def reset_instances() -> None:
    """Drop cached instances (and their breaker state). For tests."""
    with _instances_lock:
        _instances.clear()


# --- Helpers ----------------------------------------------------------------

def _normalize(vector: np.ndarray) -> np.ndarray:
    """L2-normalize, leaving a zero vector alone."""
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def _chunks(items: List[str], size: int) -> List[List[str]]:
    """Split into batches; large cold-cache rebuilds must not be one request."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def _post_json(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    """POST JSON and decode the JSON response."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _is_permanent_error(exc: Exception) -> bool:
    """Will retrying this identical request definitely fail again?

    Quota exhaustion (429) and argument errors (400) are both persistent:
    the next call cannot succeed either, so spending a full deadline to
    rediscover that is pure latency. Timeouts and 5xx are NOT persistent.
    """
    text = str(exc)
    return any(marker in text for marker in ("429", "RESOURCE_EXHAUSTED", "400", "INVALID_ARGUMENT"))


# Retained under the old name: the quota case is the one worth naming.
_is_quota_error = _is_permanent_error
