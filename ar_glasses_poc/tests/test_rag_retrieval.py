"""Offline unit tests for the RAG pipeline: retrieval, caching, generation.

No network and no GEMINI_API_KEY needed. Similarity providers are replaced by
fixtures whose scores sit in the *realistic* range real embedding models
produce (roughly 0.13-0.71), not orthogonal toy vectors. That distinction
matters: the previous fixtures scored irrelevant candidates at ~0.0, so a
similarity floor appeared to work while the real global floor of 0.5 sat below
gemini-embedding-001's noise floor and never rejected anything.

Run from ar_glasses_poc/:
    python -m unittest tests.test_rag_retrieval -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from typing import List, Optional, Sequence
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from modules import providers, rag_pipeline

SISTER_QUERY = "How is your sister doing?"
FISHING_QUERY = "Have you been fishing lately?"
SARAH_NOTE = "Sarah is John's sister; they talk every week"
TED_SUMMARY = "Ted is the patient's friend; Retired firefighter"

# Scores in the band real embedding models actually return. RELATED is the
# point of the fixture: 0.56 is a plausible-looking score that must still be
# rejected by a correctly calibrated floor.
STRONG, RELATED, WEAK = 0.70, 0.56, 0.20


class FakeProvider:
    """Similarity provider returning hand-authored scores by exact text."""

    name = "fake"

    def __init__(self, scores: dict, threshold: float = 0.60) -> None:
        self._scores = scores
        self.min_similarity_threshold = threshold
        self.calls = 0

    def similarities(self, person, query, texts, memories_dir) -> Optional[np.ndarray]:
        """Look each text up in the fixture, defaulting to WEAK."""
        self.calls += 1
        table = self._scores.get(query, {})
        return np.array([table.get(t, WEAK) for t in texts], dtype=np.float64)


class DeadProvider:
    """Provider that always fails, to exercise chain fallthrough."""

    name = "dead"
    min_similarity_threshold = 0.5

    def __init__(self) -> None:
        self.calls = 0

    def similarities(self, person, query, texts, memories_dir) -> Optional[np.ndarray]:
        """Always unavailable."""
        self.calls += 1
        return None


SCORES = {
    SISTER_QUERY: {SARAH_NOTE: STRONG, TED_SUMMARY: WEAK, "Works in tech": RELATED},
    FISHING_QUERY: {TED_SUMMARY: STRONG, SARAH_NOTE: WEAK},
}

JOHN = {
    "name": "John",
    "relationship": "son",
    "last_interaction": "Tuesday phone call",
    "facts": [
        {"text": "Lives in Austin", "important": True},
        {"text": "Works in tech", "important": False},
        "Has two kids",
    ],
    "recent_conversations": [
        {"text": "Talked about Thanksgiving plans", "timestamp": "2026-06-20T18:00:00"},
        {"text": "Mentioned his new job is going well", "timestamp": "2026-07-10T09:30:00"},
        {"text": "Complained about the Austin heat", "timestamp": "2026-05-01T10:00:00"},
        {"text": "Asked about old photo albums", "timestamp": "2026-04-01T10:00:00"},
    ],
    "related_people": [{"name": "sarah", "note": SARAH_NOTE}, "ted"],
}

TED = {
    "name": "Ted",
    "relationship": "friend",
    "last_interaction": "Coffee last month",
    "facts": [{"text": "Retired firefighter", "important": True}, "Enjoys fishing"],
    "recent_conversations": [],
    "related_people": [],
}


class RagTestBase(unittest.TestCase):
    """Shared temp memories directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.memories_dir = self._tmp.name
        for name, data in (("john", JOHN), ("ted", TED)):
            with open(os.path.join(self.memories_dir, f"{name}.json"), "w", encoding="utf-8") as f:
                json.dump(data, f)

    def tearDown(self):
        self._tmp.cleanup()

    def use(self, *chain):
        """Patch the similarity provider chain."""
        return mock.patch.object(providers, "build_similarity_providers", lambda order=(): list(chain))


class CandidateBuildingTest(RagTestBase):
    """Splitting a memory file into pinned lines and ranked candidates."""

    def test_related_paths(self):
        always, candidates = rag_pipeline._build_candidates("john", JOHN, self.memories_dir)
        self.assertIn("Important fact: Lives in Austin", always)
        related = {c.source_name: c for c in candidates if c.kind == "related_person"}
        self.assertEqual(related["sarah"].text, SARAH_NOTE)  # note used verbatim
        self.assertEqual(related["ted"].text, TED_SUMMARY)  # auto-derived, one hop
        self.assertNotIn("Works in tech", always)  # non-important fact is ranked, not pinned

    def test_backward_compat_old_flat_schema(self):
        old = {
            "name": "Sarah",
            "relationship": "daughter",
            "last_interaction": "Sunday lunch",
            "facts": ["Is a nurse", "Loves gardening"],
            "recent_conversations": ["Talked about tomatoes"],
        }
        always, candidates = rag_pipeline._build_candidates("sarah", old, self.memories_dir)
        self.assertEqual(len(always), 3)
        self.assertEqual(sorted(c.kind for c in candidates), ["conversation", "fact", "fact"])

    def test_legacy_summaries_still_read(self):
        """Files written before summarization was removed must still load."""
        legacy = dict(JOHN, conversation_summaries=["Recent: talked about the garden"])
        always, _ = rag_pipeline._build_candidates("john", legacy, self.memories_dir)
        self.assertTrue(any("garden" in line for line in always))


class RetrievalTest(RagTestBase):
    """Provider chain, relevance filtering, and the similarity floor."""

    def test_relevant_related_person_only(self):
        with self.use(FakeProvider(SCORES)):
            sister, _ = rag_pipeline._select_context("john", JOHN, SISTER_QUERY, self.memories_dir)
            fishing, _ = rag_pipeline._select_context("john", JOHN, FISHING_QUERY, self.memories_dir)
        self.assertIn("Sarah", sister)
        self.assertNotIn("Ted", sister)
        self.assertIn("Ted", fishing)
        self.assertNotIn("Sarah", fishing)
        for context in (sister, fishing):
            self.assertIn("Relationship: son", context)
            self.assertIn("Important fact: Lives in Austin", context)

    def test_threshold_excludes_weak_matches(self):
        """A plausible-but-mediocre score must still be rejected.

        This is the regression guard for the inert floor: "Works in tech"
        scores 0.56 -- comfortably above the old global 0.5, so it used to
        survive -- and must be dropped by a correctly calibrated 0.60.
        """
        with self.use(FakeProvider(SCORES, threshold=0.60)):
            context, selected = rag_pipeline._select_context(
                "john", JOHN, SISTER_QUERY, self.memories_dir
            )
        self.assertIn("Sarah", context)
        self.assertNotIn("Works in tech", context)
        self.assertTrue(all(c.text != "Works in tech" for c in selected))

    def test_threshold_is_provider_specific(self):
        """A lower-scoring provider keeps what a higher-threshold one drops."""
        with self.use(FakeProvider(SCORES, threshold=0.50)):
            permissive, _ = rag_pipeline._select_context(
                "john", JOHN, SISTER_QUERY, self.memories_dir
            )
        self.assertIn("Works in tech", permissive)

    def test_chain_falls_through_dead_provider(self):
        dead, alive = DeadProvider(), FakeProvider(SCORES)
        with self.use(dead, alive):
            context, _ = rag_pipeline._select_context("john", JOHN, SISTER_QUERY, self.memories_dir)
        self.assertEqual(dead.calls, 1)
        self.assertEqual(alive.calls, 1)
        self.assertIn("Sarah", context)

    def test_all_providers_dead_falls_back_to_recency(self):
        with self.use(DeadProvider()):
            context, _ = rag_pipeline._select_context("john", JOHN, SISTER_QUERY, self.memories_dir)
        self.assertIn("Relationship: son", context)
        self.assertIn("new job is going well", context)  # recent-3 by timestamp
        self.assertNotIn("photo albums", context)  # oldest of four left out
        self.assertEqual(context.count("Also relevant:"), 1)


class EmbeddingCacheTest(RagTestBase):
    """Per-provider sidecar cache."""

    def _provider(self, model_key, vector, counter):
        provider = providers.OllamaEmbedder()
        provider.model_key = model_key

        def fake_embed(texts, task_type):
            counter.append(len(texts))
            return [np.asarray(vector, dtype=np.float64)] * len(texts)

        provider.embed = fake_embed  # type: ignore[method-assign]
        return provider

    def test_two_providers_coexist_without_wiping(self):
        """The old layout wiped everything on a model change.

        With two providers alternating that would mean a full re-embed on
        every switch, so the cache is sectioned per model instead.
        """
        texts = [SARAH_NOTE, TED_SUMMARY]
        a_calls, b_calls = [], []
        unit = [1.0] + [0.0] * (config.EMBEDDING_DIMENSIONALITY - 1)
        a = self._provider("model-a", unit, a_calls)
        b = self._provider("model-b", unit, b_calls)

        a._cached_or_embed("john", texts, self.memories_dir)
        b._cached_or_embed("john", texts, self.memories_dir)
        a._cached_or_embed("john", texts, self.memories_dir)  # must be a cache hit

        self.assertEqual(sum(a_calls), 2, "model-a re-embedded after model-b wrote")
        self.assertEqual(sum(b_calls), 2)
        cache = providers.load_cache("john", self.memories_dir)
        self.assertEqual(set(cache["models"]), {"model-a", "model-b"})

    def test_legacy_cache_is_migrated(self):
        path = providers.cache_path("john", self.memories_dir)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": "gemini-embedding-001",
                    "dimensionality": config.EMBEDDING_DIMENSIONALITY,
                    "vectors": {"deadbeef": [1.0, 2.0]},
                },
                f,
            )
        cache = providers.load_cache("john", self.memories_dir)
        self.assertIn("gemini-embedding-001", cache["models"])
        self.assertEqual(cache["models"]["gemini-embedding-001"]["vectors"], {"deadbeef": [1.0, 2.0]})

    def test_dimension_change_discards_only_that_section(self):
        cache = {"models": {"m": {"dimensionality": 4, "vectors": {"x": [1, 2, 3, 4]}}}}
        section = providers._cache_section(cache, "m", config.EMBEDDING_DIMENSIONALITY)
        self.assertEqual(section["vectors"], {})
        self.assertEqual(section["dimensionality"], config.EMBEDDING_DIMENSIONALITY)

    def test_batches_are_chunked(self):
        calls = []
        unit = [1.0] + [0.0] * (config.EMBEDDING_DIMENSIONALITY - 1)
        provider = self._provider("chunky", unit, calls)
        provider._cached_or_embed("john", [f"text {i}" for i in range(120)], self.memories_dir)
        self.assertTrue(all(n <= config.EMBEDDING_BATCH_SIZE for n in calls), calls)
        self.assertEqual(sum(calls), 120)


class GenerationTest(RagTestBase):
    """Backend chain, provenance, and the retrieval-filled template."""

    def test_fallback_uses_top_ranked_candidate(self):
        """The template must not discard the retrieval that just ran."""
        _, selected = rag_pipeline._build_candidates("john", JOHN, self.memories_dir)
        conversation = next(c for c in selected if c.kind == "conversation")
        text = rag_pipeline._generate_fallback(JOHN, [conversation])
        self.assertIn("This is John, your son.", text)
        self.assertIn("You last talked about", text)
        self.assertIn(conversation.text.rstrip(".").lower()[:20], text.lower())

    def test_fallback_without_candidates_still_works(self):
        text = rag_pipeline._generate_fallback(JOHN, [])
        self.assertTrue(text.startswith("This is John, your son."))

    def test_fallback_never_addresses_the_recognized_person(self):
        """Patient-safety guard: the patient reads this, about someone else."""
        _, candidates = rag_pipeline._build_candidates("john", JOHN, self.memories_dir)
        text = rag_pipeline._generate_fallback(JOHN, candidates).lower()
        self.assertFalse(text.startswith(("hey ", "hi ")))
        self.assertNotIn("you are john", text)

    def test_system_prompt_names_the_reader(self):
        """B0 regression guard on the prompt itself."""
        prompt = config.LLM_SYSTEM_PROMPT.lower()
        self.assertIn("patient", prompt)
        self.assertIn("third person", prompt)
        self.assertIn("never address that person", prompt)

    def test_generation_chain_order_and_provenance(self):
        class Gen:
            def __init__(self, name, text):
                self.name, self._text, self.timeouts = name, text, []

            def generate(self, context, system, timeout):
                self.timeouts.append(timeout)
                return self._text

        primary, secondary = Gen("primary", None), Gen("secondary", "a warm prompt")
        with self.use(FakeProvider(SCORES)), mock.patch.object(
            providers, "build_generators", lambda order=(): [primary, secondary]
        ):
            result = rag_pipeline.generate_memory_prompt_detailed(
                "john", self.memories_dir, transcript=SISTER_QUERY
            )
        self.assertEqual(result.source, "secondary")
        self.assertTrue(result.from_llm)
        # Primary fails fast; the last backend gets the full budget.
        self.assertEqual(primary.timeouts, [config.LLM_PRIMARY_TIMEOUT_SECONDS])
        self.assertEqual(secondary.timeouts, [config.LLM_TIMEOUT_SECONDS])

    def test_template_used_when_every_backend_fails(self):
        with self.use(FakeProvider(SCORES)), mock.patch.object(
            providers, "build_generators", lambda order=(): []
        ):
            result = rag_pipeline.generate_memory_prompt_detailed("john", self.memories_dir)
        self.assertEqual(result.source, "template")
        self.assertFalse(result.from_llm)

    def test_wrapper_keeps_str_signature_for_the_worker(self):
        with self.use(FakeProvider(SCORES)), mock.patch.object(
            providers, "build_generators", lambda order=(): []
        ):
            self.assertIsInstance(
                rag_pipeline.generate_memory_prompt("john", self.memories_dir), str
            )


class PromptCacheTest(RagTestBase):
    """Caching keys on inputs, not on a clock."""

    def _thread(self):
        import queue as _queue
        import threading

        return rag_pipeline.RagThread(
            _queue.Queue(), _queue.Queue(), threading.Event(), memories_dir=self.memories_dir
        )

    def _key(self, thread, name, transcript):
        return (name, transcript, rag_pipeline.memories_fingerprint(name, self.memories_dir))

    def test_llm_prompt_survives_indefinitely_while_inputs_hold(self):
        """The recognition thread re-triggers every cooldown forever.

        A time-based TTL therefore burned a model call per cooldown to
        regenerate an identical sentence for someone simply sitting still.
        """
        thread = self._thread()
        key = self._key(thread, "john", "about the garden")
        long_ago = time.monotonic() - 3600
        thread._cache[key] = (rag_pipeline.PromptResult("llm text", "gemini"), long_ago)
        self.assertIsNotNone(thread._lookup(key), "unchanged inputs should not expire")

    def test_template_still_expires_on_a_timer(self):
        thread = self._thread()
        key = self._key(thread, "john", "")
        stale = time.monotonic() - config.RAG_FALLBACK_CACHE_SECONDS - 1
        thread._cache[key] = (rag_pipeline.PromptResult("template text", "template"), stale)
        self.assertIsNone(thread._lookup(key), "degraded prompt outlived its short TTL")

    def test_new_conversation_invalidates_the_prompt(self):
        """Writing a memory must not leave a prompt built without it."""
        thread = self._thread()
        key = self._key(thread, "john", "about the garden")
        thread._cache[key] = (rag_pipeline.PromptResult("stale", "gemini"), time.monotonic())
        self.assertIsNotNone(thread._lookup(key))

        time.sleep(0.01)
        rag_pipeline.append_memory_event("john", "a brand new thing said", self.memories_dir)
        new_key = self._key(thread, "john", "about the garden")
        self.assertNotEqual(key, new_key, "mtime should have changed")
        self.assertIsNone(thread._lookup(new_key))

    def test_cache_key_includes_transcript(self):
        thread = self._thread()
        key = self._key(thread, "john", "about the garden")
        thread._cache[key] = (rag_pipeline.PromptResult("garden", "gemini"), time.monotonic())
        self.assertIsNotNone(thread._lookup(key))
        self.assertIsNone(thread._lookup(self._key(thread, "john", "about the dog")))

    def test_cache_is_bounded(self):
        thread = self._thread()
        for i in range(config.RAG_PROMPT_CACHE_ENTRIES + 20):
            thread._cache[("john", f"transcript {i}", float(i))] = (
                rag_pipeline.PromptResult("x", "gemini"),
                time.monotonic() + i,
            )
            thread._prune()
        self.assertLessEqual(len(thread._cache), config.RAG_PROMPT_CACHE_ENTRIES)


class ColdStartTest(RagTestBase):
    """With nobody speaking there is no query to be irrelevant to."""

    def test_floor_is_waived_when_nothing_has_been_said(self):
        """A floor applied to cold-start scores returned zero candidates.

        Measured live: the cold-start template scored 0.309 against
        embeddinggemma's 0.35 floor, so the very first prompt on seeing
        someone had no retrieved context at all.
        """
        low = FakeProvider({}, threshold=0.60)  # every text scores WEAK (0.20)
        with self.use(low):
            with_query, sel_q = rag_pipeline._select_context(
                "john", JOHN, SISTER_QUERY, self.memories_dir, has_query=True
            )
            cold, sel_cold = rag_pipeline._select_context(
                "john", JOHN, "generic background", self.memories_dir, has_query=False
            )
        self.assertEqual(sel_q, [], "floor should reject everything for a real query")
        self.assertTrue(sel_cold, "cold start must still surface something")
        self.assertLessEqual(len(sel_cold), config.RAG_TOP_K)


class MemoryWriteTest(RagTestBase):
    """append_memory_event: retention, dedupe, and no summarization."""

    def test_events_accumulate_far_past_the_old_cap(self):
        """The old 20-entry trim also killed summarization permanently."""
        for i in range(30):
            self.assertTrue(
                rag_pipeline.append_memory_event("john", f"event number {i}", self.memories_dir)
            )
        with open(os.path.join(self.memories_dir, "john.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data["recent_conversations"]), 30 + len(JOHN["recent_conversations"]))
        self.assertIn("event number 0", data["recent_conversations"])

    def test_no_summaries_are_written(self):
        for i in range(12):
            rag_pipeline.append_memory_event("john", f"event {i}", self.memories_dir)
        with open(os.path.join(self.memories_dir, "john.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertNotIn("conversation_summaries", data)

    def test_retention_ceiling_is_enforced(self):
        with mock.patch.object(config, "MEMORY_MAX_RECENT_CONVERSATIONS", 5):
            for i in range(10):
                rag_pipeline.append_memory_event(
                    "ted", f"event {i}", self.memories_dir, max_recent=5
                )
        with open(os.path.join(self.memories_dir, "ted.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data["recent_conversations"]), 5)
        self.assertEqual(data["recent_conversations"][-1], "event 9")

    def test_consecutive_duplicate_rejected(self):
        self.assertTrue(rag_pipeline.append_memory_event("john", "same line", self.memories_dir))
        self.assertFalse(rag_pipeline.append_memory_event("john", "same line", self.memories_dir))

    def test_empty_input_rejected(self):
        self.assertFalse(rag_pipeline.append_memory_event("", "text", self.memories_dir))
        self.assertFalse(rag_pipeline.append_memory_event("john", "   ", self.memories_dir))


class CircuitBreakerTest(unittest.TestCase):
    """A slow primary must stop being tried, or it taxes every call."""

    def test_opens_after_threshold_and_recovers_after_cooldown(self):
        breaker = providers.CircuitBreaker(failure_threshold=2, cooldown_seconds=0.05)
        self.assertTrue(breaker.allows())
        breaker.record_failure()
        self.assertTrue(breaker.allows(), "one failure should not open the breaker")
        breaker.record_failure()
        self.assertFalse(breaker.allows(), "breaker should be open at the threshold")
        time.sleep(0.06)
        self.assertTrue(breaker.allows(), "breaker should probe after the cooldown")

    def test_success_clears_the_streak(self):
        breaker = providers.CircuitBreaker(failure_threshold=2, cooldown_seconds=60)
        breaker.record_failure()
        breaker.record_success()
        breaker.record_failure()
        self.assertTrue(breaker.allows())

    def test_open_now_skips_the_threshold(self):
        """A 429 is persistent: every later call fails, so stop immediately."""
        breaker = providers.CircuitBreaker(failure_threshold=5, cooldown_seconds=60)
        breaker.open_now()
        self.assertFalse(breaker.allows())

    def test_permanent_errors_are_recognized(self):
        """429 and 400 cannot succeed on retry; timeouts and 5xx can."""
        self.assertTrue(providers._is_permanent_error(Exception("429 RESOURCE_EXHAUSTED")))
        self.assertTrue(providers._is_permanent_error(Exception("400 INVALID_ARGUMENT")))
        self.assertFalse(providers._is_permanent_error(Exception("ReadTimeout")))
        self.assertFalse(providers._is_permanent_error(Exception("503 UNAVAILABLE")))


class GeminiDeadlineTest(unittest.TestCase):
    """The API rejects a deadline below 10s as a 400, not as a timeout.

    A sub-minimum value therefore does not degrade gracefully -- it disables
    the backend outright while looking like an ordinary fallback in the logs.
    """

    def test_config_respects_the_api_minimum(self):
        self.assertGreaterEqual(
            config.LLM_PRIMARY_TIMEOUT_SECONDS,
            config.GEMINI_MIN_DEADLINE_SECONDS,
            "primary timeout below the Gemini minimum silently disables Gemini",
        )
        self.assertGreaterEqual(
            config.LLM_TIMEOUT_SECONDS, config.GEMINI_MIN_DEADLINE_SECONDS
        )

    def test_short_deadline_is_clamped_not_passed_through(self):
        captured = {}

        class FakeHttpOptions:
            def __init__(self, timeout):
                captured["timeout_ms"] = timeout

        class FakeClient:
            def __init__(self, http_options=None):
                self.models = self

            def generate_content(self, model, contents, config):
                raise RuntimeError("stop after client construction")

        fake_types = mock.MagicMock()
        fake_types.HttpOptions = FakeHttpOptions
        fake_genai = mock.MagicMock()
        fake_genai.Client = FakeClient

        generator = providers.GeminiGenerator()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test"}), mock.patch.dict(
            sys.modules, {"google": mock.MagicMock(genai=fake_genai),
                          "google.genai": fake_genai, "google.genai.types": fake_types}
        ):
            fake_genai.types = fake_types
            generator.generate("ctx", "sys", timeout=3)

        self.assertGreaterEqual(
            captured.get("timeout_ms", 0),
            config.GEMINI_MIN_DEADLINE_SECONDS * 1000,
            "a 3s deadline reached the API instead of being clamped",
        )


if __name__ == "__main__":
    unittest.main()
