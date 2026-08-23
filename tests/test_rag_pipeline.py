import json
import tempfile
import unittest
from pathlib import Path

import os
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
POC_DIR = REPO_ROOT / "ar_glasses_poc"
sys.path.insert(0, str(POC_DIR))

import config  # noqa: E402
from modules.rag_pipeline import (  # noqa: E402
    _build_candidates,
    _format_context,
    append_memory_event,
    load_memories,
)


class RagPipelineTests(unittest.TestCase):
    def test_append_memory_event_creates_and_updates_memory_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            updated = append_memory_event("jane", "We talked about gardening.", memories_dir=tmpdir)
            self.assertTrue(updated)

            path = Path(tmpdir) / "jane.json"
            self.assertTrue(path.exists())

            data = load_memories("jane", memories_dir=tmpdir)
            self.assertIsNotNone(data)
            self.assertEqual(data["name"], "Jane")
            self.assertEqual(data["recent_conversations"][-1], "We talked about gardening.")
            self.assertTrue(data["last_interaction"])

    def test_append_memory_event_triggers_summary_after_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            original_threshold = config.MEMORY_SUMMARIZE_AFTER_EVENTS
            try:
                config.MEMORY_SUMMARIZE_AFTER_EVENTS = 2
                append_memory_event("jane", "First conversation.", memories_dir=tmpdir)
                append_memory_event("jane", "Second conversation.", memories_dir=tmpdir)
                data = load_memories("jane", memories_dir=tmpdir)
                self.assertIsNotNone(data)
                self.assertGreaterEqual(len(data.get("conversation_summaries", [])), 1)
            finally:
                config.MEMORY_SUMMARIZE_AFTER_EVENTS = original_threshold

    def test_build_context_includes_summaries_and_recent_conversations(self) -> None:
        memories = {
            "name": "Jane",
            "relationship": "daughter",
            "last_interaction": "Today",
            "facts": ["Lives nearby"],
            "conversation_summaries": ["Recent: talked about lunch"],
            "recent_conversations": ["Talked about lunch"],
        }
        always, candidates = _build_candidates("jane", memories)
        # Simulate full retrieval (no ranking/embedding) by selecting every candidate.
        context = _format_context(always, candidates)
        self.assertIn("Conversation summaries:", context)
        self.assertIn("Relevant recent conversations:", context)
        self.assertIn("Lives nearby", context)


if __name__ == "__main__":
    unittest.main()
