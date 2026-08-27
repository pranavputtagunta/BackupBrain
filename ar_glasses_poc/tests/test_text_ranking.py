"""Offline unit tests for the local TF-IDF text-ranking module.

Run from ar_glasses_poc/:
    python -m unittest tests.test_text_ranking -v

The anchor case is a real-shaped Whisper window: five short transcript
entries, two of which carry actual content and two of which are pure
backchannel. Nothing here may touch the network — that is the whole
point of the module, so one test asserts it by making sockets explode.
"""

from __future__ import annotations

import os
import socket
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import text_ranking

# The scenario the module exists for: Whisper filler around two real statements.
WINDOW = [
    "Yeah so um I think the the hackathon went really well actually",
    "Okay okay",
    "I ended up winning first place in the accessibility track with the eye tracking thing",
    "Right yeah that's that's cool",
    "My mom is flying in from Seattle on Thursday for the graduation ceremony",
]
WINNING = WINDOW[2]
SEATTLE = WINDOW[4]


class TokenizeTest(unittest.TestCase):
    """Word-level tokenization, stopword pruning, and length pruning."""

    def test_lowercases_and_drops_punctuation(self):
        self.assertEqual(
            text_ranking.tokenize("Seattle, Thursday -- GRADUATION!"),
            ["seattle", "thursday", "graduation"],
        )

    def test_drops_stopwords_and_short_tokens(self):
        self.assertEqual(text_ranking.tokenize("Yeah I um just a kind of thing"), [])

    def test_curly_and_straight_apostrophes_agree(self):
        self.assertEqual(
            text_ranking.tokenize("that’s cool"), text_ranking.tokenize("that's cool")
        )
        self.assertEqual(text_ranking.tokenize("that's cool"), ["cool"])

    def test_keeps_distinctive_words_whole(self):
        # The reason tiktoken is not used: it would split this into hack+athon.
        self.assertIn("hackathon", text_ranking.tokenize("the hackathon went well"))

    def test_covers_required_filler(self):
        filler = (
            "yeah okay um uh like know really just thing stuff "
            "kind sort right sure gonna wanna"
        )
        for word in filler.split():
            self.assertIn(word, text_ranking.STOPWORDS, msg=word)
        self.assertEqual(text_ranking.tokenize(filler), [])

    def test_empty_input(self):
        self.assertEqual(text_ranking.tokenize(""), [])


class RankEntriesTest(unittest.TestCase):
    """Selecting the informative entries out of a transcript window."""

    def test_whisper_window_keeps_the_two_real_statements(self):
        kept = text_ranking.rank_entries(WINDOW, keep=2)
        self.assertEqual(kept, [WINNING, SEATTLE])

    def test_kept_entries_are_verbatim_and_uncut(self):
        for entry in text_ranking.rank_entries(WINDOW, keep=2):
            self.assertIn(entry, WINDOW)
            self.assertNotIn("...", entry)
        self.assertEqual(
            text_ranking.rank_entries(WINDOW, keep=2)[0],
            "I ended up winning first place in the accessibility track with the eye tracking thing",
        )

    def test_backchannel_is_dropped(self):
        kept = text_ranking.rank_entries(WINDOW, keep=2)
        self.assertNotIn("Okay okay", kept)
        self.assertNotIn("Right yeah that's that's cool", kept)

    def test_preserves_original_relative_order(self):
        # Seattle (index 4) scores below "winning" (index 2) but must still
        # come second in the output, not be reordered by score.
        kept = text_ranking.rank_entries(WINDOW, keep=3)
        self.assertEqual(kept, [entry for entry in WINDOW if entry in kept])

    def test_deterministic_across_repeated_calls(self):
        first = text_ranking.rank_entries(WINDOW, keep=2)
        for _ in range(5):
            self.assertEqual(text_ranking.rank_entries(WINDOW, keep=2), first)
        self.assertEqual(text_ranking.rank_entries(list(WINDOW), keep=2), first)

    def test_degenerate_keeps(self):
        self.assertEqual(text_ranking.rank_entries(WINDOW, keep=0), [])
        self.assertEqual(text_ranking.rank_entries(WINDOW, keep=-1), [])
        self.assertEqual(text_ranking.rank_entries([], keep=3), [])
        self.assertEqual(text_ranking.rank_entries(WINDOW, keep=99), WINDOW)

    def test_all_backchannel_still_returns_something(self):
        noise = ["Okay okay", "Yeah right", "Um sure"]
        kept = text_ranking.rank_entries(noise, keep=1)
        self.assertEqual(kept, ["Okay okay"])  # all score 0; ties break to first

    def test_short_specific_entry_beats_long_rambling_one(self):
        entries = [
            "Yeah so um I mean like you know it was kind of just a thing that "
            "happened and then we sort of went and did the stuff right okay",
            "Dr. Alvarez moved the cardiology appointment to Tuesday",
        ]
        self.assertEqual(
            text_ranking.rank_entries(entries, keep=1),
            ["Dr. Alvarez moved the cardiology appointment to Tuesday"],
        )


class SimilarityTest(unittest.TestCase):
    """Offline stand-in for embedding cosine similarity."""

    def test_shape_and_range(self):
        scores = text_ranking.similarity("hackathon accessibility", WINDOW)
        self.assertIsInstance(scores, np.ndarray)
        self.assertEqual(scores.shape, (len(WINDOW),))
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))

    def test_orientation_matches_embedding_cosine(self):
        candidates = [
            "My mom is flying in from Seattle on Thursday for the graduation ceremony",
            "The hackathon accessibility track used eye tracking",
        ]
        scores = text_ranking.similarity("When does mom land in Seattle?", candidates)
        self.assertGreater(scores[0], scores[1])

    def test_identical_text_scores_one(self):
        candidates = ["Retired firefighter who enjoys fishing", "Lives in Austin"]
        scores = text_ranking.similarity(candidates[0], candidates)
        self.assertAlmostEqual(scores[0], 1.0, places=9)

    def test_no_lexical_overlap_scores_zero(self):
        scores = text_ranking.similarity(
            "cardiology appointment", ["Seattle graduation ceremony"]
        )
        np.testing.assert_allclose(scores, [0.0])

    def test_degenerate_inputs(self):
        self.assertEqual(text_ranking.similarity("anything", []).shape, (0,))
        np.testing.assert_allclose(
            text_ranking.similarity("yeah okay um", WINDOW), np.zeros(len(WINDOW))
        )
        np.testing.assert_allclose(
            text_ranking.similarity("Seattle", ["Okay okay", "Um yeah"]), [0.0, 0.0]
        )

    def test_deterministic_across_repeated_calls(self):
        first = text_ranking.similarity("graduation in Seattle", WINDOW)
        for _ in range(5):
            np.testing.assert_array_equal(
                text_ranking.similarity("graduation in Seattle", WINDOW), first
            )


class NoNetworkTest(unittest.TestCase):
    """The module must be usable with the radio off."""

    def test_ranking_makes_no_network_call(self):
        def explode(*args, **kwargs):
            raise AssertionError("text_ranking must not touch the network")

        with mock.patch.object(socket, "socket", explode), mock.patch.object(
            socket, "getaddrinfo", explode
        ), mock.patch.object(socket, "create_connection", explode):
            kept = text_ranking.rank_entries(WINDOW, keep=2)
            scores = text_ranking.similarity("graduation ceremony", WINDOW)
        self.assertEqual(kept, [WINNING, SEATTLE])
        self.assertEqual(scores.shape, (len(WINDOW),))

    def test_imports_no_third_party_beyond_numpy(self):
        with open(text_ranking.__file__, "r", encoding="utf-8") as f:
            source = f.read()
        for banned in ("import tiktoken", "import regex", "import requests", "sklearn"):
            self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main()
