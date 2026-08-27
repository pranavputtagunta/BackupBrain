"""Dependency-free lexical ranking: word-level tokenization + TF-IDF.

Two places in the pipeline need to know which piece of text carries the
most information, and neither can assume a network:

1. Whisper hands us a rolling window of short transcript entries. Most of
   them are backchannel ("Okay okay", "Right yeah that's cool") and only
   one or two actually say something worth remembering. `rank_entries`
   picks those out before they are written to a memory file or sent to an
   LLM, so the signal is not diluted by filler.
2. `rag_pipeline` ranks retrieval candidates by embedding cosine
   similarity, which needs GEMINI_API_KEY and a reachable API.
   `similarity` is the offline stand-in: same call shape, same
   orientation (higher = more similar), same [0, 1] range, zero network.

Everything here is stdlib + numpy. No model files, no downloads, no
warm-up cost — it has to work on a plane with the radio off.

Why word-level and not `tiktoken`
---------------------------------
`tiktoken` IS already installed (Whisper pulls it in, with its BPE files
vendored for offline use), so reaching for it would be free. We
deliberately do not. It is a *subword* tokenizer built for LLM input
accounting, not for term importance: it encodes `hackathon` as two
tokens (`hack` + `athon`), which fragments exactly the distinctive,
low-frequency terms that TF-IDF depends on to separate a real statement
from filler. The fragments then collide with unrelated words that happen
to share a prefix. Term weighting wants whole words, so we tokenize on
word boundaries and drop conversational stopwords instead.

Scoring notes
-------------
- IDF is the smoothed form `ln((1 + N) / (1 + df)) + 1`, so a term
  present in every document still gets a small positive weight rather
  than being annihilated, and df=0 is safe.
- `rank_entries` normalizes each entry's summed TF-IDF by
  `sqrt(unique terms)`. Un-normalized, the longest entry always wins on
  volume; dividing by the full term count over-corrects and rewards
  terse fragments. The square root is the usual compromise.
- Both functions score against the corpus they are handed. IDF is
  therefore local and small-sample — good enough to separate content
  from backchannel, but not a general-purpose keyword extractor. (A
  previous prototype tried to emit "top keywords" from the same numbers;
  at five short documents IDF simply favors whatever is rare, so it
  produced things like "that's, went, actually". That idea was dropped
  on purpose — entry ranking is where the value is.)
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Word-level: a letter followed by letters/apostrophes/hyphens. Digits and
# punctuation are not terms here — Whisper renders numbers as words anyway.
_WORD_RE = re.compile(r"[a-z][a-z'’-]+")

# Tokens this short are almost never distinctive ("its", "one" survive; "an",
# "up", "so" do not) and pruning them keeps the vocabulary honest.
MIN_TOKEN_LENGTH = 3

# Standard English stopwords, plus the conversational filler that dominates
# real Whisper transcripts. Speech is far noisier than prose: "yeah", "okay",
# "like", "you know", "kind of", "I just" show up in almost every utterance,
# so leaving them in makes every entry look equally informative.
STOPWORDS: frozenset = frozenset(
    {
        # --- Conversational / Whisper filler ---
        "yeah", "okay", "um", "uh", "like", "know", "really", "just", "thing",
        "stuff", "kind", "sort", "right", "sure", "gonna", "wanna", "hey",
        "hmm", "mhm", "huh", "oh", "ah", "well", "actually", "basically",
        "literally", "anyway", "mean", "guess", "maybe", "lot", "bit", "yes",
        "yep", "nope", "alright", "gotcha",
        # --- Standard English stopwords ---
        "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
        "had", "her", "was", "one", "our", "out", "day", "get", "has", "him",
        "his", "how", "man", "new", "now", "old", "see", "two", "way", "who",
        "boy", "did", "its", "let", "put", "say", "she", "too", "use", "that",
        "with", "have", "this", "will", "your", "from", "they", "been", "were",
        "said", "each", "which", "their", "them", "then", "these", "those",
        "would", "there", "could", "should", "into", "than", "some", "such",
        "very", "when", "what", "where", "here", "more", "most", "other",
        "only", "over", "also", "back", "after", "before", "because", "about",
        "again", "being", "does", "doing", "down", "during", "further",
        "having", "itself", "myself", "himself", "herself", "yourself",
        "themselves", "ourselves", "nor", "off", "once", "own", "same", "under",
        "until", "while", "why", "above", "below", "between", "both", "few",
        "against", "through", "cannot", "shall", "may", "might", "must",
        # --- Contracted forms (the tokenizer keeps apostrophes) ---
        "that's", "it's", "i'm", "i've", "i'll", "i'd", "you're", "you've",
        "we're", "we've", "they're", "they've", "he's", "she's", "there's",
        "here's", "what's", "let's", "don't", "doesn't", "didn't", "isn't",
        "aren't", "wasn't", "weren't", "can't", "won't", "couldn't",
        "wouldn't", "shouldn't", "haven't", "hasn't", "hadn't",
    }
)


def _normalize(text: str) -> str:
    """Lowercase and fold the curly apostrophe so contractions match."""
    return text.lower().replace("’", "'")


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens, minus stopwords and anything <= 2 characters."""
    tokens: List[str] = []
    for match in _WORD_RE.findall(_normalize(text)):
        token = match.strip("'-")
        if len(token) > MIN_TOKEN_LENGTH - 1 and token not in STOPWORDS:
            tokens.append(token)
    return tokens


def _document_frequencies(documents: Sequence[Counter]) -> Counter:
    """Count how many documents each term appears in (at least once)."""
    df: Counter = Counter()
    for counts in documents:
        df.update(counts.keys())
    return df


def _idf_table(documents: Sequence[Counter]) -> Dict[str, float]:
    """Smoothed inverse document frequency for every term in the corpus."""
    total = len(documents)
    df = _document_frequencies(documents)
    return {term: math.log((1 + total) / (1 + count)) + 1.0 for term, count in df.items()}


def rank_entries(entries: List[str], keep: int) -> List[str]:
    """Return the `keep` most informative entries, verbatim and in input order.

    Each entry is one TF-IDF document. An entry's score is the sum of its
    term weights divided by `sqrt(unique terms)`, which stops a long
    rambling entry from beating a short specific one purely on volume.
    Entries with no scoreable tokens (pure backchannel) score 0 and are
    the first to be dropped. Ties break toward the earlier entry, so the
    result is fully deterministic.
    """
    if keep <= 0 or not entries:
        return []
    if keep >= len(entries):
        return list(entries)

    documents = [Counter(tokenize(entry)) for entry in entries]
    idf = _idf_table(documents)
    scores: List[float] = []
    for counts in documents:
        if not counts:
            scores.append(0.0)
            continue
        total = sum(tf * idf[term] for term, tf in counts.items())
        scores.append(total / math.sqrt(len(counts)))

    order = sorted(range(len(entries)), key=lambda i: (-scores[i], i))
    chosen = sorted(order[:keep])
    logger.debug("Ranked %d entries down to %d (scores: %s)", len(entries), keep, scores)
    return [entries[i] for i in chosen]


def similarity(query: str, candidates: List[str]) -> np.ndarray:
    """TF-IDF cosine similarity of `query` against each candidate, in [0, 1].

    The offline stand-in for embedding similarity: same orientation
    (higher = more similar) and same range, so callers can swap it in
    without changing their thresholds. IDF is fitted on the candidates
    only; query terms absent from every candidate are dropped rather than
    inflating the query norm, matching how a fitted vectorizer transforms
    unseen text. Candidates with no scoreable tokens score 0.0.
    """
    if not candidates:
        return np.zeros(0, dtype=np.float64)

    documents = [Counter(tokenize(text)) for text in candidates]
    idf = _idf_table(documents)
    query_counts = Counter(t for t in tokenize(query) if t in idf)

    scores = np.zeros(len(candidates), dtype=np.float64)
    if not query_counts:
        return scores

    query_weights = {term: tf * idf[term] for term, tf in query_counts.items()}
    query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
    if query_norm == 0.0:
        return scores

    for index, counts in enumerate(documents):
        if not counts:
            continue
        weights = {term: tf * idf[term] for term, tf in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            continue
        dot = sum(weight * weights.get(term, 0.0) for term, weight in query_weights.items())
        # Clipped only against float round-off; the maths already bounds
        # non-negative vectors to [0, 1].
        scores[index] = min(1.0, max(0.0, dot / (query_norm * norm)))
    return scores
