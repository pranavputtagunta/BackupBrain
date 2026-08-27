"""Re-derive the per-provider similarity floor against real memory data.

The cosine floor decides what reaches the LLM, and it cannot be guessed: the
usable range is a property of the embedding model, not of the pipeline. The
original global 0.5 was a placeholder that turned out to sit *below*
gemini-embedding-001's noise floor, so it never rejected a single candidate
and `RAG_TOP_K` silently did all the filtering.

Measured ranges that produced the current defaults:

    gemini-embedding-001   0.548 - 0.708   -> floor 0.60
    embeddinggemma:300m    0.132 - 0.474   -> floor 0.35

Run this after changing embedding provider or model, or when retrieval starts
surfacing things it should not. Candidate vectors come from the sidecar cache,
so each probe costs one query embedding.

Run from ar_glasses_poc/:
    python scripts/tune_threshold.py "pranav puttagunta" "how was the hackathon"
    python scripts/tune_threshold.py john --provider ollama
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

import config
from modules import providers, rag_pipeline


def report(person: str, queries: List[str], provider_names: List[str]) -> None:
    """Print a score / keep-drop table per provider and probe query."""
    memories = rag_pipeline.load_memories(person)
    if memories is None:
        raise SystemExit(f"No memory file for {person!r} in {config.MEMORIES_DIR}")

    _, candidates = rag_pipeline._build_candidates(person, memories)
    if not candidates:
        raise SystemExit(f"{person!r} has no rankable candidates (only pinned lines)")
    texts = [c.text for c in candidates]
    display = memories.get("name", person)

    for provider in providers.build_similarity_providers(provider_names):
        print(f"\n{'=' * 72}\nprovider: {provider.name}   floor: {provider.min_similarity_threshold}")
        all_scores: List[float] = []
        for query in queries:
            resolved = query or config.RAG_COLD_START_QUERY_TEMPLATE.format(name=display)
            scores = provider.similarities(person, resolved, texts, config.MEMORIES_DIR)
            if scores is None:
                print(f"  UNAVAILABLE for query {resolved[:50]!r}")
                break
            all_scores.extend(float(s) for s in scores)
            print(f"\n  query: {resolved[:60]!r}")
            for i in np.argsort(-scores):
                verdict = "KEEP" if scores[i] >= provider.min_similarity_threshold else "drop"
                print(f"    {scores[i]:.3f}  {verdict}  [{candidates[i].kind}] {candidates[i].text[:52]}")
        if all_scores:
            low, high = min(all_scores), max(all_scores)
            print(f"\n  observed range: {low:.3f} - {high:.3f}")
            # A floor outside the observed range cannot discriminate: below it
            # everything survives, above it nothing does.
            if provider.min_similarity_threshold <= low:
                print("  WARNING: floor is at or below the minimum — it rejects nothing.")
            elif provider.min_similarity_threshold >= high:
                print("  WARNING: floor is at or above the maximum — it rejects everything.")
            else:
                print(f"  suggested floor (midpoint of range): {(low + high) / 2:.2f}")


def main() -> None:
    """Parse args and print the tuning report."""
    load_dotenv(os.path.join(os.path.dirname(config.__file__), "..", ".env"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person")
    parser.add_argument("queries", nargs="*", default=[], help="probe queries; empty = cold start")
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help="limit to these providers (repeatable); default is the configured chain",
    )
    args = parser.parse_args()
    report(args.person, args.queries or [""], args.providers or [])


if __name__ == "__main__":
    main()
