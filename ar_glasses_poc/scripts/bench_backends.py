"""Benchmark local ollama models for the memory-prompt phrasing task.

The PoC's LLM job is narrow: turn an already-retrieved block of facts into
one or two warm, simple sentences that open by naming the person. That needs
instruction-following and low warm latency, not reasoning capacity — so the
right model is chosen by measurement, not by parameter count.

Reports per candidate:
  - warm latency (the cold-load first call is discarded, not averaged in)
  - tokens generated, to spot models that ramble past the 1-2 sentence brief
  - VRAM residency and GPU/CPU split, read from `ollama ps`
  - addressee correctness: is the reply written TO the patient ABOUT the
    person, rather than addressed to the person? This is the metric that
    actually decided the model choice.

Every candidate is scored against the *same* pre-built context string, so
differences are attributable to the model rather than to retrieval variance.

Run from ar_glasses_poc/:
    python scripts/bench_backends.py
    python scripts/bench_backends.py --person john --trials 5
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

import config
from modules import rag_pipeline

# Only pulled models by default. qwen3.5:2b and llama3.2:3b were benchmarked
# and removed: qwen emitted "You are Pranav." to the patient, and llama
# addressed the recognized person directly on half its outputs.
DEFAULT_CANDIDATES = ["gemma4:e2b"]
DEFAULT_QUERY = "So how did the hackathon go last weekend?"


def _generate(model: str, context: str, think: Optional[bool]) -> Dict[str, Any]:
    """One /api/generate call. Returns {} on failure, with 'error' set."""
    payload: Dict[str, Any] = {
        "model": model,
        "system": config.LLM_SYSTEM_PROMPT,
        "prompt": context,
        "stream": False,
        "keep_alive": "10m",
    }
    if think is not None:
        payload["think"] = think
    request = urllib.request.Request(
        config.OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = json.loads(response.read().decode("utf-8"))
        body["_elapsed"] = time.time() - started
        return body
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"}
    except Exception as exc:  # noqa: BLE001 - benchmark should survive any backend fault
        return {"error": f"{type(exc).__name__}: {exc}"}


def _generate_auto_think(model: str, context: str) -> Dict[str, Any]:
    """Call with think disabled, falling back for models that reject the flag.

    Reasoning-capable models (gemma4) need `think: False` or they burn latency
    on hidden tokens; non-thinking models (llama3.2) reject the field outright.
    """
    result = _generate(model, context, think=False)
    if "error" in result and "think" in result["error"].lower():
        return _generate(model, context, think=None)
    return result


def _ollama_ps() -> Dict[str, Dict[str, str]]:
    """Parse `ollama ps` into {model: {size, processor}}."""
    try:
        output = subprocess.run(
            ["ollama", "ps"], capture_output=True, text=True, timeout=15
        ).stdout
    except Exception:  # noqa: BLE001
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    for line in output.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 5:
            # NAME ID SIZE UNIT PROCESSOR ... e.g. "gemma4:e2b 7fbd 1.7 GB 100% GPU"
            rows[parts[0]] = {"size": f"{parts[2]} {parts[3]}", "processor": " ".join(parts[4:6])}
    return rows


def _addresses_the_patient(text: str, person: str) -> bool:
    """Is this written TO the patient ABOUT the person, as required?

    An earlier version of this check accepted any opener containing the
    person's name or a deictic "here is". That passed meta-preamble like
    "Here's a warm memory prompt:" and scored a model 4/4 whose output was
    unusable -- it addressed the recognized person directly ("Hey Pranav,
    remember how you showed me...") rather than describing them to the
    patient. Score the addressee, not the first word.
    """
    head = text.strip().lower()
    first_name = person.split()[0].lower()
    if head.startswith((f"hey {first_name}", f"hi {first_name}", "here's", "here is")):
        return False
    if f"you are {first_name}" in head:
        return False
    return head.startswith(("this is", "that is", "that's"))


def benchmark(person: str, query: str, candidates: List[str], trials: int) -> None:
    """Score each candidate against one shared context string."""
    memories = rag_pipeline.load_memories(person)
    if memories is None:
        raise SystemExit(f"No memory file for '{person}' in {config.MEMORIES_DIR}")
    context, _ = rag_pipeline._select_context(person, memories, query)
    display_name = memories.get("name", person)

    print(f"person   : {display_name}")
    print(f"query    : {query!r}")
    print(f"context  : {len(context)} chars")
    print(f"trials   : {trials} warm (cold-load call discarded)\n")

    for model in candidates:
        print(f"--- {model} ---")
        cold = _generate_auto_think(model, context)
        if "error" in cold:
            print(f"  UNAVAILABLE: {cold['error']}\n")
            continue
        print(f"  cold call: {cold['_elapsed']:.1f}s (load {cold.get('load_duration', 0) / 1e9:.1f}s)")

        latencies: List[float] = []
        token_counts: List[int] = []
        identity_hits = 0
        samples: List[str] = []
        for _ in range(trials):
            result = _generate_auto_think(model, context)
            if "error" in result:
                print(f"  trial failed: {result['error']}")
                continue
            text = (result.get("response") or "").strip()
            latencies.append(result["_elapsed"])
            token_counts.append(result.get("eval_count", 0))
            identity_hits += _addresses_the_patient(text, display_name)
            samples.append(text)

        if not latencies:
            print("  no successful trials\n")
            continue

        residency = _ollama_ps().get(model, {})
        print(
            f"  warm     : median {statistics.median(latencies):.2f}s  "
            f"min {min(latencies):.2f}s  max {max(latencies):.2f}s"
        )
        print(f"  tokens   : median {statistics.median(token_counts):.0f}")
        print(f"  addressee: {identity_hits}/{len(latencies)} addressed the patient correctly")
        if residency:
            print(f"  resident : {residency.get('size', '?')} on {residency.get('processor', '?')}")
        print(f"  sample   : {samples[0][:150]!r}\n")


def main() -> None:
    """Parse args and run the benchmark."""
    load_dotenv(os.path.join(os.path.dirname(config.__file__), "..", ".env"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", default="pranav puttagunta")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--models", nargs="*", default=DEFAULT_CANDIDATES)
    args = parser.parse_args()
    benchmark(args.person, args.query, args.models, args.trials)


if __name__ == "__main__":
    main()
