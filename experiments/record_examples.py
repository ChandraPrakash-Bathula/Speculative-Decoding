"""
Record the example runs the Playground shows before anyone presses "Run".

For each preset prompt this runs the big model alone, then the big model with
the small model guessing ahead, through exactly the same streaming code path
the live Playground uses, and saves what came back: the text, every round's
guesses and verdicts, and when each piece of text appeared. Nothing is edited
or invented; the file is the server's own output.

Usage (from the repository root):
    python experiments/record_examples.py
    python experiments/record_examples.py --k 4 --max-new-tokens 64

Writes frontend/src/data/examples.json, which the frontend bundles. Re-run it
on your own machine if you want the built-in examples to show your hardware.
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import transformers  # noqa: E402

from backend.main import (  # noqa: E402
    DEVICE,
    DTYPE,
    DRAFT_MODEL_NAME,
    TARGET_MODEL_NAME,
    load_models,
    stream_generation,
)

OUT = REPO_ROOT / "frontend" / "src" / "data" / "examples.json"

# Must match PRESETS in frontend/src/pages/Playground.tsx, which looks examples
# up by prompt text.
PROMPTS = [
    "Explain what a hash map is and give a short example.",
    "Write a Python function that reverses a linked list.",
    "Summarise why transformers replaced RNNs for sequence modelling.",
]


def run(prompt: str, k: int, mode: str, max_new_tokens: int) -> dict:
    """Drain one streamed generation and return its final summary event."""
    final = None
    for frame in stream_generation(prompt, k, mode, max_new_tokens):
        payload = json.loads(frame[len("data: "):])
        if payload.get("type") == "error":
            raise RuntimeError(payload["message"])
        if payload.get("type") == "done":
            final = payload
    if final is None:
        raise RuntimeError(f"no result for {mode} on {prompt!r}")
    final.pop("type", None)
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    print(f"Loading {DRAFT_MODEL_NAME} and {TARGET_MODEL_NAME} on {DEVICE} ...")
    load_models()

    # the first generation pays for warm-up, so it is run and thrown away
    print("Warm-up run (discarded) ...")
    run(PROMPTS[0], args.k, "speculative", 16)

    examples = []
    for prompt in PROMPTS:
        print(f"Recording: {prompt}")
        baseline = run(prompt, args.k, "baseline", args.max_new_tokens)
        speculative = run(prompt, args.k, "speculative", args.max_new_tokens)
        print(
            f"  normal {baseline['total_time_ms'] / 1000:.2f}s, "
            f"with guessing {speculative['total_time_ms'] / 1000:.2f}s, "
            f"same text: {baseline['text'] == speculative['text']}"
        )
        examples.append({"prompt": prompt, "baseline": baseline, "speculative": speculative})

    meta = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": DEVICE,
        "dtype": str(DTYPE).replace("torch.", ""),
        "machine": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "draft_model": DRAFT_MODEL_NAME,
        "target_model": TARGET_MODEL_NAME,
        "k": args.k,
        "max_new_tokens": args.max_new_tokens,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "examples": examples}, indent=1))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
