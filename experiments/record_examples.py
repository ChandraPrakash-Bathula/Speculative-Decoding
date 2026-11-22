"""
Record the example runs that the Playground displays before a live run.

For each preset prompt, the script runs the target model alone and then the
target model with the draft model proposing tokens, through the same
streaming code path that the live Playground uses. It saves the server's
output unchanged: the generated text, the proposals and verdicts of every
round, and the time at which each piece of text was emitted.

Two modes are supported.

Local (loads both models in this process):
    python experiments/record_examples.py --id laptop \
        --label "Apple M2 laptop, 8 GB"

Remote (records from a running server, such as the hosted Space, without
loading any model locally):
    python experiments/record_examples.py --id gpu \
        --label "NVIDIA T4 GPU (Hugging Face Space)" \
        --server https://chandraprakashbathula-speculative-decoding.hf.space

Each run writes frontend/src/data/examples-<id>.json, which the frontend
bundles. Re-run the script on your own hardware to replace a set.
"""

import argparse
import json
import platform
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "frontend" / "src" / "data"

# Must match PRESETS in frontend/src/pages/Playground.tsx, which looks examples
# up by prompt text.
PROMPTS = [
    "Explain what a hash map is and give a short example.",
    "Write a Python function that reverses a linked list.",
    "Summarise why transformers replaced RNNs for sequence modelling.",
]


def parse_sse(lines):
    """Return the final summary event from an iterable of SSE lines."""
    final = None
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data: "):
            continue
        payload = json.loads(line[len("data: "):])
        if payload.get("type") == "error":
            raise RuntimeError(payload["message"])
        if payload.get("type") == "done":
            final = payload
    if final is None:
        raise RuntimeError("the stream ended without a result")
    final.pop("type", None)
    return final


def make_remote_runner(server: str):
    def run(prompt, k, mode, max_new_tokens):
        body = json.dumps(
            {"prompt": prompt, "K": k, "mode": mode, "max_new_tokens": max_new_tokens}
        ).encode()
        req = urllib.request.Request(
            f"{server}/generate/stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            return parse_sse(resp)

    with urllib.request.urlopen(f"{server}/health", timeout=60) as resp:
        health = json.loads(resp.read())
    if health.get("status") != "ok":
        raise SystemExit(f"server at {server} is not ready: {health}")
    meta = {
        "device": health["device"],
        "dtype": "float16" if health["device"] in ("cuda", "mps") else "float32",
        "draft_model": health["draft_model"],
        "target_model": health["target_model"],
        "source": server,
    }
    return run, meta


def make_local_runner():
    sys.path.insert(0, str(REPO_ROOT))
    import torch
    import transformers

    from backend.main import (
        DEVICE,
        DTYPE,
        DRAFT_MODEL_NAME,
        TARGET_MODEL_NAME,
        load_models,
        stream_generation,
    )

    print(f"Loading {DRAFT_MODEL_NAME} and {TARGET_MODEL_NAME} on {DEVICE} ...")
    load_models()

    def run(prompt, k, mode, max_new_tokens):
        return parse_sse(stream_generation(prompt, k, mode, max_new_tokens))

    meta = {
        "device": DEVICE,
        "dtype": str(DTYPE).replace("torch.", ""),
        "draft_model": DRAFT_MODEL_NAME,
        "target_model": TARGET_MODEL_NAME,
        "source": "local",
        "machine": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    return run, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True, help="short name used in the output file, e.g. laptop or gpu")
    parser.add_argument("--label", required=True, help="hardware description shown in the interface")
    parser.add_argument("--server", help="record from this running server instead of loading models locally")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    run, meta = make_remote_runner(args.server.rstrip("/")) if args.server else make_local_runner()

    # the first generation pays for warm-up, so it is run and discarded
    print("Warm-up run (discarded) ...")
    run(PROMPTS[0], args.k, "speculative", 16)

    examples = []
    for prompt in PROMPTS:
        print(f"Recording: {prompt}")
        baseline = run(prompt, args.k, "baseline", args.max_new_tokens)
        speculative = run(prompt, args.k, "speculative", args.max_new_tokens)
        print(
            f"  target only {baseline['total_time_ms'] / 1000:.2f} s, "
            f"speculative {speculative['total_time_ms'] / 1000:.2f} s, "
            f"identical text: {baseline['text'] == speculative['text']}"
        )
        examples.append({"prompt": prompt, "baseline": baseline, "speculative": speculative})

    meta.update(
        {
            "id": args.id,
            "label": args.label,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "k": args.k,
            "max_new_tokens": args.max_new_tokens,
        }
    )
    out = DATA_DIR / f"examples-{args.id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "examples": examples}, indent=1))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
