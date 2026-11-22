"""
Speculative decoding playground backend.

Loads a small "draft" model and a larger "target" model from the same
tokenizer family (Qwen2.5) once at startup, then exposes a single
/generate endpoint that runs either plain (baseline) generation on the
target model or speculative ("assisted") generation using the draft
model as HF's `assistant_model`.

Round-level accept/reject counts are not exposed by `generate()`'s return
value, so we subclass transformers' `AssistedCandidateGenerator` and hook
its `get_candidates` / `update_candidate_strategy` methods -- the exact
points where the draft proposes tokens and the target reports how many
were accepted. Nothing here is simulated: every field in the response is
read off that hook or off wall-clock timing around the real generate() call.
"""

import json
import os
import queue
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.candidate_generator import AssistedCandidateGenerator
from transformers.generation.streamers import BaseStreamer

# The pair is configurable so learners can separate what is specific to one
# configuration from what generalises (see the Lab guide). The two models must
# share a tokenizer, so stay within one family, e.g.
#   DRAFT_MODEL=Qwen/Qwen2.5-0.5B-Instruct TARGET_MODEL=Qwen/Qwen2.5-3B-Instruct
DRAFT_MODEL_NAME = os.environ.get("DRAFT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
TARGET_MODEL_NAME = os.environ.get("TARGET_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
DTYPE = torch.float16 if DEVICE in ("cuda", "mps") else torch.float32

state: dict = {}
generate_lock = threading.Lock()


class RecordingAssistedCandidateGenerator(AssistedCandidateGenerator):
    """Same as AssistedCandidateGenerator, but logs proposed/accepted counts per round
    and times how long the draft model itself spends proposing tokens -- a real,
    measured quantity used to estimate the draft/target cost ratio `c` in the
    classic speculative-decoding speedup formula (see the theory page)."""

    def __init__(self, *args, rounds_log=None, stats=None, on_round=None, token_text=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.rounds_log = rounds_log if rounds_log is not None else []
        self.stats = stats if stats is not None else {"draft_time_ms": 0.0}
        # optional callback fired the instant a round is verified, used to push
        # live events to a streaming client
        self.on_round = on_round
        # turns one token id into readable text, so the UI can show the draft's
        # actual guesses (including the rejected ones) instead of only counts
        self.token_text = token_text
        self._pending_proposed = 0
        self._pending_draft_ids: list = []

    def get_candidates(self, input_ids):
        start_len = input_ids.shape[1]
        device_type = input_ids.device.type
        if device_type == "mps":
            torch.mps.synchronize()
        elif device_type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        candidate_ids, candidate_logits = super().get_candidates(input_ids)
        if device_type == "mps":
            torch.mps.synchronize()
        elif device_type == "cuda":
            torch.cuda.synchronize()
        self.stats["draft_time_ms"] += (time.perf_counter() - t0) * 1000
        self._pending_proposed = candidate_ids.shape[1] - start_len
        self._pending_draft_ids = candidate_ids[0, start_len:].tolist()
        return candidate_ids, candidate_logits

    def update_candidate_strategy(self, input_ids, scores, num_matches):
        entry = {"proposed": self._pending_proposed, "accepted": int(num_matches)}
        if self.token_text is not None:
            # By the time this hook runs, transformers has already appended the
            # round's kept tokens to input_ids, so the last id is the token the
            # target chose itself: the correction after a rejected guess, or the
            # bonus token when every guess was accepted.
            entry["draft_tokens"] = [self.token_text(t) for t in self._pending_draft_ids]
            entry["target_token"] = self.token_text(int(input_ids[0, -1]))
        self.rounds_log.append(entry)
        if self.on_round is not None:
            self.on_round(entry)
        super().update_candidate_strategy(input_ids, scores, num_matches)


@contextmanager
def _speculative_candidate_generator(target_model, rounds_log, stats, on_round=None):
    """Temporarily make target_model.generate() build our recording candidate generator."""

    def patched(self, generation_config, input_ids, inputs_tensor, logits_processor, model_kwargs,
                assistant_model=None, target_tokenizer=None, assistant_tokenizer=None):
        return RecordingAssistedCandidateGenerator(
            input_ids=input_ids,
            assistant_model=assistant_model,
            generation_config=generation_config,
            model_kwargs=model_kwargs,
            inputs_tensor=inputs_tensor,
            logits_processor=logits_processor,
            rounds_log=rounds_log,
            stats=stats,
            on_round=on_round,
            token_text=_token_text,
        )

    original = target_model.__class__._get_candidate_generator
    target_model._get_candidate_generator = patched.__get__(target_model, target_model.__class__)
    try:
        yield
    finally:
        target_model._get_candidate_generator = original.__get__(target_model, target_model.__class__)


END_TOKEN_TEXT = "[end]"


def _token_text(token_id: int) -> str:
    """Readable text for one token. Special tokens (end of answer) get a marker
    rather than vanishing, so a round that ends the answer still shows a word."""
    tokenizer = state["tokenizer"]
    if token_id in tokenizer.all_special_ids:
        return END_TOKEN_TEXT
    return tokenizer.decode([token_id])


def _fix_speculation_length(draft_model, k: int):
    """Make the draft propose exactly k tokens every round.

    transformers' defaults would otherwise adapt the length between rounds
    (schedule) and stop drafting early whenever the draft's own top-token
    probability falls below assistant_confidence_threshold (0.4 by default).
    Equation (1) assumes a fixed gamma, so both are switched off here.
    """
    draft_model.generation_config.num_assistant_tokens = k
    draft_model.generation_config.num_assistant_tokens_schedule = "constant"
    draft_model.generation_config.assistant_confidence_threshold = 0.0


def _sync_device():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


def _encode_prompt(tokenizer, prompt: str):
    messages = [{"role": "user", "content": prompt}]
    encoding = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    return encoding.to(DEVICE)


def run_baseline(prompt: str, max_new_tokens: int) -> dict:
    tokenizer = state["tokenizer"]
    target_model = state["target_model"]
    encoding = _encode_prompt(tokenizer, prompt)
    prompt_len = encoding["input_ids"].shape[1]

    _sync_device()
    start = time.perf_counter()
    with torch.no_grad():
        outputs = target_model.generate(
            **encoding,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    _sync_device()
    elapsed_ms = (time.perf_counter() - start) * 1000

    new_ids = outputs.sequences[0][prompt_len:]
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    tokens_generated = new_ids.shape[0]

    return {
        "mode": "baseline",
        "text": text,
        "total_time_ms": elapsed_ms,
        "target_calls": tokens_generated,
        "tokens_generated": tokens_generated,
        "rounds": [],
    }


def estimate_alpha(rounds_log: list):
    """Maximum-likelihood per-token acceptance rate under the i.i.d. model.

    Within a round the target only evaluates drafts up to and including the
    first rejection; drafts after it are discarded unseen. So the evidence is
    `accepted` successes and one failure per round that hit a rejection, and the
    MLE is accepted / (accepted + rejections). The naive accepted / proposed
    counts the never-evaluated drafts as failures and so underestimates alpha
    (at alpha = 0.8, K = 4 it reads about 0.59), which would bias every
    prediction made from it.
    """
    accepted = sum(r["accepted"] for r in rounds_log if r["proposed"] > 0)
    rejections = sum(1 for r in rounds_log if r["proposed"] > 0 and r["accepted"] < r["proposed"])
    if accepted + rejections == 0:
        return None
    return accepted / (accepted + rejections)


def _theory_vs_measurement(rounds_log: list, gamma: int, elapsed_ms: float, draft_time_ms: float, target_calls: int) -> dict:
    """Evaluate the classic speculative-decoding speedup formula (Leviathan et al. 2023;
    Chen et al. 2023) against quantities measured from THIS run, instead of assumed values:

      E[tokens/round] = (1 - alpha^(gamma+1)) / (1 - alpha)
      Speedup(alpha, gamma, c) = (1 - alpha^(gamma+1)) / ((1 - alpha) * (gamma*c + 1))

    alpha is the maximum-likelihood acceptance rate (see estimate_alpha) and c =
    (draft cost per drafted token) / (target cost per forward pass), both measured:
    draft_time_ms comes from timing the drafter's own forward passes, and target
    time is the residual of total wall time. `acceptance_fraction` (accepted /
    proposed) is reported separately: it is the share of drafted tokens kept,
    a useful number but not the alpha the formula takes.
    """
    scored_rounds = [r for r in rounds_log if r["proposed"] > 0]
    total_proposed = sum(r["proposed"] for r in scored_rounds)
    total_accepted = sum(r["accepted"] for r in scored_rounds)
    if total_proposed == 0 or target_calls == 0:
        return {"alpha_hat": None, "acceptance_fraction": None, "c_hat": None, "predicted_speedup": None,
                "verify_pass_ms": None,
                "draft_time_ms": draft_time_ms, "target_time_ms": max(elapsed_ms - draft_time_ms, 0.0)}

    alpha_hat = estimate_alpha(rounds_log)
    target_time_ms = max(elapsed_ms - draft_time_ms, 1e-6)
    target_time_per_call = target_time_ms / target_calls
    draft_time_per_token = draft_time_ms / total_proposed
    c_hat = draft_time_per_token / target_time_per_call if target_time_per_call > 0 else None

    predicted_speedup = None
    if c_hat is not None:
        if alpha_hat > 0.999999:
            predicted_speedup = (gamma + 1) / (gamma * c_hat + 1)
        else:
            predicted_speedup = (1 - alpha_hat ** (gamma + 1)) / ((1 - alpha_hat) * (gamma * c_hat + 1))

    return {
        "alpha_hat": alpha_hat,
        "acceptance_fraction": total_accepted / total_proposed,
        "c_hat": c_hat,
        "predicted_speedup": predicted_speedup,
        "draft_time_ms": draft_time_ms,
        "target_time_ms": target_time_ms,
        # mean time of one verification pass (target + loop overhead), for comparison
        # against the baseline's time per single-token pass
        "verify_pass_ms": target_time_per_call,
    }


def run_speculative(prompt: str, k: int, max_new_tokens: int) -> dict:
    tokenizer = state["tokenizer"]
    target_model = state["target_model"]
    draft_model = state["draft_model"]

    _fix_speculation_length(draft_model, k)

    encoding = _encode_prompt(tokenizer, prompt)
    prompt_len = encoding["input_ids"].shape[1]
    rounds_log: list = []
    stats = {"draft_time_ms": 0.0}

    _sync_device()
    start = time.perf_counter()
    with _speculative_candidate_generator(target_model, rounds_log, stats):
        with torch.no_grad():
            outputs = target_model.generate(
                **encoding,
                assistant_model=draft_model,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.eos_token_id,
            )
    _sync_device()
    elapsed_ms = (time.perf_counter() - start) * 1000

    new_ids = outputs.sequences[0][prompt_len:]
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    tokens_generated = new_ids.shape[0]

    # Decode the text emitted in each round (accepted tokens + the target's own
    # bonus token) so the frontend can reveal real text in sync with the rounds,
    # instead of just showing counts. This is a slice of the real output, not a guess.
    round_texts = []
    cursor = 0
    for round_entry in rounds_log:
        emitted = min(round_entry["accepted"] + 1, tokens_generated - cursor)
        emitted = max(emitted, 0)
        chunk_ids = new_ids[cursor:cursor + emitted]
        round_texts.append(tokenizer.decode(chunk_ids, skip_special_tokens=True))
        cursor += emitted
    if cursor < tokens_generated:
        # trailing tokens generated without an assisted round (rare edge case)
        round_texts.append(tokenizer.decode(new_ids[cursor:], skip_special_tokens=True))

    theory = _theory_vs_measurement(rounds_log, k, elapsed_ms, stats["draft_time_ms"], len(rounds_log))

    return {
        "mode": "speculative",
        "text": text,
        "total_time_ms": elapsed_ms,
        "target_calls": len(rounds_log),
        "tokens_generated": tokens_generated,
        "rounds": rounds_log,
        "round_texts": round_texts,
        "gamma": k,
        **theory,
    }


class QueueStreamer(BaseStreamer):
    """A `generate()` streamer that pushes freshly emitted tokens onto a queue.

    `generate()` calls `put()` with every batch of new token ids. In plain
    decoding that is one token at a time; in assisted decoding it is the whole
    chunk a round committed (accepted drafts plus the target's bonus token), so
    the client sees speculation land in bursts, which is exactly the behaviour
    worth watching.
    """

    def __init__(self, tokenizer, out_queue: "queue.Queue"):
        self.tokenizer = tokenizer
        self.out_queue = out_queue
        self.first_put = True
        # when each chunk of text appeared, in ms since generate() started, so
        # the UI can replay both runs side by side at their real speeds
        self.timeline: list = []
        self.start = time.perf_counter()

    def put(self, value):
        if self.first_put:
            self.first_put = False  # the prompt itself, not generated output
            return
        ids = value if value.dim() == 1 else value[0]
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        # ids arrive on the CPU, so the device work that produced them is done
        t_ms = (time.perf_counter() - self.start) * 1000
        if text:
            self.timeline.append([round(t_ms, 1), text])
            self.out_queue.put(
                {"type": "tokens", "text": text, "count": int(ids.numel()), "t_ms": round(t_ms, 1)}
            )

    def end(self):
        pass


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def stream_generation(prompt: str, k: int, mode: str, max_new_tokens: int):
    """Run generation on a worker thread, yielding SSE events as they happen.

    The generation loop is synchronous and blocking, so it runs in its own
    thread and communicates through a queue; this generator drains that queue
    and forwards each event to the browser the moment it is produced.
    """
    tokenizer = state["tokenizer"]
    target_model = state["target_model"]
    draft_model = state["draft_model"]

    events: "queue.Queue" = queue.Queue()
    encoding = _encode_prompt(tokenizer, prompt)
    prompt_len = encoding["input_ids"].shape[1]
    rounds_log: list = []
    stats = {"draft_time_ms": 0.0}
    result: dict = {}

    streamer = QueueStreamer(tokenizer, events)

    def on_round(entry):
        events.put({"type": "round", **entry})

    def worker():
        try:
            _sync_device()
            start = time.perf_counter()
            streamer.start = start
            if mode == "speculative":
                _fix_speculation_length(draft_model, k)
                with _speculative_candidate_generator(target_model, rounds_log, stats, on_round):
                    with torch.no_grad():
                        outputs = target_model.generate(
                            **encoding,
                            assistant_model=draft_model,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            return_dict_in_generate=True,
                            pad_token_id=tokenizer.eos_token_id,
                            streamer=streamer,
                        )
            else:
                with torch.no_grad():
                    outputs = target_model.generate(
                        **encoding,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                        pad_token_id=tokenizer.eos_token_id,
                        streamer=streamer,
                    )
            _sync_device()
            elapsed_ms = (time.perf_counter() - start) * 1000

            new_ids = outputs.sequences[0][prompt_len:]
            tokens_generated = int(new_ids.shape[0])
            summary = {
                "type": "done",
                "mode": mode,
                "text": tokenizer.decode(new_ids, skip_special_tokens=True),
                "total_time_ms": elapsed_ms,
                "tokens_generated": tokens_generated,
                "rounds": rounds_log,
                "gamma": k if mode == "speculative" else 1,
                "target_calls": len(rounds_log) if mode == "speculative" else tokens_generated,
                "timeline": streamer.timeline,
            }
            if mode == "speculative":
                summary.update(
                    _theory_vs_measurement(
                        rounds_log, k, elapsed_ms, stats["draft_time_ms"], len(rounds_log)
                    )
                )
            result.update(summary)
        except Exception as exc:  # surfaced to the client rather than swallowed
            events.put({"type": "error", "message": str(exc)})
        finally:
            events.put(None)

    with generate_lock:
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        yield _sse({"type": "start", "mode": mode, "K": k, "max_new_tokens": max_new_tokens})
        while True:
            item = events.get()
            if item is None:
                break
            yield _sse(item)
        thread.join()

        if result:
            yield _sse(result)


VERIFY_SIZES = [1, 2, 3, 5, 9, 17, 33]  # K + 1 for K = 0, 1, 2, 4, 8, 16, 32


@torch.no_grad()
def measure_verify_cost(prompt: str, repeats: int = 5) -> dict:
    """Time ONE target forward pass over n new tokens on top of a cached prompt.

    This is the premise speculative decoding rests on: scoring K+1 positions in
    a single pass should cost about as much as scoring one, because at batch
    size 1 each pass is dominated by reading the weights, which happens once
    regardless of n. Rather than assert it, this measures it on the current
    hardware. Each pass computes logits for every position, as verification
    does, and the cache is cropped back afterwards so every n sees the same
    prefix length. The reported figure is the median over `repeats`.
    """
    from transformers import DynamicCache

    tokenizer = state["tokenizer"]
    target_model = state["target_model"]
    input_ids = _encode_prompt(tokenizer, prompt)["input_ids"]
    prefix_len = input_ids.shape[1]
    cache = DynamicCache(config=target_model.config)
    target_model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    # token content does not affect timing; reuse prompt tokens as filler
    filler = input_ids[0].repeat(max(VERIFY_SIZES) // prefix_len + 1)

    points = []
    for n in VERIFY_SIZES:
        new = filler[:n].unsqueeze(0)
        timings = []
        for i in range(repeats + 1):
            _sync_device()
            t0 = time.perf_counter()
            target_model(input_ids=new, past_key_values=cache, use_cache=True)
            _sync_device()
            if i > 0:  # first call per shape is a warm-up
                timings.append((time.perf_counter() - t0) * 1000)
            cache.crop(prefix_len)
        timings.sort()
        points.append({"tokens": n, "ms": timings[len(timings) // 2], "all_ms": timings})

    one = points[0]["ms"]
    for point in points:
        point["relative"] = point["ms"] / one
    return {"prefix_len": prefix_len, "device": DEVICE, "dtype": str(DTYPE), "points": points}


@torch.no_grad()
def next_token_distributions(prompt: str, top: int = 8) -> dict:
    """The draft's q and the target's p for the first reply token, at temperature 1.

    Used by the distributional-exactness experiment: the browser runs the
    speculative-sampling rule on these two real distributions many times and
    checks the emitted tokens follow p. Each model's top tokens are kept and the
    rest of the vocabulary is pooled into one "(other)" outcome, which keeps the
    experiment small without changing the rule (it applies to any partition).
    Also returns the exact expected acceptance at this position,
    alpha = sum_x min(p(x), q(x)) = 1 - TV(p, q).
    """
    tokenizer = state["tokenizer"]
    encoding = _encode_prompt(tokenizer, prompt)
    p = torch.softmax(state["target_model"](**encoding).logits[0, -1].float(), -1)
    q = torch.softmax(state["draft_model"](**encoding).logits[0, -1].float(), -1)
    if p.shape != q.shape:  # vocab padding can differ between sizes; compare the shared range
        n = min(p.shape[0], q.shape[0])
        p, q = p[:n] / p[:n].sum(), q[:n] / q[:n].sum()

    ids = sorted(set(torch.topk(p, top).indices.tolist()) | set(torch.topk(q, top).indices.tolist()),
                 key=lambda i: -float(p[i]))
    outcomes = [{"token": tokenizer.decode([i]), "p": float(p[i]), "q": float(q[i])} for i in ids]
    outcomes.append({
        "token": "(other)",
        "p": max(0.0, 1.0 - sum(o["p"] for o in outcomes)),
        "q": max(0.0, 1.0 - sum(o["q"] for o in outcomes)),
    })
    return {
        "outcomes": outcomes,
        "alpha": float(torch.minimum(p, q).sum()),
        "draft_model": DRAFT_MODEL_NAME,
        "target_model": TARGET_MODEL_NAME,
    }


class PromptRequest(BaseModel):
    prompt: str


class GenerateRequest(BaseModel):
    prompt: str
    K: int = 4
    mode: Literal["baseline", "speculative"]
    max_new_tokens: int = 128


app = FastAPI(title="Speculative Decoding Playground")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def load_models():
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    draft_model = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL_NAME, torch_dtype=DTYPE, low_cpu_mem_usage=True
    ).to(DEVICE)
    target_model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL_NAME, torch_dtype=DTYPE, low_cpu_mem_usage=True
    ).to(DEVICE)
    draft_model.eval()
    target_model.eval()

    state["tokenizer"] = tokenizer
    state["draft_model"] = draft_model
    state["target_model"] = target_model
    print(f"Models loaded on {DEVICE} ({DTYPE}).")


@app.get("/health")
def health():
    return {
        "status": "ok" if "target_model" in state else "loading",
        "device": DEVICE,
        "draft_model": DRAFT_MODEL_NAME,
        "target_model": TARGET_MODEL_NAME,
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    with generate_lock:
        if req.mode == "baseline":
            return run_baseline(req.prompt, req.max_new_tokens)
        return run_speculative(req.prompt, req.K, req.max_new_tokens)


@app.post("/bench/verify_cost")
def verify_cost(req: PromptRequest):
    """Measured cost of one target pass versus the number of tokens it scores."""
    with generate_lock:
        return measure_verify_cost(req.prompt)


@app.post("/distributions")
def distributions(req: PromptRequest):
    """Real next-token distributions of both models, for the sampling-exactness experiment."""
    with generate_lock:
        return next_token_distributions(req.prompt)


@app.post("/generate/stream")
def generate_stream(req: GenerateRequest):
    """Server-sent events: tokens and speculation rounds as they are produced."""
    return StreamingResponse(
        stream_generation(req.prompt, req.K, req.mode, req.max_new_tokens),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # stop nginx-style reverse proxies (HF Spaces included) from
            # buffering the stream, which would defeat the point
            "X-Accel-Buffering": "no",
        },
    )


# The frontend is a Vite/React SPA built to frontend/dist. Hashed assets are
# served straight from /assets; every other unmatched GET falls through to
# index.html so client-side routes (/theory, /playground) survive a hard reload.
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST / full_path).resolve()
        # only serve real files that stay inside dist; anything else is a route
        if full_path and candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST):
            return FileResponse(candidate)
        # index.html names the current hashed bundle, so browsers must re-check
        # it on every visit; otherwise they keep showing the previous deploy
        return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})
else:  # pragma: no cover - dev convenience when the frontend hasn't been built
    @app.get("/")
    def missing_build():
        return {
            "detail": "frontend/dist not found - run `npm install && npm run build` in frontend/",
        }
