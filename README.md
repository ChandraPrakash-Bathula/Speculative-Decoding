---
title: Speculative Decoding Playground
emoji: ⚡
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Speculative Decoding Playground

Real (not simulated) speculative decoding demo: a FastAPI backend runs
Qwen2.5-0.5B-Instruct as the draft model and Qwen2.5-1.5B-Instruct as the
target model via Transformers' built-in `assistant_model` assisted-generation
API, and records real per-round accept/reject counts by hooking
`AssistedCandidateGenerator`. The frontend visualizes those measurements.
Nothing is randomly generated.

## What is in the app

| Page | For | What it does |
|---|---|---|
| Home (`/`) | first-time visitors | a 30-second in-browser cartoon of "small model guesses, big model checks", a six-word glossary, and where to go next |
| Try it live (`/playground`) | everyone | runs a question twice (big model alone, then with guessing). **Level 1** replays both runs side by side at their real speeds. **Level 2** steps through every round showing the small model's actual guesses, which were kept, and the word the big model wrote itself. **Level 3** (collapsed) holds the research measurements: α̂, ĉ, verification-pass cost, per-position test, K sweep. Opens on a recorded example so it works before the models load. |
| Use it (`/use`) | developers | copy-paste code for Transformers, vLLM and llama.cpp, a "will it help me" checklist, and how to choose K |
| Theory (`/theory`) | learners going deeper | derivation, exactness proof, sampling experiment, the assumptions and when they break |
| Lab guide (`/lab`) | instructors | core and extended paths, prerequisites, exercises, instructor notes |

The recorded examples live in `frontend/src/data/examples-laptop.json` (Apple M2,
8 GB) and `frontend/src/data/examples-gpu.json` (NVIDIA T4, recorded from the
hosted Space). Both are produced by `experiments/record_examples.py`, which uses
the same streaming code path as the live page, either locally or against a
running server (`--server URL`). Re-run it to record your own hardware.

## Before you start

- **No install needed for the core lesson.** The Theory page, including the
  speculative-sampling experiment, runs in the browser, and the hosted Space
  runs the Playground. The [Lab guide](frontend/src/pages/Lab.tsx) (`/lab` in
  the app) lays out a core path and an extended path for a class session.
- **Disk:** about 4GB of model downloads (Qwen2.5-0.5B ~1GB, Qwen2.5-1.5B ~3GB),
  fetched from the Hugging Face Hub on first start.
- **Memory:** both models in fp16 need about 4GB. 8GB machines work but swap
  under load; 16GB is comfortable. Stop the server before running the
  experiment harness, or you pay for two copies of the models.
- **Speed:** seconds per comparison on a GPU or Apple Silicon; tens of seconds
  on CPU, and several minutes for a K sweep. The first request after start-up
  is slower again while models load and kernels warm up.

## Run locally

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/. The backend also serves the frontend as
static files, so there's nothing else to start. To try another model pair from
the same tokenizer family, set `DRAFT_MODEL` and `TARGET_MODEL` before starting.

## Run on a Hugging Face Space

This repo is a Docker Space (see the frontmatter above). Push it to a Space
with GPU hardware selected and it builds automatically. `Dockerfile` installs
dependencies and runs `uvicorn` on port 7860, which is what the Spaces
frontmatter (`app_port: 7860`) expects.

This folder isn't its own git repo yet, so initialize one here first (don't
run `git push` from a parent directory that tracks something else):

```bash
git init
git add .
git commit -m "Speculative decoding playground"
git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
git push space main
```

On a CUDA Space the backend automatically picks `cuda` + fp16 (see device
selection in `backend/main.py`); no config changes needed.

## Notes

- Device/dtype: `cuda` + fp16 if a GPU is available, else `mps` + fp16 on
  Apple Silicon, else `cpu` + fp32.
- Both baseline and speculative generation use greedy decoding (with the
  `repetition_penalty` from Qwen2.5's generation config, applied identically
  in every mode), so their outputs match in exact arithmetic. Speculative
  decoding only changes how many target-model forward passes it takes to get
  there. In fp16 a multi-token verification pass rounds differently from a
  one-token pass, so when the target is tied to within a rounding step the two
  can pick different tokens; `run_experiments.py` records the score gap at
  every such split and `verify_claims.py` fails if any gap is larger than a
  numerical tie. The general guarantee under sampling is demonstrated separately, on
  the Theory page and by `experiments/check_sampling_exactness.py`.
- `K` (the draft-tokens-per-round slider) is applied as
  `num_assistant_tokens` with a constant schedule and with
  `assistant_confidence_threshold` disabled, so the draft proposes exactly K
  tokens every round, as Equation (1) assumes, instead of adapting or stopping
  early.
- `alpha_hat` is the maximum-likelihood acceptance rate, accepted / (accepted
  + rounds that ended in a rejection). The share of drafted tokens kept,
  accepted / proposed, is reported separately as `acceptance_fraction`; it is
  lower because it counts drafts the target never evaluated.
- `POST /bench/verify_cost` times one target pass over 1 to 33 tokens, which
  measures the premise that verifying K tokens costs about one pass.
