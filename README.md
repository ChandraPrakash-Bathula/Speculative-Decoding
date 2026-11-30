---
title: Speculative Decoding Playground
emoji: ⚡
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Fewer Passes, Same Output: Exploring the Performance Trade-offs of Speculative Decoding

An interactive teaching resource on speculative decoding for advanced
undergraduate and early graduate learners. It runs the algorithm on real
models, Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct through the
`assistant_model` path of Hugging Face Transformers, and reports what happens
inside the generation loop: every proposal, every acceptance decision, and the
time spent drafting and verifying. All generation and performance measurements
come from real model runs; recorded examples are labelled, and the
sampling-exactness exercise is an explicitly identified Monte Carlo experiment.

The central lesson is that a reduction in target-model forward passes does not
translate proportionally into a reduction in wall-clock time. Learners measure
the two quantities that decide the outcome, the acceptance rate α and the
draft-to-target cost ratio c, and test the assumptions behind the standard
speedup model rather than taking them on trust.

- **Live demo:** https://huggingface.co/spaces/ChandraPrakashBathula/Speculative-Decoding
- **Source:** https://github.com/ChandraPrakash-Bathula/Speculative-Decoding

## Contents of the application

| Page | Intended reader | Content |
|---|---|---|
| Home (`/`) | first-time visitors | a schematic animation of drafting and verification, a glossary of six terms, and a guide to the rest of the site |
| Try it live (`/playground`) | all learners | answers a question twice, once with the target model alone and once with speculative decoding. **Level 1** replays both runs side by side at their measured speeds. **Level 2** steps through each round, showing the draft model's actual proposals, which were accepted, and the token the target model supplied. **Level 3** (collapsed by default) reports α̂, ĉ, the measured cost of a verification pass, a per-position acceptance test with confidence intervals, and a sweep over K against the closed-form prediction. |
| Use it (`/use`) | practitioners | configuration for Transformers, vLLM and llama.cpp, conditions under which speculation helps, and guidance on choosing K |
| Theory (`/theory`) | learners going further | why verification can be inexpensive at small batch sizes, the algorithm, the proof that the output distribution is preserved (with an in-browser sampling experiment), a step-by-step derivation of the speedup model, a position-homogeneity test and its limits, and post-2023 methods |
| Lab guide (`/lab`) | instructors | prerequisites with refreshers, a 60-minute core path, an extended path, an exercise on changing the model pair, and instructor notes |

The Playground opens on recorded runs so that it can be used before the models
have loaded. Two recorded sets are included, one from an Apple M2 laptop with
8 GB of memory and one from the NVIDIA T4 GPU that hosts the Space. On both
machines this model pair produced no consistent speedup, for different reasons.
On the laptop, the released reference run measured a five-token verification
pass at 1.21 times the cost of an ordinary decoding step; on the T4, verification
was close to the cost of an ordinary step, but each draft step cost about 0.85 of
a target step. The interface explains each run's limiting cost from that run's
own measurements.

## Using the material in a course

- **Core path, about 60 minutes, no installation.** Read the core sections of
  the Theory page, test distributional exactness with the in-browser sampling
  experiment, run one comparison on the hosted Space, and interpret the
  reference results.
- **Extended path, a further 60 to 75 minutes.** Measure the verification-cost
  premise, sweep K, test whether conditional acceptance rates are homogeneous
  across draft positions with confidence intervals, explain why this does not
  establish independence between acceptance events, and optionally change the
  model pair.
- **Reference results.** `experiments/reference/m2-8gb/` contains a complete
  run of the measurement harness with instructor notes, so that a class on
  heterogeneous machines has a common point of comparison.

The Lab guide page gives timings, questions and expected answers for each step.

## Requirements

- **Core path:** a web browser only.
- **Disk:** about 4 GB of model downloads (Qwen2.5-0.5B about 1 GB, Qwen2.5-1.5B
  about 3 GB), fetched from the Hugging Face Hub on first start.
- **Memory:** both models in fp16 need about 4 GB. Machines with 8 GB work but
  may swap under load; 16 GB is comfortable. Stop the server before running the
  experiment harness to avoid loading two copies of the models.
- **Speed:** a comparison takes a few seconds on a GPU or Apple Silicon and tens
  of seconds on a CPU; a K sweep takes several minutes on a CPU. The first
  request after start-up is slower while models load and kernels warm up.

## Running locally

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app
```

Then open http://127.0.0.1:8000/. The backend serves the built frontend, so no
second process is needed. To rebuild the frontend after changes, run
`npm install && npm run build` in `frontend/`. To use another model pair from
the same tokenizer family, set `DRAFT_MODEL` and `TARGET_MODEL` before starting.

## Measurement harness

```bash
python experiments/run_experiments.py           # full matrix: 6 prompts x 6 values of K x 3 repeats
python experiments/run_experiments.py --quick   # classroom-sized subset
python experiments/analyze.py                   # per-K tables, per-position acceptance, per-genre acceptance
python experiments/verify_claims.py             # checks each reported claim against the raw records
python experiments/check_sampling_exactness.py  # tests the sampling guarantee without loading a model
python experiments/record_examples.py --id gpu --label "..." --server URL   # records Playground examples
```

`verify_claims.py` reports `SKIP` rather than a silent pass when a set of
records cannot settle a claim, and exits with a non-zero status on failure.
See `experiments/README.md` for details.

## Deploying to a Hugging Face Space

This repository is a Docker Space, configured by the front matter at the top of
this file. Create a Space with GPU hardware, add it as a remote, and push:

```bash
git remote add space https://huggingface.co/spaces/<user>/<space-name>
git push space main
```

The `Dockerfile` builds the frontend, installs the backend dependencies, and
runs `uvicorn` on port 7860. On a CUDA Space the backend selects `cuda` and
fp16 automatically.

## Implementation notes

- **Device and precision:** `cuda` with fp16 if a GPU is available, otherwise
  `mps` with fp16 on Apple Silicon, otherwise `cpu` with fp32.
- **Decoding:** both modes use greedy decoding with the same generation
  configuration, so their outputs match in exact arithmetic. In fp16 a
  multi-token verification pass rounds differently from a single-token pass,
  so where the target model's top two tokens are within one rounding step the
  runs can diverge. `run_experiments.py` records the score gap at every such
  divergence, and `verify_claims.py` fails if any gap exceeds a numerical tie.
  The guarantee under sampling is demonstrated on the Theory page and by
  `experiments/check_sampling_exactness.py`.
- **Fixed K:** K is applied as `num_assistant_tokens` with a constant schedule
  and `assistant_confidence_threshold` disabled, so the draft model proposes
  exactly K tokens every round, as the speedup model assumes.
- **Acceptance rate:** `alpha_hat` is the maximum-likelihood estimate,
  accepted / (accepted + rounds that ended in a rejection). The share of
  proposals accepted, accepted / proposed, is reported separately as
  `acceptance_fraction`; it is lower because it counts proposals that were
  discarded without evaluation.
- **Verification cost:** `POST /bench/verify_cost` times one target-model pass
  over 1 to 33 tokens, which measures the premise that verifying K tokens costs
  about as much as generating one.
- **Streaming:** `POST /generate/stream` sends server-sent events carrying each
  committed chunk of text with its timestamp, and each round's proposals,
  acceptance count and the target model's own token.

## Licence

The code is released under the MIT License (`LICENSE`). The teaching content,
including the explanatory pages, exercises and recorded data, is released under
CC BY 4.0 (`LICENSE-CONTENT.md`).

## Citation

Bathula, C. P. (2026). *Fewer passes, same output: Exploring the performance
trade-offs of speculative decoding* [Educational resource].
https://github.com/ChandraPrakash-Bathula/Speculative-Decoding
