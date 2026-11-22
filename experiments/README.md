# Reproducing the measurements

Every number quoted in the paper and in the lesson comes from this pipeline.
Nothing is hand-copied from a terminal session.

```bash
python experiments/run_experiments.py     # produces results/records.json
python experiments/analyze.py             # produces results/summary.json + summary.txt
python experiments/verify_claims.py       # checks each paper claim, exit 1 on failure
```

A fast smoke run, useful for checking the pipeline works before committing to
the full matrix:

```bash
python experiments/run_experiments.py --quick --max-new-tokens 16 \
    --out experiments/results/smoke.json
python experiments/analyze.py --records experiments/results/smoke.json
```

## What the matrix covers

`run_experiments.py` sweeps 6 prompts across 6 speculation lengths with 3
repeats each, plus a baseline per prompt, for 126 timed generations. The
prompts deliberately span genres (definition, code, explanation, list,
reasoning, creative) because acceptance rate tracks how predictable the
continuation is, and a single prompt would hide that dependence.

One warm-up generation runs first and is discarded. The first call on a device
pays for lazy kernel compilation and allocator warm-up, which would otherwise
be charged to whichever cell happened to run first.

## Read this before quoting a number

**Run it on the configuration you intend to publish.** The draft-to-target
cost ratio `c` depends on both the model pair and the execution environment.
The pair sets the work ratio (a 0.5B draft against a 1.5B target, say); the
environment sets how that work turns
into time (device, precision, kernels, framework overhead, memory pressure).
On a memory-constrained laptop the draft model's per-call overhead dominates
its FLOPs and `c` climbs toward the point where speculation stops paying; on a
GPU the same code and the same two models give a much lower `c`. Results from
one configuration do not transfer to another, and that fact is itself part of
the lesson.

**alpha is the maximum-likelihood estimate.** `analyze.py` recomputes it from
the raw rounds as accepted / (accepted + rounds that ended in a rejection).
Drafts after a rejection are never evaluated, so the naive accepted / proposed
counts them as failures and reads low (about 0.59 at a true alpha of 0.8 with
K = 4). Records written before this was fixed are re-analysed consistently,
because the estimate comes from the rounds, not from the stored field.

**K is fixed.** Transformers would otherwise stop drafting early whenever the
draft's confidence drops below 0.4 (`assistant_confidence_threshold`), making
K a maximum rather than the gamma Equation (1) assumes. The backend switches
that off.

**Quote intervals for per-position acceptance.** The summary gives a 95%
Wilson interval for each position and a chi-square test of whether all
positions share one rate. A significant result shows position-dependent
acceptance; it does not by itself show dependence between acceptance events.

## Other model pairs

```bash
# a different pair from the same tokenizer family
DRAFT_MODEL=Qwen/Qwen2.5-0.5B-Instruct TARGET_MODEL=Qwen/Qwen2.5-3B-Instruct \
    python experiments/run_experiments.py --quick --out experiments/results/pair_0.5b_3b.json
```

## Distributional exactness (no models needed)

```bash
python experiments/check_sampling_exactness.py              # toy distributions
python experiments/check_sampling_exactness.py --real-prompt "Write one word about the sea."
```

The interactive playground decodes greedily, where exactness reduces to equal
texts. This script checks the general guarantee: under sampling, the emitted
token follows the target's distribution whatever the draft is. It runs the
speculative-sampling rule many times, tests the counts against p, and runs a
deliberately flawed variant as a control that the test must reject.

**Close other memory-heavy processes first.** If the machine swaps, the timings
measure the swap, not the models. Note in particular that the FastAPI server
holds its own copy of both models, so stop it before running the harness rather
than paying for two copies.

## Files

| File | Role |
|---|---|
| `run_experiments.py` | runs the matrix, writes raw per-run records, aggregates nothing |
| `analyze.py` | turns raw records into per-K tables, per-position acceptance, and per-genre acceptance |
| `verify_claims.py` | checks each numeric claim against the records; `SKIP` when the records cannot settle it, never a silent pass |
| `check_sampling_exactness.py` | tests speculative sampling's distributional guarantee on toy or real distributions |
| `reference/` | a complete reference run (records, summary, claim check) for instructors to present from |
| `record_examples.py` | records the example runs the Try it live page opens with (`frontend/src/data/examples-<id>.json`), locally or from a running server |
| `results/records.json` | raw measurements plus machine metadata |
| `results/summary.json` | aggregated figures |
| `results/summary.txt` | the same aggregates as a readable report |

The split between recording and aggregating is deliberate: raw records stay
auditable, so any published figure can be traced back to the runs that produced
it, and a disagreement about an aggregate can be settled without re-running the
models.
