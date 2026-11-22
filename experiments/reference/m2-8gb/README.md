# Reference run: Apple M2, 8GB

A complete run of the harness, kept so instructors have a common point of
comparison when a classroom of different machines produces different curves.
These are the numbers quoted in the paper.

| | |
|---|---|
| Machine | Apple M2 laptop, 8GB unified memory, macOS 26.6 |
| Device | MPS, fp16 |
| Software | torch 2.13.0, transformers 5.5.4 |
| Models | Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct |
| Protocol | 6 prompts x K in {1, 2, 3, 4, 6, 8} x 3 repeats, 64 new tokens, one discarded warm-up |
| Wall clock | about 8 minutes |

Produced with:

```bash
python experiments/run_experiments.py --out experiments/reference/m2-8gb/records.json
python experiments/analyze.py --records experiments/reference/m2-8gb/records.json \
    --out experiments/reference/m2-8gb/summary.json
python experiments/verify_claims.py --records experiments/reference/m2-8gb/records.json \
    > experiments/reference/m2-8gb/claims.txt
```

Files: `records.json` (raw per-run measurements), `summary.json` and
`summary.txt` (aggregates), `claims.txt` (claim check: every claim that one
records file can settle passes; the claim that c depends on the pair and
environment is reported as SKIP because it needs a second records file).

## What to point out in class

- **Fewer passes is not less time.** At K = 4 the target ran 3.39x fewer
  passes for a 1.07x speedup; at K = 8, 4.47x fewer passes was a 0.86x
  slowdown. The best K was 3 (1.12x).
- **The verification premise is only approximately true here.** One pass
  over 5 tokens cost 1.21x a single-token step, and 9 tokens cost 1.43x.
  Equation (1) charges both as 1, which is why it over-predicts more as K
  grows.
- **Acceptance depends on the text.** alpha at K = 4 ranged from 0.63
  (creative) to 0.94 (code).
- **Per-position acceptance was flat within noise:** 0.81, 0.79, 0.80, 0.77
  over 351 rounds, chi-square p = 0.77. Small pilot runs had suggested decay;
  more data did not support it.
- **Exactness and floating point.** 90 of 108 speculative outputs were
  byte-identical to the baseline. The other 18 were all the creative prompt,
  which split where the target scored " of" and " casting" one fp16 rounding
  step apart (22.500 vs 22.484). The harness records that gap for every
  mismatch and fails the claim if any gap is larger than a tie.

Expect your own machine to differ, especially in c and speedup. alpha
should be close, because it depends on the models and prompts rather than
the hardware.
