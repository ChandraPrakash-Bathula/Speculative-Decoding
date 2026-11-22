"""
Checks the distributional guarantee of speculative SAMPLING, which the greedy
playground cannot show: whatever the draft's q, the emitted token must be
distributed exactly as the target's p.

For each pair (p, q) it runs one speculation step many times: draw x ~ q,
accept with probability min(1, p(x)/q(x)), otherwise draw from the residual
max(0, p - q) / Z. It then tests the emitted-token counts against p with a
chi-square goodness-of-fit test. As a control it runs a flawed variant that
resamples from p (not the residual) on rejection, which is biased; the test
should reject it, and rejecting it more decisively as the trial count grows
is what distinguishes a real bias from noise.

Usage:
    python experiments/check_sampling_exactness.py                     # toy pairs, no models
    python experiments/check_sampling_exactness.py --trials 1000000
    python experiments/check_sampling_exactness.py --real-prompt "Write one word about the sea."

--real-prompt loads both Qwen models (about 4GB) and uses their actual
next-token distributions, with tokens outside either model's top 8 pooled
into one "(other)" outcome. Exit code is 1 if the correct sampler fails.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import _lower_gamma_regularized  # noqa: E402  (chi-square tail, no scipy needed)

TOY_PAIRS = {
    "overconfident draft": ([0.35, 0.25, 0.20, 0.12, 0.08], [0.70, 0.10, 0.10, 0.05, 0.05]),
    "disagreeing draft": ([0.10, 0.50, 0.20, 0.15, 0.05], [0.50, 0.10, 0.20, 0.10, 0.10]),
    "identical models": ([0.40, 0.30, 0.20, 0.10], [0.40, 0.30, 0.20, 0.10]),
}


def speculative_step(p, q, trials, rng, flawed=False):
    """Emitted-token counts from `trials` independent speculation steps (vectorised)."""
    k = len(p)
    x = rng.choice(k, size=trials, p=q)
    accept = rng.random(trials) < np.minimum(1.0, p[x] / q[x])
    residual = np.maximum(0.0, p - q)
    if flawed or residual.sum() == 0:
        fallback_dist = p
    else:
        fallback_dist = residual / residual.sum()
    fallback = rng.choice(k, size=trials, p=fallback_dist)
    emitted = np.where(accept, x, fallback)
    return np.bincount(emitted, minlength=k), accept.mean()


def check_pair(name, p, q, trials, rng):
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    alpha = np.minimum(p, q).sum()
    rows = []
    for label, flawed in (("speculative sampling", False), ("flawed: resample from p", True)):
        counts, accept_rate = speculative_step(p, q, trials, rng, flawed)
        mask = p > 0
        expected = trials * p[mask]
        stat = float((((counts[mask] - expected) ** 2) / expected).sum())
        df = int(mask.sum()) - 1
        pval = 1 - _lower_gamma_regularized(df / 2, stat / 2)
        tv = 0.5 * np.abs(counts / trials - p).sum()
        rows.append((label, tv, pval, accept_rate))

    print(f"\n{name}: alpha = sum min(p, q) = {alpha:.3f}, {trials:,} trials")
    print(f"  {'sampler':<26} {'TV to p':>9} {'chi2 p-value':>13} {'accept rate':>12}")
    for label, tv, pval, acc in rows:
        print(f"  {label:<26} {tv:>9.4f} {pval:>13.3g} {acc:>12.3f}")
    return rows[0][2]


def real_distributions(prompt, top=8):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from main import DRAFT_MODEL_NAME, TARGET_MODEL_NAME  # same pair the app uses

    tok = AutoTokenizer.from_pretrained(TARGET_MODEL_NAME)
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    dists = []
    for name in (TARGET_MODEL_NAME, DRAFT_MODEL_NAME):  # one model in memory at a time
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        with torch.no_grad():
            dists.append(torch.softmax(model(**enc).logits[0, -1], -1).numpy())
        del model
    p, q = dists
    n = min(len(p), len(q))
    p, q = p[:n] / p[:n].sum(), q[:n] / q[:n].sum()
    ids = sorted(set(np.argsort(-p)[:top]) | set(np.argsort(-q)[:top]))
    p_out = np.append(p[ids], max(0.0, 1 - p[ids].sum()))
    q_out = np.append(q[ids], max(0.0, 1 - q[ids].sum()))
    return p_out, q_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--real-prompt", default=None)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    pairs = dict(TOY_PAIRS)
    if args.real_prompt:
        pairs[f"real Qwen p, q after {args.real_prompt!r}"] = real_distributions(args.real_prompt)

    print("A correct sampler should NOT be rejected (p-values spread over [0, 1]);")
    print("the flawed one should be rejected, more decisively as --trials grows.")
    print("Note: with identical models nothing is ever rejected, so both samplers are exact there.")
    failures = 0
    for name, (p, q) in pairs.items():
        pval = check_pair(name, p, q, args.trials, rng)
        # 0.001 rather than 0.05: with several pairs, 0.05 would fail an exact sampler by chance
        if pval < 0.001:
            failures += 1
    if failures:
        print(f"\n{failures} pair(s) rejected the correct sampler at p < 0.001")
        sys.exit(1)
    print("\nspeculative sampling matched p on every pair")


if __name__ == "__main__":
    main()
