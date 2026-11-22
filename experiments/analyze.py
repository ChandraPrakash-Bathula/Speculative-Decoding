"""
Aggregates raw records from run_experiments.py into the numbers the paper and
the lesson quote.

Every figure printed here is derived from experiments/results/records.json and
nothing else, so a reader can re-derive any published value from the raw file.

Usage:
    python experiments/analyze.py
    python experiments/analyze.py --records path/to/records.json
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def alpha_mle(rounds):
    """Maximum-likelihood acceptance rate: accepted / (accepted + rejections).

    Recomputed from raw rounds rather than read from the record, so records
    written before the estimator was corrected (they stored accepted/proposed,
    which counts never-evaluated drafts as failures) are analysed consistently.
    """
    accepted = sum(r["accepted"] for r in rounds if r["proposed"] > 0)
    rejections = sum(1 for r in rounds if r["proposed"] > 0 and r["accepted"] < r["proposed"])
    return accepted / (accepted + rejections) if accepted + rejections else None


def predicted_speedup(alpha, gamma, c):
    if alpha is None or c is None:
        return None
    if alpha > 0.999999:
        return (gamma + 1) / (gamma * c + 1)
    return (1 - alpha ** (gamma + 1)) / ((1 - alpha) * (gamma * c + 1))


def wilson(successes, n, z=1.96):
    """95% Wilson score interval; stays inside [0, 1] and is not zero-width at 100%."""
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _lower_gamma_regularized(s, x):
    if x <= 0:
        return 0.0
    log_prefix = s * math.log(x) - x - math.lgamma(s)
    if x < s + 1:
        term = total = 1.0 / s
        for k in range(1, 500):
            term *= x / (s + k)
            total += term
            if term < total * 1e-14:
                break
        return math.exp(log_prefix) * total
    b, c, d = x + 1 - s, 1e300, 1 / (x + 1 - s)
    h = d
    for i in range(1, 500):
        an = -i * (i - s)
        b += 2
        d = an * d + b
        d = d if abs(d) > 1e-300 else 1e-300
        c = b + an / c
        c = c if abs(c) > 1e-300 else 1e-300
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return 1 - math.exp(log_prefix) * h


def homogeneity_test(positions):
    """Pearson chi-square test that every position shares one acceptance rate.

    This tests the "identically distributed" half of the i.i.d. model across
    positions. It cannot test independence between acceptance events: a
    position is only observed when every earlier one was accepted, so the data
    are conditional rates by construction.
    """
    rows = [p for p in positions if p["reached"] > 0]
    n = sum(r["reached"] for r in rows)
    a = sum(r["accepted"] for r in rows)
    if len(rows) < 2 or a in (0, n):
        return None
    pooled = a / n
    chi2 = 0.0
    for r in rows:
        exp_a, exp_r = r["reached"] * pooled, r["reached"] * (1 - pooled)
        chi2 += (r["accepted"] - exp_a) ** 2 / exp_a + (r["reached"] - r["accepted"] - exp_r) ** 2 / exp_r
    df = len(rows) - 1
    return {
        "chi2": chi2,
        "df": df,
        "p_value": 1 - _lower_gamma_regularized(df / 2, chi2 / 2),
        "small_expected_counts": any(r["reached"] * min(pooled, 1 - pooled) < 5 for r in rows),
    }


def per_position_acceptance(rounds, gamma):
    """P(accept position i | the round reached position i).

    Positions after the first rejection are never evaluated by the target, so
    they are excluded from the denominator rather than counted as rejections.
    Treating them as rejections would manufacture a decay that the data does
    not contain.
    """
    reached = [0] * gamma
    accepted = [0] * gamma
    for r in rounds:
        for i in range(min(r["proposed"], gamma)):
            reached[i] += 1
            if i < r["accepted"]:
                accepted[i] += 1
            else:
                break
    out = []
    for i in range(gamma):
        lo, hi = wilson(accepted[i], reached[i]) if reached[i] else (None, None)
        out.append({
            "position": i + 1,
            "reached": reached[i],
            "accepted": accepted[i],
            "rate": (accepted[i] / reached[i]) if reached[i] else None,
            "ci95": [lo, hi],
        })
    return out


def analyze(bundle):
    meta = bundle["meta"]
    records = bundle["records"]

    baselines = defaultdict(list)  # prompt_id -> [record]
    speculatives = defaultdict(list)  # (prompt_id, k) -> [record]
    for rec in records:
        if rec["kind"] == "baseline":
            baselines[rec["prompt_id"]].append(rec)
        else:
            speculatives[(rec["prompt_id"], rec["k"])].append(rec)

    out = {"meta": meta}

    # ---- exactness: speculative output must equal baseline output ----
    checks, mismatches, divergences = 0, [], []
    for (prompt_id, k), recs in speculatives.items():
        base_texts = {b["text"] for b in baselines.get(prompt_id, [])}
        if not base_texts:
            continue
        for rec in recs:
            checks += 1
            if rec["text"] not in base_texts:
                mismatches.append({"prompt_id": prompt_id, "k": k, "repeat": rec["repeat"]})
                if rec.get("divergence"):
                    divergences.append({"prompt_id": prompt_id, "k": k, **rec["divergence"]})
    out["exactness"] = {
        "comparisons": checks,
        "mismatches": len(mismatches),
        "detail": mismatches[:10],
        # where and by how much each mismatch split from the baseline (run_experiments.py)
        "divergences": divergences,
    }

    # ---- per-K aggregates across prompts and repeats ----
    per_k = {}
    for k in meta["k_values"]:
        speedups, alphas, cs, calls_ratio, predicted, verify_ratio = [], [], [], [], [], []
        for prompt_id in meta["prompt_ids"]:
            base = baselines.get(prompt_id, [])
            spec = speculatives.get((prompt_id, k), [])
            if not base or not spec:
                continue
            base_time = statistics.mean(b["total_time_ms"] for b in base)
            base_calls = statistics.mean(b["target_calls"] for b in base)
            base_pass_ms = base_time / base_calls
            for rec in spec:
                speedups.append(base_time / rec["total_time_ms"])
                calls_ratio.append(base_calls / rec["target_calls"] if rec["target_calls"] else None)
                alpha = alpha_mle(rec["rounds"])
                alphas.append(alpha)
                cs.append(rec.get("c_hat"))
                predicted.append(predicted_speedup(alpha, k, rec.get("c_hat")))
                # one verification pass (K+1 tokens) against one plain decoding pass (1 token)
                if rec.get("target_time_ms") is not None and rec["target_calls"]:
                    verify_ratio.append((rec["target_time_ms"] / rec["target_calls"]) / base_pass_ms)

        s_mean, s_sd = mean_sd(speedups)
        a_mean, a_sd = mean_sd(alphas)
        c_mean, c_sd = mean_sd(cs)
        r_mean, _ = mean_sd([c for c in calls_ratio if c is not None])
        p_mean, _ = mean_sd(predicted)
        v_mean, v_sd = mean_sd(verify_ratio)
        per_k[k] = {
            "verify_cost_ratio_mean": v_mean,
            "verify_cost_ratio_sd": v_sd,
            "n": len(speedups),
            "speedup_mean": s_mean,
            "speedup_sd": s_sd,
            "call_reduction_mean": r_mean,
            "alpha_mean": a_mean,
            "alpha_sd": a_sd,
            "c_mean": c_mean,
            "c_sd": c_sd,
            "predicted_speedup_mean": p_mean,
        }
    out["per_k"] = per_k

    # ---- acceptance rate by prompt genre, at the default K ----
    default_k = 4 if 4 in meta["k_values"] else meta["k_values"][0]
    by_prompt = {}
    for prompt_id in meta["prompt_ids"]:
        recs = speculatives.get((prompt_id, default_k), [])
        a_mean, a_sd = mean_sd([alpha_mle(r["rounds"]) for r in recs])
        by_prompt[prompt_id] = {"alpha_mean": a_mean, "alpha_sd": a_sd, "n": len(recs)}
    out["alpha_by_prompt"] = {"k": default_k, "prompts": by_prompt}

    # ---- per-position acceptance, pooled over every run at the default K ----
    pooled = []
    for prompt_id in meta["prompt_ids"]:
        for rec in speculatives.get((prompt_id, default_k), []):
            pooled.extend(rec["rounds"])
    positions = per_position_acceptance(pooled, default_k)
    out["per_position"] = {
        "k": default_k,
        "rounds_pooled": len(pooled),
        "positions": positions,
        "homogeneity": homogeneity_test(positions),
    }

    # ---- best K by measured speedup ----
    ranked = [(k, v["speedup_mean"]) for k, v in per_k.items() if v["speedup_mean"] is not None]
    out["best_k"] = max(ranked, key=lambda kv: kv[1])[0] if ranked else None
    return out


def render(summary):
    meta = summary["meta"]
    lines = []
    lines.append(f"Device      : {meta['device']} ({meta['dtype']})")
    lines.append(f"Draft/target: {meta['draft_model']} -> {meta['target_model']}")
    lines.append(f"Protocol    : {meta['max_new_tokens']} new tokens, "
                 f"{meta['repeats']} repeats, {len(meta['prompt_ids'])} prompts")
    lines.append("")

    ex = summary["exactness"]
    verdict = "byte-identical" if ex["mismatches"] == 0 else f"{ex['mismatches']} mismatched"
    lines.append(f"Exactness   : {verdict} over {ex['comparisons']} baseline/speculative comparisons")
    for d in {(d["prompt_id"], d.get("baseline_token"), d.get("speculative_token"),
               round(d.get("gap_in_fp16_ulps") or -1, 2)) for d in ex.get("divergences", [])}:
        lines.append(f"  {d[0]}: baseline {d[1]!r} vs speculative {d[2]!r}, "
                     f"score gap {d[3]} fp16 ULP" if d[3] >= 0 else f"  {d[0]}: unexplained")
    lines.append("")

    lines.append("Speedup and acceptance by speculation length K")
    lines.append(f"{'K':>3} {'speedup':>16} {'calls saved':>12} {'alpha (MLE)':>14} {'c':>14} {'predicted':>10} {'verify/1-tok pass':>18}")
    for k, v in sorted(summary["per_k"].items()):
        if v["speedup_mean"] is None:
            continue
        lines.append(
            f"{k:>3} "
            f"{v['speedup_mean']:>7.2f}x +/-{v['speedup_sd']:<5.2f} "
            f"{v['call_reduction_mean']:>10.2f}x "
            f"{v['alpha_mean']:>7.3f} +/-{v['alpha_sd']:<4.3f} "
            f"{v['c_mean']:>7.3f} +/-{v['c_sd']:<4.3f} "
            f"{v['predicted_speedup_mean']:>8.2f}x "
            + (f"{v['verify_cost_ratio_mean']:>11.2f}x" if v.get("verify_cost_ratio_mean") is not None else f"{'n/a':>12}")
        )
    lines.append(f"\nBest measured K: {summary['best_k']}")
    lines.append("")

    ap = summary["alpha_by_prompt"]
    lines.append(f"Acceptance rate by prompt genre (K={ap['k']})")
    for pid, v in ap["prompts"].items():
        if v["alpha_mean"] is None:
            continue
        lines.append(f"  {pid:<14} alpha = {v['alpha_mean']:.3f} +/- {v['alpha_sd']:.3f}  (n={v['n']})")
    lines.append("")

    pp = summary["per_position"]
    lines.append(f"Acceptance by position within a round (K={pp['k']}, {pp['rounds_pooled']} rounds pooled)")
    lines.append("  Conditional rates P(accept | reached), with 95% Wilson intervals. The i.i.d.")
    lines.append("  model predicts one shared rate; the chi-square test asks whether the")
    lines.append("  positions differ by more than sampling noise. It tests homogeneity across")
    lines.append("  positions, not independence between acceptance events.")
    for p in pp["positions"]:
        if p["rate"] is None:
            lines.append(f"  position {p['position']}: never reached")
        else:
            lo, hi = p["ci95"]
            lines.append(f"  position {p['position']}: {p['rate']:.3f}  [{lo:.3f}, {hi:.3f}]  "
                         f"({p['accepted']}/{p['reached']} rounds)")
    h = pp.get("homogeneity")
    if h:
        caveat = "  (some expected counts < 5: treat p as approximate)" if h["small_expected_counts"] else ""
        lines.append(f"  homogeneity: chi2 = {h['chi2']:.2f}, df = {h['df']}, p = {h['p_value']:.3g}{caveat}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", default=str(RESULTS_DIR / "records.json"))
    parser.add_argument("--out", default=str(RESULTS_DIR / "summary.json"))
    args = parser.parse_args()

    path = Path(args.records)
    if not path.exists():
        raise SystemExit(f"no records at {path}; run experiments/run_experiments.py first")

    summary = analyze(json.loads(path.read_text()))
    Path(args.out).write_text(json.dumps(summary, indent=2))

    report = render(summary)
    print(report)
    Path(args.out).with_suffix(".txt").write_text(report)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
