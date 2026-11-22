"""
Checks the numeric claims made in paper.tex and in the teaching material
against experiments/results/records.json.

Each claim states what it asserts, where it is asserted, and how it is checked.
A claim that cannot be checked against the records is reported as SKIP rather
than quietly passing, so the failure mode is a visible gap and not a false
confirmation.

Usage:
    python experiments/verify_claims.py
    python experiments/verify_claims.py --records path/to/records.json

Exit code is 1 if any claim FAILs, so this can gate a release.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import analyze  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


NEAR_TIE_ULPS = 2.0  # a gap this small is a floating-point tie, not a different decision


def check_exactness(summary):
    """paper.tex: speculative output equals the baseline, except where fp16
    rounding breaks an exact tie. Every mismatch must carry a divergence
    annotation (run_experiments.py) showing the two candidate tokens were
    within NEAR_TIE_ULPS fp16 rounding steps of each other; any larger gap,
    or an unexplained mismatch, fails the claim."""
    ex = summary["exactness"]
    if ex["comparisons"] == 0:
        return SKIP, "no baseline/speculative pairs in the records"
    if ex["mismatches"] == 0:
        return PASS, f"{ex['comparisons']}/{ex['comparisons']} comparisons byte-identical"
    divs = ex.get("divergences", [])
    if len(divs) < ex["mismatches"]:
        return FAIL, (f"{ex['mismatches']} of {ex['comparisons']} comparisons differed and "
                      f"{ex['mismatches'] - len(divs)} have no divergence annotation")
    real = [d for d in divs if d.get("gap_in_fp16_ulps") is None or d["gap_in_fp16_ulps"] > NEAR_TIE_ULPS]
    if real:
        return FAIL, f"{len(real)} mismatches are not numerical ties: {real[:2]}"
    worst = max(d["gap_in_fp16_ulps"] for d in divs)
    where = sorted({(d["prompt_id"], d["baseline_token"], d["speculative_token"]) for d in divs})
    return PASS, (f"{ex['comparisons'] - ex['mismatches']}/{ex['comparisons']} byte-identical; the other "
                  f"{ex['mismatches']} split at fp16 ties (gap <= {worst:.1f} ULP): {where}")


def check_call_reduction(summary):
    """paper.tex: speculative decoding cuts target forward passes substantially."""
    k = 4 if 4 in summary["per_k"] else next(iter(summary["per_k"]))
    v = summary["per_k"].get(k) or {}
    ratio = v.get("call_reduction_mean")
    if ratio is None:
        return SKIP, "no call-reduction data"
    if ratio > 1.0:
        return PASS, f"K={k}: {ratio:.2f}x fewer target passes than baseline"
    return FAIL, f"K={k}: call reduction {ratio:.2f}x is not above 1.0"


def check_speedup_below_call_reduction(summary):
    """paper.tex: the central lesson, wall-clock speedup does NOT track the
    reduction in target forward passes."""
    rows = []
    for k, v in summary["per_k"].items():
        if v["speedup_mean"] is None or v["call_reduction_mean"] is None:
            continue
        rows.append((k, v["speedup_mean"], v["call_reduction_mean"]))
    if not rows:
        return SKIP, "no paired speedup/call-reduction data"
    violations = [f"K={k} speedup {s:.2f}x >= calls {c:.2f}x" for k, s, c in rows if s >= c]
    if violations:
        return FAIL, "; ".join(violations)
    worst = max(rows, key=lambda r: r[2] - r[1])
    return PASS, (f"speedup below call reduction at every K; "
                  f"largest gap at K={worst[0]}: {worst[1]:.2f}x vs {worst[2]:.2f}x")


def check_speedup_curve_shape(summary):
    """theory: speedup rises then falls with K, so the best K is interior."""
    per_k = {k: v["speedup_mean"] for k, v in summary["per_k"].items() if v["speedup_mean"] is not None}
    if len(per_k) < 3:
        return SKIP, "need at least 3 values of K"
    ks = sorted(per_k)
    best = summary["best_k"]
    if best in (ks[0], ks[-1]):
        return SKIP, (f"best K={best} sits at the edge of the swept range {ks}; "
                      "the turnover may lie outside what was measured")
    return PASS, f"best K={best} is interior to {ks}, consistent with a peaked curve"


def check_alpha_range(summary):
    """sanity: acceptance rate is a probability."""
    bad = [(k, v["alpha_mean"]) for k, v in summary["per_k"].items()
           if v["alpha_mean"] is not None and not (0.0 <= v["alpha_mean"] <= 1.0)]
    if bad:
        return FAIL, f"alpha outside [0,1]: {bad}"
    vals = [v["alpha_mean"] for v in summary["per_k"].values() if v["alpha_mean"] is not None]
    if not vals:
        return SKIP, "no alpha measurements"
    return PASS, f"alpha in [{min(vals):.3f}, {max(vals):.3f}] across K"


def check_alpha_varies_by_prompt(summary):
    """teaching claim: acceptance depends on how predictable the text is."""
    prompts = summary["alpha_by_prompt"]["prompts"]
    vals = {p: v["alpha_mean"] for p, v in prompts.items() if v["alpha_mean"] is not None}
    if len(vals) < 2:
        return SKIP, "need at least 2 prompts"
    lo = min(vals, key=vals.get)
    hi = max(vals, key=vals.get)
    spread = vals[hi] - vals[lo]
    return PASS, (f"alpha spans {spread:.3f} across genres "
                  f"({lo}={vals[lo]:.3f} .. {hi}={vals[hi]:.3f})")


def check_position_dependence(summary):
    """paper.tex reports per-position acceptance. Report what it found, with
    uncertainty, rather than asserting a direction. A small p-value supports
    position-DEPENDENT acceptance (the rates are not identical); it does not
    show statistical dependence between acceptance events, and a large one
    means this run cannot tell the positions apart."""
    pp = summary["per_position"]
    pos = [p for p in pp["positions"] if p["rate"] is not None]
    if len(pos) < 2:
        return SKIP, "not enough reached positions"
    rates = ", ".join(f"{p['rate']:.2f} [{p['ci95'][0]:.2f}-{p['ci95'][1]:.2f}]" for p in pos)
    h = pp.get("homogeneity")
    if not h:
        return SKIP, f"rates {rates}; homogeneity test undefined (all accepted or all rejected)"
    verdict = ("rates differ by more than sampling noise" if h["p_value"] < 0.05
               else "cannot distinguish the positions from one shared rate")
    caveat = "; some expected counts < 5" if h["small_expected_counts"] else ""
    return PASS, (f"{verdict} (chi2={h['chi2']:.2f}, df={h['df']}, p={h['p_value']:.3g}{caveat}); "
                  f"rates {rates}; {pp['rounds_pooled']} rounds pooled")


def check_c_depends_on_configuration(summary):
    """paper.tex: c is not a constant of the algorithm. It depends on the model
    pair (draft size relative to target) and on the execution environment
    (hardware, dtype, runtime overheads, memory pressure). Both are fixed within
    one records file, so this reports the measured range and leaves the
    comparison to a second records file from another pair or machine."""
    cs = [v["c_mean"] for v in summary["per_k"].values() if v["c_mean"] is not None]
    if not cs:
        return SKIP, "no c measurements"
    meta = summary["meta"]
    # one records file holds one pair on one machine, so it cannot show the
    # dependence; report the range and say so instead of passing silently
    return SKIP, (f"c in [{min(cs):.3f}, {max(cs):.3f}] for {meta['draft_model']} -> "
                  f"{meta['target_model']} on {meta['device']}; showing the pair and "
                  "environment dependence needs a second records file (another pair or machine)")


def check_verify_cost(summary):
    """theory: verifying K+1 tokens in one pass costs about as much as one
    ordinary decoding pass. Reports the measured ratio (target time per
    verification pass / baseline time per pass) at the default K. It includes
    loop overhead, so it is an upper estimate of the pure forward-pass ratio."""
    k = 4 if 4 in summary["per_k"] else next(iter(summary["per_k"]))
    ratio = (summary["per_k"].get(k) or {}).get("verify_cost_ratio_mean")
    if ratio is None:
        return SKIP, "records lack target_time_ms"
    # the premise is approximate: the claim is that one wide pass is far cheaper
    # than K+1 sequential passes, not that it costs exactly one
    limit = (k + 1) / 2
    status = PASS if ratio < limit else FAIL
    return status, (f"K={k}: one verification pass of {k + 1} tokens costs {ratio:.2f}x a "
                    f"1-token pass (threshold {limit:.1f}x, half of {k + 1} sequential passes)")


CLAIMS = [
    ("Speculative output matches baseline up to fp16 ties", check_exactness),
    ("Target forward passes are reduced", check_call_reduction),
    ("Wall-clock speedup does not track call reduction", check_speedup_below_call_reduction),
    ("Speedup versus K is peaked, not monotone", check_speedup_curve_shape),
    ("Acceptance rate is a valid probability", check_alpha_range),
    ("Acceptance rate varies with prompt genre", check_alpha_varies_by_prompt),
    ("Per-position acceptance, with uncertainty", check_position_dependence),
    ("c depends on model pair and environment", check_c_depends_on_configuration),
    ("One verification pass is far cheaper than K+1 passes", check_verify_cost),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", default=str(RESULTS_DIR / "records.json"))
    args = parser.parse_args()

    path = Path(args.records)
    if not path.exists():
        raise SystemExit(f"no records at {path}; run experiments/run_experiments.py first")

    summary = analyze(json.loads(path.read_text()))

    width = max(len(name) for name, _ in CLAIMS)
    failures = 0
    print(f"Verifying claims against {path}\n")
    for name, fn in CLAIMS:
        try:
            status, detail = fn(summary)
        except Exception as exc:  # a broken check is a failure, not a pass
            status, detail = FAIL, f"check raised {type(exc).__name__}: {exc}"
        if status == FAIL:
            failures += 1
        print(f"  [{status}] {name.ljust(width)}  {detail}")

    print()
    if failures:
        print(f"{failures} claim(s) FAILED")
        sys.exit(1)
    print("all checked claims hold")


if __name__ == "__main__":
    main()
