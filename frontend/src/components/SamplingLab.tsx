import { useMemo, useState } from "react";
import { chiSquareSurvival, getDistributions, type Outcome } from "../api";
import { SERIES } from "../theme";
import { Tex } from "./Tex";
import { ChartFrame } from "./charts/ChartFrame";
import { GroupedBarChart } from "./charts/GroupedBarChart";
import { formatNumber } from "./charts/chartUtils";

/**
 * A hands-on check of the distributional guarantee, which the greedy
 * playground cannot show: under sampling, speculative decoding must emit
 * tokens distributed exactly as the target's p, whatever the draft's q is.
 *
 * Every trial runs one speculation step for real: draw x ~ q, accept with
 * probability min(1, p(x)/q(x)), otherwise draw from the residual
 * max(0, p - q) / Z. A deliberately flawed variant resamples from p itself on
 * rejection, which looks reasonable and is biased; seeing it fail is what
 * makes the residual step memorable.
 */

interface Preset {
  name: string;
  note: string;
  outcomes: Outcome[];
}

const TOY_PRESETS: Preset[] = [
  {
    name: "Overconfident draft",
    note: "The draft piles mass on the target's favourite token.",
    outcomes: [
      { token: "the", p: 0.35, q: 0.7 },
      { token: "a", p: 0.25, q: 0.1 },
      { token: "an", p: 0.2, q: 0.1 },
      { token: "this", p: 0.12, q: 0.05 },
      { token: "that", p: 0.08, q: 0.05 },
    ],
  },
  {
    name: "Disagreeing draft",
    note: "The draft prefers a token the target finds unlikely.",
    outcomes: [
      { token: "cat", p: 0.1, q: 0.5 },
      { token: "dog", p: 0.5, q: 0.1 },
      { token: "fox", p: 0.2, q: 0.2 },
      { token: "owl", p: 0.15, q: 0.1 },
      { token: "elk", p: 0.05, q: 0.1 },
    ],
  },
];

const TRIAL_OPTIONS = [2_000, 20_000, 200_000];

function cumulative(probs: number[]): number[] {
  const out: number[] = [];
  let acc = 0;
  for (const v of probs) {
    acc += v;
    out.push(acc);
  }
  return out;
}

function draw(cdf: number[]): number {
  const u = Math.random() * cdf[cdf.length - 1];
  for (let i = 0; i < cdf.length; i++) if (u < cdf[i]) return i;
  return cdf.length - 1;
}

interface RunResult {
  trials: number;
  correct: number[];
  flawed: number[];
  accepted: number;
}

function runTrials(outcomes: Outcome[], trials: number): RunResult {
  const p = outcomes.map((o) => o.p);
  const q = outcomes.map((o) => o.q);
  const qCdf = cumulative(q);
  const pCdf = cumulative(p);
  const residualCdf = cumulative(p.map((pi, i) => Math.max(0, pi - q[i])));
  const hasResidual = residualCdf[residualCdf.length - 1] > 0;

  const correct = new Array(outcomes.length).fill(0);
  const flawed = new Array(outcomes.length).fill(0);
  let accepted = 0;
  for (let t = 0; t < trials; t++) {
    const x = draw(qCdf);
    const accept = Math.random() < Math.min(1, p[x] / q[x]);
    if (accept) {
      accepted += 1;
      correct[x] += 1;
      flawed[x] += 1;
    } else {
      correct[hasResidual ? draw(residualCdf) : x] += 1;
      flawed[draw(pCdf)] += 1;
    }
  }
  return { trials, correct, flawed, accepted };
}

/** Total variation distance between counts/trials and p. */
function tvDistance(counts: number[], trials: number, p: number[]): number {
  return 0.5 * counts.reduce((s, c, i) => s + Math.abs(c / trials - p[i]), 0);
}

/**
 * TV distance expected from sampling noise alone if the sampler is exact:
 * each |p_hat - p| is roughly |Normal(0, sqrt(p(1-p)/N))|, whose mean is
 * sigma * sqrt(2/pi), so E[TV] is about sum_i sqrt(p_i(1-p_i)/N) / sqrt(2 pi).
 */
function noiseFloor(p: number[], trials: number): number {
  return p.reduce((s, pi) => s + Math.sqrt((pi * (1 - pi)) / trials), 0) / Math.sqrt(2 * Math.PI);
}

/** Pearson goodness-of-fit p-value of counts against p. */
function goodnessOfFit(counts: number[], trials: number, p: number[]) {
  let chi2 = 0;
  let cells = 0;
  counts.forEach((c, i) => {
    const expected = trials * p[i];
    if (expected > 0) {
      chi2 += (c - expected) ** 2 / expected;
      cells += 1;
    }
  });
  return cells > 1 ? chiSquareSurvival(chi2, cells - 1) : null;
}

function showToken(token: string): string {
  // make leading spaces and newlines visible in axis labels
  return token.replace(/\n/g, "↵").replace(/^ /, "␣");
}

function formatP(v: number | null): string {
  if (v === null) return "–";
  return v < 0.001 ? "< 0.001" : v.toFixed(3);
}

export function SamplingLab() {
  const [presetIdx, setPresetIdx] = useState(0);
  const [realPreset, setRealPreset] = useState<Preset | null>(null);
  const [realPrompt, setRealPrompt] = useState("Write one word that describes the ocean.");
  const [realAlpha, setRealAlpha] = useState<number | null>(null);
  const [trials, setTrials] = useState(TRIAL_OPTIONS[1]);
  const [result, setResult] = useState<RunResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const usingReal = presetIdx === TOY_PRESETS.length;
  const preset = usingReal ? realPreset : TOY_PRESETS[presetIdx];
  const outcomes = preset?.outcomes ?? [];
  const p = outcomes.map((o) => o.p);
  const alpha = outcomes.reduce((s, o) => s + Math.min(o.p, o.q), 0);

  function choose(idx: number) {
    setPresetIdx(idx);
    setResult(null);
  }

  async function loadReal() {
    setLoading(true);
    setError(null);
    try {
      const d = await getDistributions(realPrompt);
      setRealPreset({
        name: "Real Qwen distributions",
        note: `First reply token after the prompt: p from ${d.target_model}, q from ${d.draft_model}, at temperature 1. Tokens outside both models' top 8 are pooled into "(other)".`,
        outcomes: d.outcomes,
      });
      setRealAlpha(d.alpha);
      setPresetIdx(TOY_PRESETS.length);
      setResult(null);
    } catch (e) {
      setError(
        `Could not reach the backend (${e instanceof Error ? e.message : String(e)}). The toy presets work offline.`,
      );
    } finally {
      setLoading(false);
    }
  }

  const stats = useMemo(() => {
    if (!result) return null;
    return {
      correctTv: tvDistance(result.correct, result.trials, p),
      flawedTv: tvDistance(result.flawed, result.trials, p),
      floor: noiseFloor(p, result.trials),
      correctFit: goodnessOfFit(result.correct, result.trials, p),
      flawedFit: goodnessOfFit(result.flawed, result.trials, p),
      acceptRate: result.accepted / result.trials,
    };
    // p is derived from outcomes, which only change together with result
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result]);

  const chartData = result
    ? outcomes.map((o, i) => ({
        label: showToken(o.token),
        values: [o.p, result.correct[i] / result.trials, result.flawed[i] / result.trials],
      }))
    : [];

  return (
    <div className="sampling-lab panel">
      <h3>Try it: does speculative sampling really reproduce p?</h3>
      <p className="panel-note">
        Each trial is one speculation step: draft <Tex>{"x \\sim q"}</Tex>, accept with probability{" "}
        <Tex>{"\\min(1, p(x)/q(x))"}</Tex>, otherwise draw from the residual. The flawed variant
        differs in one place: on rejection it draws from <Tex>{"p"}</Tex> instead of the residual.
        Runs entirely in your browser; no models needed unless you load real distributions.
      </p>

      <div className="preset-row" role="group" aria-label="Distributions">
        {TOY_PRESETS.map((pr, i) => (
          <button
            key={pr.name}
            className={presetIdx === i ? "chip chip-active" : "chip"}
            aria-pressed={presetIdx === i}
            onClick={() => choose(i)}
          >
            {pr.name}
          </button>
        ))}
        {realPreset && (
          <button
            className={usingReal ? "chip chip-active" : "chip"}
            aria-pressed={usingReal}
            onClick={() => choose(TOY_PRESETS.length)}
          >
            Real Qwen distributions
          </button>
        )}
      </div>

      <div className="sampling-real">
        <label className="field">
          <span className="field-label">Or load the real p and q after a prompt</span>
          <input type="text" value={realPrompt} onChange={(e) => setRealPrompt(e.target.value)} />
        </label>
        <button className="btn btn-ghost btn-small" onClick={loadReal} disabled={loading}>
          {loading ? "loading…" : "Load from models"}
        </button>
      </div>
      {error && <p className="error-banner">{error}</p>}

      {preset && (
        <>
          <p className="panel-note">{preset.note}</p>
          <table className="data-table">
            <caption>
              The two distributions. Expected acceptance{" "}
              <Tex>{`\\alpha = \\sum_x \\min(p, q) = ${alpha.toFixed(3)}`}</Tex>
              {usingReal && realAlpha !== null && <> (over the full vocabulary: {realAlpha.toFixed(3)})</>}
            </caption>
            <thead>
              <tr>
                <th scope="col">Token</th>
                <th scope="col">Target p</th>
                <th scope="col">Draft q</th>
                <th scope="col">Residual max(0, p − q)</th>
              </tr>
            </thead>
            <tbody>
              {outcomes.map((o) => (
                <tr key={o.token}>
                  <td>
                    <code>{showToken(o.token)}</code>
                  </td>
                  <td>{o.p.toFixed(3)}</td>
                  <td>{o.q.toFixed(3)}</td>
                  <td>{Math.max(0, o.p - o.q).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <div className="button-row">
            <label className="field field-inline">
              <span className="field-label">Trials</span>
              <select value={trials} onChange={(e) => setTrials(Number(e.target.value))}>
                {TRIAL_OPTIONS.map((n) => (
                  <option key={n} value={n}>
                    {n.toLocaleString()}
                  </option>
                ))}
              </select>
            </label>
            <button className="btn btn-primary" onClick={() => setResult(runTrials(outcomes, trials))}>
              Run {trials.toLocaleString()} trials
            </button>
          </div>
        </>
      )}

      {result && stats && (
        <>
          <ChartFrame
            title="Emitted-token frequencies against the target p"
            subtitle={`${result.trials.toLocaleString()} trials. The correct sampler should sit on p up to sampling noise; the flawed one drifts toward the draft's favourites.`}
            legend={[
              { label: "Target p (exact)", color: SERIES.predicted },
              { label: "Speculative sampling", color: SERIES.measured },
              { label: "Flawed: resample from p", color: SERIES.third },
            ]}
          >
            <GroupedBarChart
              data={chartData}
              seriesLabels={["Target p", "Speculative sampling", "Flawed variant"]}
              colors={[SERIES.predicted, SERIES.measured, SERIES.third]}
              xLabel="token"
              yLabel="probability"
              format={(v) => `${(v * 100).toFixed(1)}%`}
            />
          </ChartFrame>

          <table className="data-table">
            <caption>How far each sampler is from p</caption>
            <thead>
              <tr>
                <th scope="col">Sampler</th>
                <th scope="col">TV distance to p</th>
                <th scope="col">Noise floor at this N</th>
                <th scope="col">Goodness-of-fit p-value</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Speculative sampling</td>
                <td>{formatNumber(stats.correctTv, 4)}</td>
                <td>{formatNumber(stats.floor, 4)}</td>
                <td>{formatP(stats.correctFit)}</td>
              </tr>
              <tr>
                <td>Flawed: resample from p</td>
                <td>{formatNumber(stats.flawedTv, 4)}</td>
                <td>{formatNumber(stats.floor, 4)}</td>
                <td>{formatP(stats.flawedFit)}</td>
              </tr>
            </tbody>
          </table>
          <p className="panel-note">
            Measured acceptance rate {(stats.acceptRate * 100).toFixed(1)}% against the predicted{" "}
            {(alpha * 100).toFixed(1)}%. Read the p-values as a test, not a score: for the exact
            sampler they should look like a uniform draw (about 1 run in 20 falls under 0.05 by
            chance), while the flawed sampler's p-value collapses toward zero as you raise the
            number of trials, because its error is a real bias rather than noise. Try 2,000 trials
            and then 200,000.
          </p>
        </>
      )}
    </div>
  );
}
