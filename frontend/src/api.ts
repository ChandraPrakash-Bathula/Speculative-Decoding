export interface Round {
  proposed: number;
  accepted: number;
  /** the small model's actual guesses this round, in order (newer servers only) */
  draft_tokens?: string[];
  /** the token the big model chose itself: a correction, or a bonus if all guesses were kept */
  target_token?: string;
}

/** [ms since generation started, text that appeared then] */
export type TimelineEntry = [number, string];

/** the backend's marker for "the model ended its answer here" */
export const END_TOKEN = "[end]";

export interface BaselineResult {
  mode: "baseline";
  text: string;
  total_time_ms: number;
  target_calls: number;
  tokens_generated: number;
  rounds: [];
  timeline?: TimelineEntry[];
}

export interface SpeculativeResult {
  mode: "speculative";
  text: string;
  total_time_ms: number;
  target_calls: number;
  tokens_generated: number;
  rounds: Round[];
  round_texts?: string[];
  timeline?: TimelineEntry[];
  gamma: number;
  /**
   * maximum-likelihood per-token acceptance rate: accepted / (accepted + rounds
   * that hit a rejection). Drafts after a rejection are never evaluated, so they
   * do not count as failures.
   */
  alpha_hat: number | null;
  /** share of drafted tokens kept, accepted / proposed; lower than alpha_hat */
  acceptance_fraction: number | null;
  /** mean wall time of one verification pass (target + loop overhead) */
  verify_pass_ms: number | null;

  /** measured (draft cost per token) / (target cost per forward pass) */
  c_hat: number | null;
  /** the 2023 speedup formula evaluated at this run's own alpha_hat and c_hat */
  predicted_speedup: number | null;
  draft_time_ms: number;
  target_time_ms: number;
}

export interface HealthResponse {
  status: "ok" | "loading";
  device: string;
  draft_model: string;
  target_model: string;
}

export interface VerifyCostPoint {
  /** tokens scored in the single target pass (K + 1) */
  tokens: number;
  /** median wall time of that pass */
  ms: number;
  all_ms: number[];
  /** ms divided by the 1-token pass */
  relative: number;
}

export interface VerifyCostResult {
  prefix_len: number;
  device: string;
  dtype: string;
  points: VerifyCostPoint[];
}

export interface Outcome {
  token: string;
  /** target probability */
  p: number;
  /** draft probability */
  q: number;
}

export interface DistributionsResult {
  outcomes: Outcome[];
  /** exact expected acceptance at this position, sum_x min(p, q) */
  alpha: number;
  draft_model: string;
  target_model: string;
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} failed: ${res.status} ${await res.text()}`);
  return res.json();
}

/** Time one target pass over 1, 2, 3, 5, 9, 17, 33 tokens on top of the prompt. */
export function measureVerifyCost(prompt: string) {
  return postJson<VerifyCostResult>("/bench/verify_cost", { prompt });
}

/** The real next-token distributions p (target) and q (draft) after the prompt. */
export function getDistributions(prompt: string) {
  return postJson<DistributionsResult>("/distributions", { prompt });
}

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch("/health");
  if (!res.ok) throw new Error(`/health returned ${res.status}`);
  return res.json();
}

async function generate<T>(body: Record<string, unknown>): Promise<T> {
  const res = await fetch("/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`/generate failed: ${res.status} ${await res.text()}`);
  }
  return res.json();
}

export function runBaseline(prompt: string, maxNewTokens: number) {
  return generate<BaselineResult>({
    prompt,
    K: 1,
    mode: "baseline",
    max_new_tokens: maxNewTokens,
  });
}

export function runSpeculative(prompt: string, K: number, maxNewTokens: number) {
  return generate<SpeculativeResult>({
    prompt,
    K,
    mode: "speculative",
    max_new_tokens: maxNewTokens,
  });
}

/* ---------- live streaming ---------- */

export type StreamEvent =
  | { type: "start"; mode: string; K: number; max_new_tokens: number }
  | { type: "tokens"; text: string; count: number; t_ms?: number }
  | ({ type: "round" } & Round)
  | { type: "error"; message: string }
  | ({ type: "done" } & SpeculativeResult);

/**
 * Streams a generation over server-sent events.
 *
 * Uses fetch + ReadableStream rather than EventSource because the request is a
 * POST with a JSON body, which EventSource cannot send.
 */
export async function streamGenerate(
  body: { prompt: string; K: number; mode: "baseline" | "speculative"; max_new_tokens: number },
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/generate/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`/generate/stream failed: ${res.status} ${await res.text()}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE frames are separated by a blank line
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const line = frame.split("\n").find((l) => l.startsWith("data: "));
      if (!line) continue;
      try {
        onEvent(JSON.parse(line.slice(6)) as StreamEvent);
      } catch {
        // a partial or malformed frame is skipped rather than killing the stream
      }
    }
  }
}

/* ---------- derived metrics computed from measured rounds ---------- */

/**
 * Per-position acceptance rate within a speculation round.
 *
 * A round logged as {proposed: 4, accepted: 3} means draft positions 1..3 were
 * accepted and position 4 was rejected; positions beyond the rejection are
 * never evaluated, so they are excluded from that position's denominator
 * rather than counted as rejections. This is what makes the curve a real
 * conditional acceptance rate P(accept position i | reached position i), and
 * it is the direct empirical test of the i.i.d. alpha assumption the 2023
 * speedup formula makes.
 */
export function perPositionAcceptance(rounds: Round[], gamma: number) {
  const reached = new Array(gamma).fill(0);
  const accepted = new Array(gamma).fill(0);

  for (const round of rounds) {
    for (let i = 0; i < Math.min(round.proposed, gamma); i++) {
      reached[i] += 1;
      if (i < round.accepted) accepted[i] += 1;
      else break; // positions after the first rejection were never evaluated
    }
  }

  return reached.map((n, i) => {
    const ci = n > 0 ? wilsonInterval(accepted[i], n) : null;
    return {
      position: i + 1,
      reached: n,
      accepted: accepted[i],
      rate: n > 0 ? accepted[i] / n : null,
      lo: ci ? ci[0] : null,
      hi: ci ? ci[1] : null,
    };
  });
}

/**
 * 95% Wilson score interval for a binomial proportion. Unlike the textbook
 * p +/- 1.96 sqrt(p(1-p)/n), it stays inside [0, 1] and does not collapse to
 * zero width when every trial succeeds, which matters here: position 1 often
 * reads 100% on a few dozen rounds, and that is not certainty.
 */
export function wilsonInterval(successes: number, n: number, z = 1.96): [number, number] {
  const p = successes / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

/**
 * Pearson chi-square test that every position shares one acceptance rate.
 *
 * Null hypothesis: P(accept | reached) is the same at every position, which is
 * what the i.i.d. model predicts. A small p-value says the positions differ
 * by more than sampling noise; a large one says this run cannot tell them
 * apart. Neither says WHY they differ (see the theory page): this tests
 * homogeneity across positions, not independence between acceptance events.
 */
export function positionHomogeneityTest(positions: { reached: number; accepted: number }[]) {
  const rows = positions.filter((p) => p.reached > 0);
  const n = rows.reduce((s, r) => s + r.reached, 0);
  const a = rows.reduce((s, r) => s + r.accepted, 0);
  if (rows.length < 2 || a === 0 || a === n) return null;
  const pooled = a / n;
  let chi2 = 0;
  for (const r of rows) {
    const expA = r.reached * pooled;
    const expR = r.reached * (1 - pooled);
    chi2 += (r.accepted - expA) ** 2 / expA + (r.reached - r.accepted - expR) ** 2 / expR;
  }
  const df = rows.length - 1;
  // expected counts under 5 make the chi-square approximation unreliable
  const smallCells = rows.some((r) => r.reached * Math.min(pooled, 1 - pooled) < 5);
  return { chi2, df, pValue: chiSquareSurvival(chi2, df), smallCells };
}

/** P(X > x) for X ~ chi-square(df), via the regularized upper incomplete gamma. */
export function chiSquareSurvival(x: number, df: number): number {
  return 1 - regularizedLowerGamma(df / 2, x / 2);
}

function regularizedLowerGamma(s: number, x: number): number {
  if (x <= 0) return 0;
  const lnPrefix = s * Math.log(x) - x - logGamma(s);
  if (x < s + 1) {
    // series expansion
    let term = 1 / s;
    let sum = term;
    for (let k = 1; k < 500; k++) {
      term *= x / (s + k);
      sum += term;
      if (term < sum * 1e-14) break;
    }
    return Math.exp(lnPrefix) * sum;
  }
  // continued fraction for the upper tail (Lentz)
  let b = x + 1 - s;
  let c = 1e300;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 500; i++) {
    const an = -i * (i - s);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 1e-14) break;
  }
  return 1 - Math.exp(lnPrefix) * h;
}

function logGamma(z: number): number {
  // Lanczos approximation, g = 7
  const g = 7;
  const coef = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = coef[0];
  for (let i = 1; i < g + 2; i++) x += coef[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

/**
 * Distribution of "how many drafted tokens were accepted" per round, compared
 * against the geometric distribution the theory assumes with the same alpha.
 */
export function acceptedLengthDistribution(rounds: Round[], gamma: number, alpha: number) {
  const scored = rounds.filter((r) => r.proposed > 0);
  const counts = new Array(gamma + 1).fill(0);
  for (const round of scored) counts[Math.min(round.accepted, gamma)] += 1;

  const total = scored.length || 1;
  return counts.map((count, n) => {
    // P(exactly n accepted) = alpha^n * (1-alpha) for n < gamma; alpha^gamma for n = gamma
    const theoretical = n === gamma ? Math.pow(alpha, gamma) : Math.pow(alpha, n) * (1 - alpha);
    return {
      accepted: n,
      empirical: count / total,
      theoretical,
      count,
    };
  });
}

/** The 2023 closed form, used to draw the theoretical curve across K. */
export function theoreticalSpeedup(alpha: number, gamma: number, c: number): number {
  if (alpha > 0.999999) return (gamma + 1) / (gamma * c + 1);
  return (1 - Math.pow(alpha, gamma + 1)) / ((1 - alpha) * (gamma * c + 1));
}
