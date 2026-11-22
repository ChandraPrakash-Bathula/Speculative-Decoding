import { useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  measureVerifyCost,
  positionHomogeneityTest,
  runSpeculative,
  streamGenerate,
  perPositionAcceptance,
  acceptedLengthDistribution,
  theoreticalSpeedup,
  type BaselineResult,
  type SpeculativeResult,
  type Round,
  type VerifyCostResult,
} from "../api";
import gpuExamples from "../data/examples-gpu.json";
import laptopExamples from "../data/examples-laptop.json";
import { SERIES } from "../theme";
import { useServerState, deviceName } from "../hooks";
import { Tex } from "../components/Tex";
import { StatTile, StatRow } from "../components/StatTile";
import { RoundStrip, RoundLegend } from "../components/RoundStrip";
import { LiveView, type LiveChunk } from "../components/LiveView";
import { RaceReplay } from "../components/RaceReplay";
import { RoundStepper } from "../components/RoundStepper";
import { ChartFrame } from "../components/charts/ChartFrame";
import { LineChart } from "../components/charts/LineChart";
import { BarChart } from "../components/charts/BarChart";
import { GroupedBarChart } from "../components/charts/GroupedBarChart";
import { StackedBarChart } from "../components/charts/StackedBarChart";
import { formatMs, formatNumber, formatPercent } from "../components/charts/chartUtils";

/* ---------------- recorded examples ---------------- */

interface ExamplesFile {
  meta: {
    id: string;
    label: string;
    recorded_at: string;
    device: string;
    dtype: string;
    draft_model: string;
    target_model: string;
    k: number;
    max_new_tokens: number;
  };
  examples: { prompt: string; baseline: BaselineResult; speculative: SpeculativeResult }[];
}

// recorded sets, one per machine; produced by experiments/record_examples.py
const MACHINES = [gpuExamples, laptopExamples] as unknown as ExamplesFile[];

// prompt texts must match experiments/record_examples.py
const PRESETS = [
  { label: "What is a hash map?", prompt: "Explain what a hash map is and give a short example." },
  { label: "Reverse a linked list in Python", prompt: "Write a Python function that reverses a linked list." },
  { label: "Why did transformers replace RNNs?", prompt: "Summarise why transformers replaced RNNs for sequence modelling." },
];

const SWEEP_K = [1, 2, 3, 4, 6, 8];

interface ShownResult {
  source: "example" | "live";
  prompt: string;
  baseline: BaselineResult;
  spec: SpeculativeResult;
  /** for the live label: which machine produced it */
  device: string;
  /** the recorded set this came from, for examples */
  machine?: ExamplesFile["meta"];
  /** bumps on every new result so the race and stepper restart */
  key: string;
}

function exampleFor(prompt: string, machineId: string): ShownResult | null {
  const set = MACHINES.find((m) => m.meta.id === machineId) ?? MACHINES[0];
  const ex = set.examples.find((e) => e.prompt === prompt);
  if (!ex) return null;
  return {
    source: "example",
    prompt,
    baseline: ex.baseline,
    spec: ex.speculative,
    device: set.meta.device,
    machine: set.meta,
    key: `example:${set.meta.id}:${prompt}`,
  };
}

function formatDate(iso: string) {
  return new Date(iso).toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" });
}

export function Playground() {
  const server = useServerState();
  const serverReady = server.kind === "ready";

  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [k, setK] = useState(4);
  const [maxNewTokens, setMaxNewTokens] = useState(64);

  const [machineId, setMachineId] = useState(MACHINES[0].meta.id);
  const [shown, setShown] = useState<ShownResult | null>(() => exampleFor(PRESETS[0].prompt, MACHINES[0].meta.id));
  const [sweep, setSweep] = useState<Record<number, SpeculativeResult>>({});
  const [sweepBaseline, setSweepBaseline] = useState<BaselineResult | null>(null);
  const [busy, setBusy] = useState<null | string>(null);
  const [error, setError] = useState<string | null>(null);
  const [showTable, setShowTable] = useState(false);
  const [verifyCost, setVerifyCost] = useState<VerifyCostResult | null>(null);

  // live-stream state, updated as events arrive from the server
  const [liveStage, setLiveStage] = useState<null | "baseline" | "speculative">(null);
  const [baseChunks, setBaseChunks] = useState<LiveChunk[]>([]);
  const [specChunks, setSpecChunks] = useState<LiveChunk[]>([]);
  const [liveRounds, setLiveRounds] = useState<Round[]>([]);
  const [baseElapsed, setBaseElapsed] = useState(0);
  const [specElapsed, setSpecElapsed] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const runCounter = useRef(0);

  const baseline = shown?.baseline ?? null;
  const spec = shown?.spec ?? null;
  const outputsMatch = baseline && spec ? baseline.text === spec.text : null;

  function pickPreset(p: string) {
    setPrompt(p);
    if (busy) return;
    const ex = exampleFor(p, machineId);
    if (ex) setShown(ex);
  }

  function pickMachine(id: string) {
    setMachineId(id);
    // show the same question as recorded on the other machine
    const ex = exampleFor(shown?.prompt ?? prompt, id) ?? exampleFor(PRESETS[0].prompt, id);
    if (ex) setShown(ex);
  }

  function resetLive() {
    setBaseChunks([]);
    setSpecChunks([]);
    setLiveRounds([]);
    setBaseElapsed(0);
    setSpecElapsed(0);
  }

  /**
   * Streams one generation, pushing text and rounds into state as they land.
   *
   * The server emits a `tokens` event when a chunk is committed and a `round`
   * event with that round's guesses immediately after, so the pending chunk
   * is annotated once its round arrives.
   */
  async function streamOne(
    mode: "baseline" | "speculative",
    kValue: number,
    setChunks: React.Dispatch<React.SetStateAction<LiveChunk[]>>,
    setElapsed: (ms: number) => void,
  ) {
    const started = performance.now();
    const ticker = window.setInterval(() => setElapsed(performance.now() - started), 100);
    let result: SpeculativeResult | null = null;

    try {
      await streamGenerate(
        { prompt, K: kValue, mode, max_new_tokens: maxNewTokens },
        (event) => {
          if (event.type === "tokens") {
            setChunks((prev) => [...prev, { text: event.text, accepted: 0, rejected: 0 }]);
          } else if (event.type === "round") {
            const { type: _type, ...round } = event;
            setLiveRounds((prev) => [...prev, round]);
            setChunks((prev) => {
              if (prev.length === 0) return prev;
              const next = [...prev];
              const last = next[next.length - 1];
              next[next.length - 1] = {
                ...last,
                accepted: event.accepted,
                rejected: Math.max(event.proposed - event.accepted, 0),
              };
              return next;
            });
          } else if (event.type === "error") {
            setError(event.message);
          } else if (event.type === "done") {
            result = event;
            setElapsed(event.total_time_ms);
          }
        },
        abortRef.current?.signal,
      );
    } finally {
      window.clearInterval(ticker);
    }
    return result;
  }

  async function runComparison() {
    setError(null);
    resetLive();
    abortRef.current = new AbortController();
    const runPrompt = prompt;

    try {
      setBusy("Part 1 of 2: the large model is generating on its own, one token per forward pass…");
      setLiveStage("baseline");
      const b = await streamOne("baseline", 1, setBaseChunks, setBaseElapsed);

      setBusy(`Part 2 of 2: generating again, with the small model proposing ${k} tokens per round…`);
      setLiveStage("speculative");
      const s = await streamOne("speculative", k, setSpecChunks, setSpecElapsed);

      if (b && s) {
        runCounter.current += 1;
        setShown({
          source: "live",
          prompt: runPrompt,
          baseline: b as unknown as BaselineResult,
          spec: s,
          device: server.kind === "ready" ? server.health.device : "unknown",
          key: `live:${runCounter.current}`,
        });
        setSweep({});
        setSweepBaseline(null);
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      setBusy(null);
      setLiveStage(null);
    }
  }

  async function runVerifyCost() {
    setError(null);
    setBusy("Timing single forward passes of the large model over 1 to 33 tokens…");
    try {
      setVerifyCost(await measureVerifyCost(prompt));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  function stopRun() {
    abortRef.current?.abort();
    setBusy(null);
    setLiveStage(null);
  }

  async function runSweep() {
    setError(null);
    setSweep({});
    try {
      // the sweep needs a live baseline for this exact prompt and length
      let b: BaselineResult | null =
        shown && shown.source === "live" && shown.prompt === prompt ? shown.baseline : null;
      if (!b) {
        setBusy("Sweep: running the large model alone first, as the baseline…");
        resetLive();
        abortRef.current = new AbortController();
        setLiveStage("baseline");
        const streamed = await streamOne("baseline", 1, setBaseChunks, setBaseElapsed);
        setLiveStage(null);
        if (streamed) b = streamed as unknown as BaselineResult;
      }
      setSweepBaseline(b);
      // Sequential, one request per K: keeps each HTTP call short (no proxy
      // timeout on hosted Spaces) and lets points appear as they land.
      for (const kv of SWEEP_K) {
        setBusy(`Sweep: measuring K = ${kv}…`);
        const s = await runSpeculative(prompt, kv, maxNewTokens);
        setSweep((prev) => ({ ...prev, [kv]: s }));
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
      setLiveStage(null);
    }
  }

  const measuredSpeedup = baseline && spec ? baseline.total_time_ms / spec.total_time_ms : null;
  const passReduction = baseline && spec && spec.target_calls > 0 ? baseline.target_calls / spec.target_calls : null;
  // the premise behind Equation (1): scoring K+1 tokens should cost about one pass
  const verifyRatio =
    baseline && spec && spec.verify_pass_ms !== null && baseline.target_calls > 0
      ? spec.verify_pass_ms / (baseline.total_time_ms / baseline.target_calls)
      : null;

  const proposedTotal = spec ? spec.rounds.reduce((n, r) => n + r.proposed, 0) : 0;
  const acceptedTotal = spec ? spec.rounds.reduce((n, r) => n + r.accepted, 0) : 0;
  const draftShare = spec && spec.total_time_ms > 0 ? spec.draft_time_ms / spec.total_time_ms : null;

  /* ---------------- derived chart data ---------------- */

  const positionData = useMemo(() => {
    if (!spec) return [];
    return perPositionAcceptance(spec.rounds, spec.gamma).map((p) => ({
      label: `${p.position}`,
      value: p.rate,
      lo: p.lo,
      hi: p.hi,
      reached: p.reached,
      accepted: p.accepted,
      detail:
        p.lo !== null && p.hi !== null
          ? `${p.accepted} accepted of ${p.reached} rounds that reached position ${p.position}; 95% interval ${(p.lo * 100).toFixed(0)}% to ${(p.hi * 100).toFixed(0)}%`
          : `never reached`,
    }));
  }, [spec]);

  const homogeneity = useMemo(() => positionHomogeneityTest(positionData), [positionData]);

  const distributionData = useMemo(() => {
    if (!spec || spec.alpha_hat === null) return [];
    return acceptedLengthDistribution(spec.rounds, spec.gamma, spec.alpha_hat).map((d) => ({
      label: `${d.accepted}`,
      values: [d.empirical, d.theoretical],
    }));
  }, [spec]);

  const sweepSeries = useMemo(() => {
    const entries = Object.entries(sweep)
      .map(([kv, r]) => ({ k: Number(kv), r }))
      .sort((a, b) => a.k - b.k);
    if (entries.length === 0 || !sweepBaseline) return null;

    const measured = entries.map((e) => ({
      x: e.k,
      y: sweepBaseline.total_time_ms / e.r.total_time_ms,
    }));

    // Theoretical curve uses the mean measured alpha and c across the sweep, so
    // the model line is parameterised by this machine's own measurements.
    const alphas = entries.map((e) => e.r.alpha_hat).filter((a): a is number => a !== null);
    const cs = entries.map((e) => e.r.c_hat).filter((c): c is number => c !== null);
    if (alphas.length === 0 || cs.length === 0) return { measured, predicted: null, alpha: null, c: null };

    const alpha = alphas.reduce((s, a) => s + a, 0) / alphas.length;
    const c = cs.reduce((s, v) => s + v, 0) / cs.length;
    const predicted = entries.map((e) => ({ x: e.k, y: theoreticalSpeedup(alpha, e.k, c) }));
    return { measured, predicted, alpha, c };
  }, [sweep, sweepBaseline]);

  return (
    <div className="page">
      <h1>Try it live</h1>
      <p className="lede">
        Each question is answered twice: once by the large model alone, producing one token per
        forward pass, and once with speculative decoding, in which a small model proposes tokens and
        the large model verifies them. The two runs can then be compared side by side and examined
        round by round.
      </p>
      <p className="panel-note">
        If the idea is new to you, the animation on the <Link to="/">home page</Link> introduces it
        in under a minute. A <em>token</em> is a word or part of a word; language models generate
        text one token at a time.
      </p>

      {/* ---------------- step 1: question ---------------- */}
      <section className="panel step-panel">
        <h2>
          <span className="step-num">1</span> Choose a question or write your own
        </h2>
        <div className="preset-row">
          {PRESETS.map((p) => (
            <button
              key={p.prompt}
              className={p.prompt === prompt ? "chip chip-active" : "chip"}
              onClick={() => pickPreset(p.prompt)}
              disabled={busy !== null}
            >
              {p.label}
            </button>
          ))}
        </div>
        <label className="field">
          <span className="field-label">Your question</span>
          <textarea value={prompt} rows={2} onChange={(e) => setPrompt(e.target.value)} disabled={busy !== null} />
        </label>

        <details className="settings">
          <summary>Settings (optional; the defaults are suitable for a first run)</summary>
          <div className="controls-grid">
            <label className="field">
              <span className="field-label">
                Proposals per round, K = <strong>{k}</strong>
              </span>
              <input
                type="range"
                min={1}
                max={10}
                value={k}
                onChange={(e) => setK(Number(e.target.value))}
                disabled={busy !== null}
              />
              <span className="field-hint">
                The number of tokens the small model proposes before the large model verifies them.
                A larger K can save more large-model passes, but more proposals are discarded, and
                each proposal has a cost.
              </span>
            </label>
            <label className="field">
              <span className="field-label">
                Answer length: <strong>{maxNewTokens}</strong> tokens
              </span>
              <input
                type="range"
                min={16}
                max={192}
                step={16}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                disabled={busy !== null}
              />
              <span className="field-hint">Shorter answers finish sooner; longer answers give more stable timings.</span>
            </label>
          </div>
        </details>
      </section>

      {/* ---------------- step 2: run ---------------- */}
      <section className="panel step-panel">
        <h2>
          <span className="step-num">2</span> Run both versions on the live server
        </h2>
        <div className="button-row">
          <button className="btn btn-primary btn-big" onClick={runComparison} disabled={busy !== null || !serverReady}>
            Run both versions live
          </button>
          {busy && (
            <button className="btn btn-ghost btn-small" onClick={stopRun}>
              Stop
            </button>
          )}
        </div>
        {busy && <p className="busy busy-line">{busy}</p>}
        <p className={`server-line server-${server.kind}`}>
          <span className="status-dot" aria-hidden="true" />
          {server.kind === "checking" && "Checking the status of the live server…"}
          {server.kind === "down" &&
            "The live server cannot be reached at the moment, so live runs are unavailable. The recorded examples below remain available."}
          {server.kind === "loading" &&
            "The live server is loading the two models, which can take a few minutes after a restart. The recorded examples below are available in the meantime."}
          {server.kind === "ready" &&
            `The live server is ready and running on ${deviceName(server.health.device)}. ${
              server.health.device === "cpu"
                ? "On a CPU a single run can take up to a minute; a shorter answer length gives a quicker result."
                : "A single run takes a few seconds."
            }`}
        </p>
        {error && <p className="error-banner">{error}</p>}
      </section>

      {/* ---------------- running now ---------------- */}
      {busy && (baseChunks.length > 0 || specChunks.length > 0 || liveStage) && (
        <section className="panel">
          <h2>Running now</h2>
          <p className="panel-note">
            Text appears as the server produces it. When both runs have finished, they are replayed
            side by side below.
          </p>
          <div className="live-grid">
            <LiveView
              title="Large model alone"
              chunks={baseChunks}
              rounds={[]}
              running={liveStage === "baseline"}
              speculative={false}
              tokenCount={baseChunks.length}
              elapsedMs={baseElapsed}
            />
            <LiveView
              title={`Speculative decoding (K = ${k})`}
              chunks={specChunks}
              rounds={liveRounds}
              running={liveStage === "speculative"}
              speculative
              tokenCount={liveRounds.reduce((n, r) => n + r.accepted + 1, 0)}
              elapsedMs={specElapsed}
            />
          </div>
        </section>
      )}

      {/* ---------------- what you are looking at ---------------- */}
      {shown && baseline && spec && (
        <>
          <div className={`source-banner source-${shown.source}`}>
            <span className="source-pill">{shown.source === "example" ? "Recorded example" : "Live result"}</span>
            {shown.source === "example" && shown.machine ? (
              <span>
                Recorded on {formatDate(shown.machine.recorded_at)} on an {shown.machine.label} (
                {shown.machine.device}, {shown.machine.dtype}), with {shown.machine.draft_model.split("/")[1]} proposing
                for {shown.machine.target_model.split("/")[1]}, K = {shown.machine.k}. Use{" "}
                <b>Run both versions live</b> to repeat the measurement.
              </span>
            ) : (
              <span>Measured just now on the live server ({deviceName(shown.device)}).</span>
            )}
            <span className="source-prompt">Question: “{shown.prompt}”</span>
            {shown.source === "example" && (
              <span className="machine-switch" role="group" aria-label="Recorded on">
                Recorded on:
                {MACHINES.map((m) => (
                  <button
                    key={m.meta.id}
                    className={m.meta.id === machineId ? "chip chip-active" : "chip"}
                    onClick={() => pickMachine(m.meta.id)}
                    disabled={busy !== null}
                  >
                    {m.meta.label}
                  </button>
                ))}
              </span>
            )}
          </div>

          {/* ---------------- level 1: race ---------------- */}
          <section className="panel level-panel">
            <p className="level-tag">Level 1 · Observe</p>
            <h2>Both runs, side by side</h2>
            <p className="panel-note">
              The two answers are replayed together at the speed at which they were generated. On the
              left, the large model produces one token per forward pass. On the right, the large
              model verifies the small model's proposals, so text arrives in bursts; each burst
              corresponds to one forward pass of the large model.
            </p>
            {baseline.timeline && spec.timeline ? (
              <RaceReplay
                replayKey={shown.key}
                normal={{
                  title: "Large model alone",
                  subtitle: "one token per forward pass",
                  timeline: baseline.timeline,
                  totalMs: baseline.total_time_ms,
                  passes: baseline.target_calls,
                  bursts: false,
                }}
                speculative={{
                  title: "Speculative decoding",
                  subtitle: `small model proposes ${spec.gamma} tokens, large model verifies`,
                  timeline: spec.timeline,
                  totalMs: spec.total_time_ms,
                  passes: spec.target_calls,
                  bursts: true,
                }}
              />
            ) : (
              <p className="panel-note">This result contains no timing data for a replay. Run it again live.</p>
            )}

            {measuredSpeedup !== null && passReduction !== null && (
              <div className="verdict-box">
                <div className="verdict-big">
                  {measuredSpeedup >= 1.02 ? (
                    <>
                      In this run, speculative decoding was <b>{formatNumber(measuredSpeedup)}× faster</b>.
                    </>
                  ) : measuredSpeedup > 0.98 ? (
                    <>In this run, speculative decoding took about as long as the large model alone.</>
                  ) : (
                    <>
                      In this run, speculative decoding was <b>slower</b>, taking {formatNumber(1 / measuredSpeedup)}× as
                      long.
                    </>
                  )}
                </div>
                <ul className="verdict-facts">
                  <li>
                    <b>Wall-clock time:</b> {(baseline.total_time_ms / 1000).toFixed(2)} s for the large model
                    alone, {(spec.total_time_ms / 1000).toFixed(2)} s with speculative decoding.
                  </li>
                  <li>
                    <b>Large-model forward passes:</b> {baseline.target_calls} without speculation and{" "}
                    {spec.target_calls} with it, a {formatNumber(passReduction)}× reduction.
                  </li>
                  <li>
                    <b>Output:</b>{" "}
                    {outputsMatch ? (
                      <>identical, token for token. Speculation changes the cost of generation, not its result.</>
                    ) : (
                      <>
                        the two texts diverge at one position where the large model's two highest-scoring
                        tokens were within one 16-bit rounding step of each other, so the two runs resolved
                        the tie differently. The method is exact in exact arithmetic; see Theory section 4.
                      </>
                    )}
                  </li>
                </ul>
                <div className="verdict-why">
                  <p>
                    <b>
                      Why the time saving is smaller than the {formatNumber(passReduction)}× reduction in
                      passes.
                    </b>{" "}
                    The pass count omits two costs, both measured in this run:
                  </p>
                  <ol>
                    <li>
                      <b>Drafting.</b> Each proposed token costs ĉ = {spec.c_hat !== null ? formatNumber(spec.c_hat, 2) : "–"}{" "}
                      of a large-model step on this machine. The run proposed {proposedTotal} tokens, and
                      drafting took {(spec.draft_time_ms / 1000).toFixed(2)} s
                      {draftShare !== null ? `, ${Math.round(draftShare * 100)}% of the total` : ""}.
                    </li>
                    <li>
                      <b>Verification.</b> One pass that checks {spec.gamma + 1} tokens took{" "}
                      {verifyRatio !== null ? `${formatNumber(verifyRatio)}×` : "an unknown multiple of"} the time of
                      an ordinary single-token step.
                    </li>
                  </ol>
                  <p>
                    {verifyRatio !== null && spec.c_hat !== null
                      ? verifyRatio < 1.15 && spec.c_hat > 0.6
                        ? "Here verification was close to free, so drafting is the limiting cost: the small model is nearly as slow per step as the large one. At these model sizes a step is dominated by fixed per-step overheads rather than by reading the weights, and those overheads are similar for both models."
                        : verifyRatio >= 1.15 && spec.c_hat <= 0.6
                          ? "Here drafting was comparatively cheap, but verification was not free: scoring several tokens in one pass took noticeably longer than scoring one, so part of the saving was lost at the verification step."
                          : "Both costs contributed to reducing the saving in this run."
                      : ""}{" "}
                    Speculative decoding pays off when a draft step is much cheaper than a target step,
                    which generally requires a larger gap in model size than 0.5B versus 1.5B. Comparing
                    the two recorded machines above shows that the limiting cost differs between them.
                    Level 3 reports each quantity in detail.
                  </p>
                </div>
              </div>
            )}
          </section>

          {/* ---------------- level 2: step through ---------------- */}
          <section className="panel level-panel">
            <p className="level-tag">Level 2 · Examine</p>
            <h2>Each proposal, round by round</h2>
            <p className="panel-note">
              A <em>round</em> consists of one set of proposals from the small model followed by one
              verification pass of the large model. Stepping through the rounds shows which proposals
              were accepted and which were discarded.
            </p>
            <StatRow>
              <StatTile
                label="Proposals accepted"
                value={formatPercent(proposedTotal > 0 ? acceptedTotal / proposedTotal : null)}
                detail={`${acceptedTotal} of ${proposedTotal} proposed tokens`}
              />
              <StatTile
                label="Tokens per large-model pass"
                value={formatNumber(spec.tokens_generated / Math.max(spec.target_calls, 1))}
                detail="exactly 1 without speculation"
                emphasis
              />
              <StatTile
                label="Large-model passes"
                value={`${spec.target_calls} instead of ${baseline.target_calls}`}
                detail="the expensive step in generation"
              />
            </StatRow>
            <RoundStepper rounds={spec.rounds} resetKey={shown.key} />
          </section>
        </>
      )}

      {/* ---------------- level 3: researcher ---------------- */}
      <details className="panel level-panel researcher">
        <summary>
          <span className="level-tag">Level 3 · Measure (optional)</span>
          <span className="researcher-title">The quantities behind the speedup model</span>
          <span className="panel-note">
            The acceptance rate α̂ and cost ratio ĉ, the cost of a verification pass, a statistical
            test of the model's independence assumption, and a sweep over K compared with the
            closed-form prediction. These build on the <Link to="/theory">Theory</Link> page.
          </span>
        </summary>

        <div className="button-row researcher-actions">
          <button className="btn btn-ghost" onClick={runSweep} disabled={busy !== null || !serverReady}>
            Sweep K = {SWEEP_K.join(", ")} (live)
          </button>
          <button className="btn btn-ghost" onClick={runVerifyCost} disabled={busy !== null || !serverReady}>
            Measure the cost of one checking pass (live)
          </button>
        </div>
        {!serverReady && (
          <p className="panel-note">These two measurements require the live server. The panels below use the result shown above.</p>
        )}

        {/* ---------------- headline numbers ---------------- */}
        {baseline && spec && (
          <section className="sub-panel">
            <h3>The quantities in the speedup formula</h3>
            <StatRow>
              <StatTile
                label="Measured speedup"
                value={measuredSpeedup ? `${formatNumber(measuredSpeedup)}×` : "–"}
                detail="wall clock, baseline ÷ speculative"
                emphasis
              />
              <StatTile
                label="Target forward passes"
                value={`${spec.target_calls} vs ${baseline.target_calls}`}
                detail={`${formatNumber(baseline.target_calls / spec.target_calls)}× fewer expensive passes`}
              />
              <StatTile
                label="Acceptance rate α̂"
                value={formatPercent(spec.alpha_hat)}
                detail={`per evaluated draft; ${formatPercent(spec.acceptance_fraction)} of all drafted tokens kept`}
              />
              <StatTile
                label="Draft/target cost ĉ"
                value={spec.c_hat !== null ? formatNumber(spec.c_hat, 3) : "–"}
                detail="time of one draft step ÷ one target step, measured"
              />
              <StatTile
                label="Verify pass ÷ baseline step"
                value={verifyRatio !== null ? `${formatNumber(verifyRatio)}×` : "–"}
                detail={`one ${spec.gamma + 1}-token pass vs one generate() step, both with their loop overhead; the benchmark isolates the pure pass`}
              />
            </StatRow>
            <p className="panel-note">
              α̂ is the maximum-likelihood estimate (accepted ÷ (accepted + rounds that ended in a
              rejection)). It exceeds the share of proposals accepted, shown in level 2, because
              proposals after a rejection are never evaluated. See Theory section 5.
            </p>
          </section>
        )}

        {/* ---------------- round-by-round strip ---------------- */}
        {spec && spec.rounds.length > 0 && (
          <section className="sub-panel">
            <h3>All rounds at a glance</h3>
            <p className="panel-note">
              Each row is one round: {spec.gamma} drafted tokens offered, however many the target
              accepted, then the target's own token. Read off the live
              <code> AssistedCandidateGenerator</code>, not reconstructed.
            </p>
            <RoundLegend />
            <RoundStrip rounds={spec.rounds} revealed={spec.rounds.length} />
          </section>
        )}

        {/* ---------------- verification cost ---------------- */}
        {verifyCost && (
          <section className="sub-panel">
            <h3>What one verification pass costs</h3>
            <ChartFrame
              title="Time of a single target pass vs. tokens scored in it"
              subtitle={
                <>
                  Each point is the median of 5 timed passes on top of the same {verifyCost.prefix_len}
                  -token prompt in the KV cache, on {verifyCost.device} ({verifyCost.dtype}). Speculation
                  with K drafts needs one pass over K + 1 tokens. Equation (1) charges it as 1; this is
                  what it actually costs here.
                </>
              }
              footnote="Flat means the pass is dominated by reading weights (memory-bound), so extra positions ride along nearly free. Where the line bends upward, compute starts to matter and the speedup model over-predicts. See Theory section 2."
            >
              <LineChart
                xLabel="tokens scored in one pass (K + 1)"
                yLabel="time vs. a 1-token pass"
                yUnit="×"
                referenceY={{ value: 1, label: "1-token pass" }}
                series={[
                  {
                    label: "Measured",
                    color: SERIES.measured,
                    points: verifyCost.points.map((pt) => ({ x: pt.tokens, y: pt.relative })),
                  },
                ]}
              />
            </ChartFrame>
            <table className="data-table">
              <caption>Raw timings</caption>
              <thead>
                <tr>
                  <th scope="col">Tokens in pass</th>
                  <th scope="col">Median time</th>
                  <th scope="col">vs. 1 token</th>
                  <th scope="col">Per token</th>
                </tr>
              </thead>
              <tbody>
                {verifyCost.points.map((pt) => (
                  <tr key={pt.tokens}>
                    <td>{pt.tokens}</td>
                    <td>{formatMs(pt.ms)}</td>
                    <td>{formatNumber(pt.relative)}×</td>
                    <td>{formatMs(pt.ms / pt.tokens)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {/* ---------------- charts ---------------- */}
        {spec && positionData.length > 0 && (
          <section className="sub-panel">
            <h3>Where the theory bends</h3>

            <ChartFrame
              title="Acceptance rate by position within a round"
              subtitle={
                <>
                  Each bar is <Tex>{"P(\\text{accept} \\mid \\text{reached})"}</Tex>. The closed-form
                  speedup assumes one constant <Tex>{"\\alpha"}</Tex> at every position, so under that
                  assumption the bars should be level up to sampling noise. Whiskers are 95% Wilson
                  intervals.
                </>
              }
              footnote={
                <>
                  {homogeneity ? (
                    <>
                      Test of one shared rate across positions: χ² = {homogeneity.chi2.toFixed(2)}, df ={" "}
                      {homogeneity.df}, p = {homogeneity.pValue < 0.001 ? "< 0.001" : homogeneity.pValue.toFixed(3)}
                      {homogeneity.pValue < 0.05
                        ? ", so the positions differ by more than sampling noise in this run."
                        : ", so this run cannot distinguish the positions from one shared rate."}
                      {homogeneity.smallCells && " Some positions have few observations, so treat p as approximate."}{" "}
                    </>
                  ) : (
                    <>Not enough variation in this run to test whether the positions differ. </>
                  )}
                  A difference shows acceptance is position-dependent; it does not by itself show
                  that acceptance events are dependent on each other (see Theory section 6). Later
                  bars rest on fewer rounds, because a round that stops at position 1 never tests
                  position 2. Pool repeats before reading a trend into a single run.
                </>
              }
            >
              <BarChart
                data={positionData}
                color={SERIES.measured}
                xLabel="position within speculation block"
                yLabel="P(accept | reached)"
                format={(v) => `${(v * 100).toFixed(0)}%`}
                yMaxHint={1}
              />
            </ChartFrame>

            {distributionData.length > 0 && (
              <ChartFrame
                title="Accepted tokens per round: measured vs. geometric model"
                subtitle={
                  <>
                    The <Tex>{"\\alpha"}</Tex>-geometric model predicts the orange bars from this
                    run's own <Tex>{"\\hat\\alpha"}</Tex>. Large gaps between the pairs, beyond what a
                    few dozen rounds of noise allow, point to where the i.i.d. assumption fails.
                  </>
                }
                legend={[
                  { label: "Measured", color: SERIES.measured },
                  { label: "Geometric model", color: SERIES.predicted },
                ]}
              >
                <GroupedBarChart
                  data={distributionData}
                  seriesLabels={["Measured", "Geometric model"]}
                  colors={[SERIES.measured, SERIES.predicted]}
                  xLabel="drafted tokens accepted in the round"
                  yLabel="share of rounds"
                  format={(v) => `${(v * 100).toFixed(0)}%`}
                />
              </ChartFrame>
            )}

            <ChartFrame
              title="Where the wall clock goes"
              subtitle="Draft time is measured directly around the draft model's forward passes, with device synchronisation; the remainder is target verification plus loop overhead."
              legend={[
                { label: "Draft model", color: SERIES.predicted },
                { label: "Target model + overhead", color: SERIES.measured },
              ]}
            >
              <StackedBarChart
                max={Math.max(baseline?.total_time_ms ?? 0, spec.total_time_ms)}
                rows={[
                  ...(baseline
                    ? [
                        {
                          label: "Baseline",
                          segments: [{ label: "Target model", value: baseline.total_time_ms, color: SERIES.measured }],
                        },
                      ]
                    : []),
                  {
                    label: `Speculative (K=${spec.gamma})`,
                    segments: [
                      { label: "Draft", value: spec.draft_time_ms, color: SERIES.predicted },
                      { label: "Target + overhead", value: spec.target_time_ms, color: SERIES.measured },
                    ],
                  },
                ]}
              />
            </ChartFrame>
          </section>
        )}

        {/* ---------------- sweep ---------------- */}
        {sweepSeries && sweepSeries.measured.length > 0 && (
          <section className="sub-panel">
            <h3>Speedup across speculation length</h3>
            <ChartFrame
              title="Measured speedup vs. the 2023 closed form"
              subtitle={
                sweepSeries.alpha !== null && sweepSeries.c !== null ? (
                  <>
                    Model line is{" "}
                    <Tex>{"\\frac{1-\\alpha^{\\gamma+1}}{(1-\\alpha)(\\gamma c + 1)}"}</Tex> evaluated at
                    this machine's mean measured <Tex>{`\\hat\\alpha = ${sweepSeries.alpha.toFixed(2)}`}</Tex> and{" "}
                    <Tex>{`\\hat c = ${sweepSeries.c.toFixed(3)}`}</Tex>, with no fitted parameters.
                  </>
                ) : (
                  "Measured speedup at each speculation length."
                )
              }
              legend={[
                { label: "Measured", color: SERIES.measured },
                ...(sweepSeries.predicted ? [{ label: "Model", color: SERIES.predicted }] : []),
              ]}
              footnote="Above the dashed line, speculation wins; below it, drafting costs more than it saves."
            >
              <LineChart
                xLabel="K"
                yLabel="speedup"
                yUnit="×"
                referenceY={{ value: 1, label: "break-even" }}
                series={[
                  { label: "Measured", color: SERIES.measured, points: sweepSeries.measured },
                  ...(sweepSeries.predicted
                    ? [{ label: "Model", color: SERIES.predicted, points: sweepSeries.predicted, dashed: true }]
                    : []),
                ]}
              />
            </ChartFrame>

            <button className="btn btn-ghost btn-small" onClick={() => setShowTable((s) => !s)}>
              {showTable ? "Hide" : "Show"} data table
            </button>

            {showTable && sweepBaseline && (
              <table className="data-table">
                <caption>Every measurement behind the sweep</caption>
                <thead>
                  <tr>
                    <th scope="col">K</th>
                    <th scope="col">Time</th>
                    <th scope="col">Speedup</th>
                    <th scope="col">Target passes</th>
                    <th scope="col">Tokens</th>
                    <th scope="col">α̂</th>
                    <th scope="col">ĉ</th>
                    <th scope="col">Model speedup</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(sweep)
                    .map(([kv, r]) => ({ k: Number(kv), r }))
                    .sort((a, b) => a.k - b.k)
                    .map(({ k: kv, r }) => (
                      <tr key={kv}>
                        <td>{kv}</td>
                        <td>{formatMs(r.total_time_ms)}</td>
                        <td>{`${formatNumber(sweepBaseline.total_time_ms / r.total_time_ms)}×`}</td>
                        <td>{r.target_calls}</td>
                        <td>{r.tokens_generated}</td>
                        <td>{formatPercent(r.alpha_hat)}</td>
                        <td>{r.c_hat !== null ? formatNumber(r.c_hat, 3) : "–"}</td>
                        <td>{r.predicted_speedup !== null ? `${formatNumber(r.predicted_speedup)}×` : "–"}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            )}
          </section>
        )}
      </details>

      <div className="page-cta next-steps">
        <Link className="btn btn-primary" to="/use">
          Using speculative decoding in practice
        </Link>
        <Link className="btn btn-ghost" to="/theory">
          The theory
        </Link>
      </div>
    </div>
  );
}
