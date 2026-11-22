import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { prefersReducedMotion } from "../hooks";

/**
 * A cartoon of speculative decoding that runs entirely in the browser.
 *
 * Two lanes share one clock. The top lane is the normal way: the big model
 * writes one word per pass. The bottom lane is speculative decoding: a small
 * model guesses four words quickly, then the big model checks all four in one
 * pass, keeps the ones it agrees with, and writes the next word itself.
 *
 * The words are scripted (this is an illustration, not a model), but the
 * timing ratio is roughly what the real pair shows on a laptop: one small-model
 * guess costs about a third of one big-model pass.
 */

const PROMPT = ["The", "cat", "sat", "on", "the"];

interface ScriptRound {
  guesses: string[];
  /** how many guesses, from the left, the big model agrees with */
  kept: number;
  /** the word the big model writes itself after the kept guesses */
  big: string;
}

const ROUNDS: ScriptRound[] = [
  { guesses: ["mat", "and", "went", "to"], kept: 2, big: "fell" },
  { guesses: ["asleep", "in", "the", "sun"], kept: 3, big: "warm" },
  { guesses: ["sun", "all", "day", "."], kept: 1, big: "." },
];

// the finished sentence, which both lanes must end up writing
const ANSWER = ROUNDS.flatMap((r) => [...r.guesses.slice(0, r.kept), r.big]);

// cartoon milliseconds at normal speed
const GUESS_MS = 350; // one small-model guess
const BIG_MS = 1100; // one big-model pass, whether it writes 1 word or checks 4
const SCAN_MS = 600; // part of the checking pass spent "reading" before the verdict shows
const ROUND_MS = 4 * GUESS_MS + BIG_MS;
const SPEC_DONE = ROUNDS.length * ROUND_MS;
const NORMAL_DONE = ANSWER.length * BIG_MS;
const END_MS = Math.max(SPEC_DONE, NORMAL_DONE);
const HOLD_MS = 3500; // pause on the finished picture before looping

// every moment where something visibly changes, for the Step button
const STEPS: number[] = (() => {
  const s = new Set<number>([0]);
  ROUNDS.forEach((_, r) => {
    const t0 = r * ROUND_MS;
    for (let g = 1; g <= 4; g++) s.add(t0 + g * GUESS_MS - GUESS_MS + 1);
    s.add(t0 + 4 * GUESS_MS + 1);
    s.add(t0 + 4 * GUESS_MS + SCAN_MS + 1);
    s.add(t0 + ROUND_MS + 1);
  });
  s.add(NORMAL_DONE + 1);
  return [...s].sort((a, b) => a - b);
})();

type Phase = "guessing" | "checking" | "verdict" | "done";

function specState(t: number) {
  const roundIdx = Math.min(Math.floor(t / ROUND_MS), ROUNDS.length);
  const committed: { word: string; from: "small" | "big" }[] = [];
  for (let r = 0; r < roundIdx; r++) {
    ROUNDS[r].guesses.slice(0, ROUNDS[r].kept).forEach((w) => committed.push({ word: w, from: "small" }));
    committed.push({ word: ROUNDS[r].big, from: "big" });
  }
  if (roundIdx >= ROUNDS.length) {
    return { committed, roundIdx, phase: "done" as Phase, shown: 0, passes: ROUNDS.length };
  }
  const within = t - roundIdx * ROUND_MS;
  let phase: Phase;
  let shown = 4;
  if (within < 4 * GUESS_MS) {
    phase = "guessing";
    shown = Math.min(4, Math.floor(within / GUESS_MS) + 1);
  } else if (within < 4 * GUESS_MS + SCAN_MS) {
    phase = "checking";
  } else {
    phase = "verdict";
  }
  // a pass counts once the big model has started it
  const passes = roundIdx + (phase === "guessing" ? 0 : 1);
  return { committed, roundIdx, phase, shown, passes };
}

export function GuessCheckDemo() {
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(() => !prefersReducedMotion());
  const [slow, setSlow] = useState(true);
  const last = useRef<number | null>(null);

  useEffect(() => {
    if (!playing) {
      last.current = null;
      return;
    }
    let frame = 0;
    const tick = (now: number) => {
      const dt = last.current === null ? 0 : now - last.current;
      last.current = now;
      setT((prev) => {
        const next = prev + dt * (slow ? 0.6 : 1);
        return next > END_MS + HOLD_MS ? 0 : next;
      });
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, slow]);

  function step() {
    setPlaying(false);
    setT((prev) => STEPS.find((s) => s > prev + 1) ?? 0);
  }

  const spec = specState(t);
  const round = ROUNDS[Math.min(spec.roundIdx, ROUNDS.length - 1)];
  const normalWords = Math.min(ANSWER.length, Math.floor(t / BIG_MS));
  const normalDone = t >= NORMAL_DONE;
  const normalProgress = normalDone ? 1 : (t % BIG_MS) / BIG_MS;

  let caption: string;
  if (spec.phase === "guessing") {
    caption = `Round ${spec.roundIdx + 1}: the small model proposes the next four words, one at a time.`;
  } else if (spec.phase === "checking") {
    caption = `Round ${spec.roundIdx + 1}: the large model evaluates all four proposals in a single forward pass.`;
  } else if (spec.phase === "verdict") {
    const wrong = round.guesses[round.kept];
    caption =
      round.kept === 4
        ? `All four proposals match the large model's own choices. They are accepted, and the same pass adds "${round.big}".`
        : `The first ${round.kept === 1 ? "proposal matches" : `${round.kept} proposals match`} the large model's choices. "${wrong}" does not, so the large model substitutes "${round.big}" and the remaining proposals are discarded.`;
  } else {
    caption = `Both lanes produced the same sentence. With speculation, the large model needed ${ROUNDS.length} forward passes instead of ${ANSWER.length}.`;
  }

  return (
    <figure className="demo" aria-label="Schematic animation of speculative decoding">
      <div className="demo-lane">
        <div className="demo-lane-head">
          <strong>Standard decoding</strong>
          <span>the large model generates every word, one forward pass per word</span>
          <span className="demo-count">
            large-model passes: <b>{Math.min(ANSWER.length, normalWords + (normalDone ? 0 : 1))}</b>
            {normalDone && <em className="demo-flag">finished</em>}
          </span>
        </div>
        <p className="demo-sentence">
          {PROMPT.map((w, i) => (
            <span key={`p${i}`} className="demo-word demo-prompt">
              {w}
            </span>
          ))}
          {ANSWER.slice(0, normalWords).map((w, i) => (
            <span key={`n${i}`} className="demo-word demo-big">
              {w}
            </span>
          ))}
          {!normalDone && (
            <span className="demo-thinking" aria-hidden="true">
              <span style={{ width: `${normalProgress * 100}%` }} />
            </span>
          )}
        </p>
      </div>

      <div className="demo-lane demo-lane-spec">
        <div className="demo-lane-head">
          <strong>Speculative decoding</strong>
          <span>a small model proposes words; the large model verifies them</span>
          <span className="demo-count">
            large-model passes: <b>{spec.passes}</b>
            {spec.phase === "done" && <em className="demo-flag">finished</em>}
          </span>
        </div>
        <p className="demo-sentence">
          {PROMPT.map((w, i) => (
            <span key={`p${i}`} className="demo-word demo-prompt">
              {w}
            </span>
          ))}
          {spec.committed.map((c, i) => (
            <span key={`c${i}`} className={`demo-word ${c.from === "small" ? "demo-kept" : "demo-big"}`}>
              {c.word}
            </span>
          ))}
          {spec.phase !== "done" &&
            round.guesses.slice(0, spec.shown).map((w, i) => {
              let cls = "demo-guess";
              let mark = "";
              if (spec.phase === "checking") cls += " demo-scanning";
              if (spec.phase === "verdict") {
                if (i < round.kept) {
                  cls = "demo-word demo-kept";
                  mark = "✓";
                } else if (i === round.kept) {
                  cls += " demo-wrong";
                  mark = "✗";
                } else {
                  cls += " demo-skipped";
                }
              }
              return (
                <span key={`g${i}`} className={cls}>
                  {w}
                  {mark && <sup>{mark}</sup>}
                </span>
              );
            })}
          {spec.phase === "verdict" && <span className="demo-word demo-big demo-new">{round.big}</span>}
        </p>
      </div>

      <figcaption className="demo-caption" aria-live="polite">
        {caption}
      </figcaption>

      <div className="demo-controls">
        <button className="btn btn-ghost btn-small" onClick={() => setPlaying((p) => !p)}>
          {playing ? "Pause" : "Play"}
        </button>
        <button className="btn btn-ghost btn-small" onClick={step}>
          Next step
        </button>
        <button
          className="btn btn-ghost btn-small"
          onClick={() => {
            setT(0);
            setPlaying(true);
          }}
        >
          Restart
        </button>
        <label className="demo-toggle">
          <input type="checkbox" checked={slow} onChange={(e) => setSlow(e.target.checked)} /> Slow
          motion
        </label>
      </div>

      <ul className="chart-legend demo-legend">
        <li>
          <span className="legend-swatch demo-sw-kept" aria-hidden="true" />
          proposed by the small model and accepted
        </li>
        <li>
          <span className="legend-swatch demo-sw-big" aria-hidden="true" />
          generated by the large model
        </li>
        <li>
          <span className="legend-swatch demo-sw-wrong" aria-hidden="true" />
          rejected proposal
        </li>
      </ul>
      <p className="demo-note">
        This is a schematic illustration with invented words, not model output. Its timings assume
        that one small-model step costs about a third of one large-model pass, which is close to the
        laptop measurements; on other hardware the ratio differs. Measured results are on the{" "}
        <Link to="/playground">Try it live</Link> page.
      </p>
    </figure>
  );
}
