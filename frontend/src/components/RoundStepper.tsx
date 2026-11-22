import { useEffect, useState } from "react";
import { END_TOKEN, type Round } from "../api";
import { showToken } from "../hooks";

interface RoundStepperProps {
  rounds: Round[];
  /** changes when new results arrive, which jumps back to round 1 */
  resetKey: string;
}

/**
 * Walks through a real speculative run one round at a time, showing the small
 * model's actual guesses, which ones the big model kept, and the word the big
 * model wrote itself. Every word here came out of the real generation loop.
 */
export function RoundStepper({ rounds, resetKey }: RoundStepperProps) {
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const last = rounds.length - 1;

  useEffect(() => {
    setIdx(0);
    setPlaying(false);
  }, [resetKey]);

  useEffect(() => {
    if (!playing) return;
    if (idx >= last) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setIdx((i) => Math.min(i + 1, last)), 1800);
    return () => window.clearTimeout(timer);
  }, [playing, idx, last]);

  if (rounds.length === 0) return null;

  if (!rounds[0].draft_tokens) {
    return (
      <p className="panel-note">
        This result came from an older server that only reported how many guesses were kept, not
        the guesses themselves. Run it again live to see every word.
      </p>
    );
  }

  const round = rounds[idx];
  const guesses = round.draft_tokens ?? [];
  const target = round.target_token ?? "";
  const allKept = round.accepted >= round.proposed && round.proposed > 0;

  // running totals up to and including the current round
  const tokensSoFar = rounds.slice(0, idx + 1).reduce((n, r) => n + r.accepted + 1, 0);
  const passesSoFar = idx + 1;

  return (
    <div className="stepper">
      {/* -------- the answer, built from every round so far -------- */}
      <div className="stepper-answer">
        <div className="stepper-answer-head">
          <strong>The answer so far</strong>
          <span>click any word to jump to the round that wrote it</span>
        </div>
        <p className="stepper-text">
          {rounds.slice(0, idx + 1).map((r, ri) => (
            <span
              key={ri}
              className={ri === idx ? "stepper-round stepper-round-current" : "stepper-round"}
              onClick={() => {
                setPlaying(false);
                setIdx(ri);
              }}
            >
              {(r.draft_tokens ?? []).slice(0, r.accepted).map((tok, ti) => (
                <span key={ti} className="w-kept">
                  {tok}
                </span>
              ))}
              {r.target_token && r.target_token !== END_TOKEN && <span className="w-big">{r.target_token}</span>}
            </span>
          ))}
        </p>
      </div>

      {/* -------- this round, explained step by step -------- */}
      <div className="stepper-card">
        <div className="stepper-card-head">
          <h3>
            Round {idx + 1} <span>of {rounds.length}</span>
          </h3>
        </div>

        {round.proposed === 0 ? (
          <p>
            The small model made no guesses this round (the answer was about to reach its length
            limit), so the big model simply wrote one token itself:{" "}
            <span className="tchip tchip-big">{showToken(target)}</span>
          </p>
        ) : (
          <ol className="stepper-steps">
            <li>
              <span className="stepper-step-title">The small model guesses {round.proposed} tokens, one after another.</span>
              <span className="tchip-row">
                {guesses.map((g, i) => (
                  <span key={i} className="tchip tchip-guess">
                    {showToken(g)}
                  </span>
                ))}
              </span>
            </li>
            <li>
              <span className="stepper-step-title">
                The big model reads all {round.proposed} guesses in <em>one</em> pass and checks each against what it
                would have written itself.
              </span>
              <span className="tchip-row">
                {guesses.map((g, i) => {
                  if (i < round.accepted) {
                    return (
                      <span key={i} className="tchip tchip-kept" title="the big model would have written this too">
                        {showToken(g)} <b>✓</b>
                      </span>
                    );
                  }
                  if (i === round.accepted) {
                    return (
                      <span key={i} className="tchip tchip-wrong" title="the big model would have written something else">
                        {showToken(g)} <b>✗</b>
                      </span>
                    );
                  }
                  return (
                    <span key={i} className="tchip tchip-skipped" title="comes after a wrong guess, so it is thrown away">
                      {showToken(g)}
                    </span>
                  );
                })}
              </span>
              <span className="stepper-why">
                {allKept
                  ? "Every guess matched."
                  : round.accepted === 0
                    ? `The very first guess, "${showToken(guesses[0])}", was not what the big model would write. Everything after it is thrown away, because those guesses were built on a wrong word.`
                    : `The first ${round.accepted} ${round.accepted === 1 ? "guess matches" : "guesses match"}. "${showToken(guesses[round.accepted])}" does not, so it and everything after it are thrown away.`}
              </span>
            </li>
            <li>
              <span className="stepper-step-title">
                {allKept
                  ? "Since all guesses were right, the same pass also gives the big model's next token for free:"
                  : "The big model writes the correct token itself, from that same pass:"}
              </span>
              <span className="tchip-row">
                <span className="tchip tchip-big">{showToken(target)}</span>
                {target === END_TOKEN && <span className="stepper-why">The big model decided the answer ends here.</span>}
              </span>
            </li>
          </ol>
        )}

        <p className="stepper-result">
          <b>This round:</b> {round.accepted} kept {round.accepted === 1 ? "guess" : "guesses"} + 1 token from the big
          model = <b>{round.accepted + 1} tokens</b> for <b>one</b> big-model pass. The normal way gives exactly 1.
        </p>
        <p className="stepper-total">
          <b>So far:</b> {tokensSoFar} tokens using {passesSoFar} big-model {passesSoFar === 1 ? "pass" : "passes"}.
          Writing them the normal way would have taken {tokensSoFar} passes.
        </p>
      </div>

      <div className="stepper-controls">
        <button className="btn btn-ghost btn-small" onClick={() => { setPlaying(false); setIdx(0); }} disabled={idx === 0}>
          ⏮ First
        </button>
        <button className="btn btn-ghost btn-small" onClick={() => { setPlaying(false); setIdx((i) => Math.max(0, i - 1)); }} disabled={idx === 0}>
          ◀ Previous
        </button>
        <button className="btn btn-primary btn-small" onClick={() => { setPlaying(false); setIdx((i) => Math.min(last, i + 1)); }} disabled={idx === last}>
          Next round ▶
        </button>
        <button
          className="btn btn-ghost btn-small"
          onClick={() => {
            if (idx >= last) setIdx(0);
            setPlaying((p) => !p);
          }}
        >
          {playing ? "Pause" : "Auto-play"}
        </button>
        <button className="btn btn-ghost btn-small" onClick={() => { setPlaying(false); setIdx(last); }} disabled={idx === last}>
          Last ⏭
        </button>
      </div>

      <ul className="chart-legend">
        <li>
          <span className="legend-swatch sw-kept" aria-hidden="true" />
          guessed by the small model and kept
        </li>
        <li>
          <span className="legend-swatch sw-big" aria-hidden="true" />
          written by the big model itself
        </li>
        <li>
          <span className="legend-swatch sw-wrong" aria-hidden="true" />
          wrong guess, thrown away
        </li>
      </ul>
    </div>
  );
}
