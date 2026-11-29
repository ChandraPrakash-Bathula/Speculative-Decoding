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
        This result was produced by an earlier server version that reported only the number of
        accepted proposals, not the proposals themselves. A new live run will show each token.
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
          <strong>Output so far</strong>
          <span>select any part of the text to show the round that produced it</span>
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
            The small model made no proposals in this round because the output was about to reach its
            length limit, so the large model generated one token on its own:{" "}
            <span className="tchip tchip-big">{showToken(target)}</span>
          </p>
        ) : (
          <ol className="stepper-steps">
            <li>
              <span className="stepper-step-title">
                {round.proposed === 1
                  ? "The small model proposes 1 token."
                  : `The small model proposes ${round.proposed} tokens, one after another.`}
              </span>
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
                {round.proposed === 1
                  ? "The large model scores the proposal in a single forward pass and compares it with the token it would have chosen itself."
                  : `The large model scores all ${round.proposed} proposals in a single forward pass and compares each with the token it would have chosen itself.`}
              </span>
              <span className="tchip-row">
                {guesses.map((g, i) => {
                  if (i < round.accepted) {
                    return (
                      <span key={i} className="tchip tchip-kept" title="matches the large model's own choice">
                        {showToken(g)} <b>✓</b>
                      </span>
                    );
                  }
                  if (i === round.accepted) {
                    return (
                      <span key={i} className="tchip tchip-wrong" title="differs from the large model's own choice">
                        {showToken(g)} <b>✗</b>
                      </span>
                    );
                  }
                  return (
                    <span key={i} className="tchip tchip-skipped" title="follows a rejected proposal, so it is discarded without evaluation">
                      {showToken(g)}
                    </span>
                  );
                })}
              </span>
              <span className="stepper-why">
                {allKept
                  ? "All proposals matched."
                  : round.accepted === 0
                    ? `The first proposal, "${showToken(guesses[0])}", differs from the large model's choice. The remaining proposals are discarded, because each was conditioned on that rejected token.`
                    : `The first ${round.accepted} ${round.accepted === 1 ? "proposal matches" : "proposals match"}. "${showToken(guesses[round.accepted])}" does not, so it and every later proposal are discarded.`}
              </span>
            </li>
            <li>
              <span className="stepper-step-title">
                {allKept
                  ? "Because every proposal was accepted, the same pass also yields the large model's next token at no extra cost:"
                  : "The large model supplies the correct token from the same pass:"}
              </span>
              <span className="tchip-row">
                <span className="tchip tchip-big">{showToken(target)}</span>
                {target === END_TOKEN && <span className="stepper-why">The large model ended the output at this point.</span>}
              </span>
            </li>
          </ol>
        )}

        <p className="stepper-result">
          <b>This round:</b> {round.accepted} accepted {round.accepted === 1 ? "proposal" : "proposals"} + 1 token from the
          large model = <b>{round.accepted + 1} tokens</b> from <b>one</b> large-model pass, compared with exactly 1 without
          speculation.
        </p>
        <p className="stepper-total">
          <b>Cumulative:</b> {tokensSoFar} tokens from {passesSoFar} large-model {passesSoFar === 1 ? "pass" : "passes"}.
          Generating them without speculation would have required {tokensSoFar} passes.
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
          proposed by the small model and accepted
        </li>
        <li>
          <span className="legend-swatch sw-big" aria-hidden="true" />
          generated by the large model
        </li>
        <li>
          <span className="legend-swatch sw-wrong" aria-hidden="true" />
          rejected or discarded proposal
        </li>
      </ul>
    </div>
  );
}
