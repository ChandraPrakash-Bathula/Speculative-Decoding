import { useEffect, useRef, useState } from "react";
import type { TimelineEntry } from "../api";
import { prefersReducedMotion } from "../hooks";

export interface RaceLane {
  title: string;
  subtitle: string;
  timeline: TimelineEntry[];
  totalMs: number;
  /** big-model forward passes the whole run used */
  passes: number;
  /** speculative lanes land text in bursts, which gets highlighted */
  bursts: boolean;
}

interface RaceReplayProps {
  normal: RaceLane;
  speculative: RaceLane;
  /** changes whenever new results arrive, which restarts the replay */
  replayKey: string;
}

const SPEEDS = [0.5, 1, 2];

/**
 * Replays two real runs side by side at the speed they actually ran.
 *
 * The two generations ran one after the other on the server (running them at
 * the same time would make them fight over the same hardware and spoil both
 * timings). Each piece of text carries the time it appeared, so here they are
 * started from the same zero and played back together: an honest race.
 */
export function RaceReplay({ normal, speculative, replayKey }: RaceReplayProps) {
  const end = Math.max(normal.totalMs, speculative.totalMs);
  const [t, setT] = useState(() => (prefersReducedMotion() ? end : 0));
  const [playing, setPlaying] = useState(() => !prefersReducedMotion());
  const [speed, setSpeed] = useState(1);
  const last = useRef<number | null>(null);

  // new results: start the race again from zero
  useEffect(() => {
    const reduced = prefersReducedMotion();
    setT(reduced ? end : 0);
    setPlaying(!reduced);
  }, [replayKey, end]);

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
        const next = prev + dt * speed;
        if (next >= end) {
          setPlaying(false);
          return end;
        }
        return next;
      });
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, speed, end]);

  const finished = t >= end;

  return (
    <div className="race">
      <div className="race-controls">
        <button
          className="btn btn-primary btn-small"
          onClick={() => {
            if (finished) setT(0);
            setPlaying((p) => (finished ? true : !p));
          }}
        >
          {finished ? "Replay the race" : playing ? "Pause" : "Play"}
        </button>
        <span className="race-speed" role="group" aria-label="Replay speed">
          Speed:
          {SPEEDS.map((s) => (
            <button
              key={s}
              className={s === speed ? "chip chip-active" : "chip"}
              onClick={() => setSpeed(s)}
            >
              {s}×
            </button>
          ))}
        </span>
        <span className="race-clock">{(Math.min(t, end) / 1000).toFixed(1)} s</span>
      </div>

      <div className="race-grid">
        <Lane lane={normal} t={t} rival={speculative.totalMs} />
        <Lane lane={speculative} t={t} rival={normal.totalMs} />
      </div>
    </div>
  );
}

function Lane({ lane, t, rival }: { lane: RaceLane; t: number; rival: number }) {
  const textRef = useRef<HTMLDivElement>(null);
  const visible = lane.timeline.filter(([ms]) => ms <= t);
  const done = t >= lane.totalMs;
  const won = done && lane.totalMs <= rival;
  const progress = Math.min(t / lane.totalMs, 1);
  // one big-model pass per piece of text in either lane; the exact total is
  // shown once the lane finishes
  const passes = done ? lane.passes : visible.length;

  // keep the newest text in view
  useEffect(() => {
    const el = textRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [visible.length]);

  return (
    <div className={`race-lane ${won ? "race-lane-won" : ""}`}>
      <div className="race-lane-head">
        <h3>{lane.title}</h3>
        <span>{lane.subtitle}</span>
      </div>
      <div className="race-track" aria-hidden="true">
        <span style={{ width: `${progress * 100}%` }} />
      </div>
      <div className="race-stats">
        <span>
          time: <b>{(Math.min(t, lane.totalMs) / 1000).toFixed(2)} s</b>
        </span>
        <span>
          big-model passes: <b>{passes}</b>
        </span>
        {done && <span className={won ? "race-badge race-badge-won" : "race-badge"}>{won ? "finished first" : "finished"}</span>}
      </div>
      <div className="race-text" ref={textRef}>
        {visible.length === 0 && <span className="live-placeholder">starting…</span>}
        {visible.map(([ms, text], i) => (
          <span
            key={i}
            className={lane.bursts ? "race-chunk race-burst" : "race-chunk"}
            title={`appeared at ${(ms / 1000).toFixed(2)} s`}
          >
            {text}
          </span>
        ))}
      </div>
    </div>
  );
}
