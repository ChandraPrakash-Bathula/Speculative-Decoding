import { Link } from "react-router-dom";
import { GuessCheckDemo } from "../components/GuessCheckDemo";

export function Home() {
  return (
    <div className="page">
      <section className="hero">
        <p className="eyebrow">A hands-on guide to speculative decoding</p>
        <h1>
          Make a big AI model answer faster, <em>without changing a single word</em>
        </h1>
        <p className="lede">
          AI chat models write their answers one small piece at a time, and every piece needs one
          slow pass through the big model. Speculative decoding adds a small, fast helper model that
          guesses the next few pieces. The big model then checks all of those guesses in one pass
          and keeps every guess it agrees with.
        </p>
      </section>

      <section className="home-demo">
        <h2>Watch it in 30 seconds</h2>
        <p className="panel-note">
          Top: the normal way. Bottom: the same sentence with a small model guessing ahead. Watch the
          "big-model passes" counters.
        </p>
        <GuessCheckDemo />
      </section>

      <section className="cards">
        <article className="card">
          <h2>1. Why it can be faster</h2>
          <p>
            For the big model, checking 4 guesses in one pass takes only a little longer than
            writing 1 word (about 1.2 times as long on a laptop). Each correct guess is a word you did
            not have to wait a whole pass for.
          </p>
        </article>
        <article className="card">
          <h2>2. Why the answer stays the same</h2>
          <p>
            The big model only keeps a guess if it would have written that exact word itself. A wrong
            guess is thrown away and replaced. So a bad helper makes things slower, never wrong.
          </p>
        </article>
        <article className="card">
          <h2>3. Why it is not always faster</h2>
          <p>
            Guessing takes time too. If the helper guesses wrong a lot, or is not much faster than
            the big model, the saving disappears. On this site you measure that for real instead of
            taking it on trust.
          </p>
        </article>
      </section>

      <section className="glossary">
        <h2>Six words you will see on this site</h2>
        <dl>
          <div>
            <dt>Token</dt>
            <dd>A word or a piece of a word. Models write one token at a time.</dd>
          </div>
          <div>
            <dt>Big model (target)</dt>
            <dd>The slow, accurate model whose answer you actually want. Here: Qwen2.5-1.5B.</dd>
          </div>
          <div>
            <dt>Small model (draft)</dt>
            <dd>The fast helper that guesses ahead. Here: Qwen2.5-0.5B, a third of the size.</dd>
          </div>
          <div>
            <dt>Pass</dt>
            <dd>One run of a model over its input. A big-model pass is the expensive step.</dd>
          </div>
          <div>
            <dt>Round</dt>
            <dd>One cycle of "small model guesses, big model checks".</dd>
          </div>
          <div>
            <dt>K</dt>
            <dd>How many tokens the small model guesses in each round.</dd>
          </div>
        </dl>
      </section>

      <section className="path">
        <h2>Where to go next</h2>
        <ol className="path-list">
          <li>
            <Link to="/playground">
              <strong>Try it live</strong>
              <span>
                Run real models, watch both versions race, and step through every guess. Starts with
                a recorded example, so it works instantly.
              </span>
            </Link>
          </li>
          <li>
            <Link to="/use">
              <strong>Use it yourself</strong>
              <span>Copy-paste code for Transformers, vLLM and llama.cpp, plus a checklist for when it helps.</span>
            </Link>
          </li>
          <li>
            <Link to="/theory">
              <strong>Understand the math</strong>
              <span>Why the answer never changes, the speedup formula step by step, and when it breaks.</span>
            </Link>
          </li>
          <li>
            <Link to="/lab">
              <strong>Teach it as a class</strong>
              <span>A 60-minute core session that needs no installation, plus an extended path.</span>
            </Link>
          </li>
        </ol>
      </section>
    </div>
  );
}
