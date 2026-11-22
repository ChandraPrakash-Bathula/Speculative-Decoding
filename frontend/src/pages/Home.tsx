import { Link } from "react-router-dom";
import { GuessCheckDemo } from "../components/GuessCheckDemo";

export function Home() {
  return (
    <div className="page">
      <section className="hero">
        <p className="eyebrow">An interactive laboratory</p>
        <h1>
          Speculative decoding: <em>faster generation, identical output</em>
        </h1>
        <p className="lede">
          A language model generates text one token at a time, and each token requires a full
          forward pass through the model. Speculative decoding (Leviathan et al., 2023; Chen et al.,
          2023) pairs the large model with a smaller, faster one. The small model proposes several
          tokens; the large model evaluates all of them in a single pass and accepts those that
          match its own choices. When most proposals are accepted, the large model runs fewer passes,
          and its output is unchanged.
        </p>
      </section>

      <section className="home-demo">
        <h2>The idea in one animation</h2>
        <p className="panel-note">
          The upper lane shows standard decoding; the lower lane shows the same sentence produced
          with speculative decoding. The counters record how many forward passes of the large model
          each approach requires.
        </p>
        <GuessCheckDemo />
      </section>

      <section className="cards">
        <article className="card">
          <h2>Why it can be faster</h2>
          <p>
            At small batch sizes, a forward pass is limited mainly by reading the model's weights
            from memory, so scoring several tokens in one pass costs little more than scoring one.
            In our laptop measurements, a pass over five tokens took about 1.2 times as long as a pass
            over one.
          </p>
        </article>
        <article className="card">
          <h2>Why the output does not change</h2>
          <p>
            A proposal is accepted only if the large model would have produced it. A rejected
            proposal is replaced by the large model's own token, so a poor draft model reduces speed,
            not correctness. Under sampling, the acceptance rule preserves the large model's output
            distribution exactly.
          </p>
        </article>
        <article className="card">
          <h2>Why it is not always faster</h2>
          <p>
            Proposals have a cost, and so does verifying them. If the small model is rarely right,
            or is not much cheaper to run than the large one, the saving disappears. The recorded
            runs on this site show both outcomes, and the live server lets you measure them
            yourself.
          </p>
        </article>
      </section>

      <section className="glossary">
        <h2>Terms used throughout</h2>
        <dl>
          <div>
            <dt>Token</dt>
            <dd>A word or part of a word; the unit in which language models read and generate text.</dd>
          </div>
          <div>
            <dt>Target model</dt>
            <dd>The large model whose output is wanted. Here, Qwen2.5-1.5B-Instruct.</dd>
          </div>
          <div>
            <dt>Draft model</dt>
            <dd>The smaller model that proposes tokens. Here, Qwen2.5-0.5B-Instruct.</dd>
          </div>
          <div>
            <dt>Forward pass</dt>
            <dd>One evaluation of a model on its input. A forward pass of the target model is the expensive step.</dd>
          </div>
          <div>
            <dt>Round</dt>
            <dd>One set of draft proposals followed by one verification pass of the target model.</dd>
          </div>
          <div>
            <dt>K</dt>
            <dd>The number of tokens the draft model proposes in each round.</dd>
          </div>
        </dl>
      </section>

      <section className="path">
        <h2>How to use this site</h2>
        <ol className="path-list">
          <li>
            <Link to="/playground">
              <strong>Try it live</strong>
              <span>
                Compare both methods on real models, replay the runs side by side, and examine every
                proposal. Recorded examples are shown until a live run is started.
              </span>
            </Link>
          </li>
          <li>
            <Link to="/use">
              <strong>Use it in practice</strong>
              <span>
                Configuration for Hugging Face Transformers, vLLM and llama.cpp, with guidance on when
                speculative decoding is likely to help.
              </span>
            </Link>
          </li>
          <li>
            <Link to="/theory">
              <strong>Theory</strong>
              <span>
                The algorithm, the proof that the output distribution is preserved, the speedup model,
                and the conditions under which it fails.
              </span>
            </Link>
          </li>
          <li>
            <Link to="/lab">
              <strong>Lab guide</strong>
              <span>A 60-minute core session that requires no installation, and an extended path.</span>
            </Link>
          </li>
        </ol>
      </section>
    </div>
  );
}
