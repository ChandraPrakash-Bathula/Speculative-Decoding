import { Link } from "react-router-dom";
import { Tex } from "../components/Tex";

export function Lab() {
  return (
    <div className="page page-prose">
      <h1>Lab guide</h1>
      <p className="lede">
        How to run this material as a class session: what learners need beforehand, a core path
        that works without installing anything, an extended path for systems and statistics, and
        what to prepare as an instructor so a room of different laptops stays predictable.
      </p>

      <section>
        <h2>Prerequisites</h2>
        <p>
          The core path assumes only the first two items. The extended path uses all five; each
          comes with the short refresher that covers it here.
        </p>
        <dl className="lit">
          <dt>Autoregressive decoding</dt>
          <dd>
            A language model outputs a probability distribution over the next token; generation
            appends one token and repeats. Covered in Theory section 1.
          </dd>
          <dt>Greedy decoding versus sampling</dt>
          <dd>
            Greedy takes the most likely token every step and is deterministic; sampling draws
            from the distribution and is not. The Playground uses greedy; the sampling experiment
            in Theory section 4 uses sampling.
          </dd>
          <dt>Rejection sampling (extended)</dt>
          <dd>
            To draw from <Tex>{"p"}</Tex> using proposals from <Tex>{"q"}</Tex>, accept a proposal{" "}
            <Tex>{"x"}</Tex> with a probability that corrects for how over- or under-represented{" "}
            <Tex>{"x"}</Tex> is under <Tex>{"q"}</Tex>. Speculative sampling is the version that
            never throws a round away: on rejection it draws from the leftover mass{" "}
            <Tex>{"\\max(0, p - q)"}</Tex>. Theory section 4 proves it and lets learners test it.
          </dd>
          <dt>Latency versus throughput (extended)</dt>
          <dd>
            Latency is how long one request takes; throughput is how many tokens per second a
            server produces across all requests. Speculative decoding targets single-request
            latency, which is why it helps most at batch size 1.
          </dd>
          <dt>Memory-bound versus compute-bound (extended)</dt>
          <dd>
            A computation is memory-bound when moving data takes longer than doing arithmetic on
            it. Theory section 2 works through the numbers for this lab's models.
          </dd>
        </dl>
      </section>

      <section>
        <h2>Core path (about 60 minutes, no installation)</h2>
        <p>
          Everything here runs in a browser. Learners use the hosted Space, or one machine the
          instructor projects; the sampling experiment runs locally in the page.
        </p>
        <ol className="algo">
          <li>
            <strong>Read (20 min).</strong> Theory sections 1, 3, 4 and 5 (tagged Core path). Stop
            at the worked example in section 5 and have learners compute the speedup for{" "}
            <Tex>{"\\alpha = 0.6"}</Tex>, <Tex>{"\\gamma = 4"}</Tex>, <Tex>{"c = 0.2"}</Tex>{" "}
            (answer: about 1.28×).
          </li>
          <li>
            <strong>Test exactness under sampling (10 min).</strong> In Theory section 4, run both
            toy presets at 2,000 and then 200,000 trials. Question: why does the flawed sampler's
            p-value collapse as trials grow while the correct one's does not?
          </li>
          <li>
            <strong>Watch speculation (15 min).</strong> In the{" "}
            <Link to="/playground">Try it live</Link> page, watch the recorded race (level 1) and
            step through a few rounds (level 2), then press <em>Run both versions live</em> at K = 4
            if a server is available. Record large-model passes and wall-clock speedup. Question: the
            target ran several times fewer passes; why is the speedup smaller than that ratio?
          </li>
          <li>
            <strong>Interpret reference results (15 min).</strong> Walk through the instructor's
            prepared results (below) instead of a full sweep. Question: where does the measured
            curve peak, and does the model line agree?
          </li>
        </ol>
      </section>

      <section>
        <h2>Extended path (another 60 to 75 minutes, a machine with the models)</h2>
        <ol className="algo">
          <li>
            <strong>Measure the premise (10 min).</strong> Theory section 2, then the
            verification-cost benchmark in level 3 of the Try it live page. Question: up to how many tokens does one target pass stay
            flat on this machine, and how does that compare to the roofline estimate?
          </li>
          <li>
            <strong>Sweep K (20 min).</strong> Run the K sweep. Compare measured speedup to the
            model line and to the verify-pass cost ratio at each K. Question: is the gap between
            them explained by <Tex>{"c"}</Tex>, by verification cost, or by the i.i.d.
            assumption?
          </li>
          <li>
            <strong>Test the assumption properly (15 min).</strong> Theory section 6, then the
            per-position chart with its intervals and chi-square test. Question: what would you
            need to observe to claim acceptance decays with position, and does one run give you
            that?
          </li>
          <li>
            <strong>Change the model pair (20 min, optional).</strong> See the exercise below.
          </li>
        </ol>
      </section>

      <section>
        <h2>Exercise: is it the method or the configuration?</h2>
        <p>
          A single model pair on a single machine cannot tell learners which observations are
          general. Restart the backend with another pair from the same tokenizer family and
          repeat the K sweep:
        </p>
        <pre className="output">
          {`DRAFT_MODEL=Qwen/Qwen2.5-0.5B-Instruct TARGET_MODEL=Qwen/Qwen2.5-3B-Instruct \\
  uvicorn main:app          # from backend/

# or the harness, which records the pair in its output:
DRAFT_MODEL=Qwen/Qwen2.5-0.5B-Instruct TARGET_MODEL=Qwen/Qwen2.5-3B-Instruct \\
  python experiments/run_experiments.py --quick`}
        </pre>
        <p>Pairs worth comparing, all sharing the Qwen2.5 tokenizer:</p>
        <ul>
          <li>0.5B → 1.5B (default): draft one third of the target.</li>
          <li>0.5B → 3B: same draft, larger target, so <Tex>{"c"}</Tex> should fall.</li>
          <li>1.5B → 3B: a stronger but costlier draft, so <Tex>{"\\alpha"}</Tex> and{" "}
            <Tex>{"c"}</Tex> both rise.</li>
        </ul>
        <p>
          <strong>What should hold for every pair:</strong> identical outputs under greedy
          decoding; fewer target passes than tokens; a speedup that rises and then falls with K;
          speedup below the reduction in target passes. <strong>What should change:</strong>{" "}
          <Tex>{"\\hat\\alpha"}</Tex>, <Tex>{"\\hat c"}</Tex>, the best K, and whether speculation
          pays at all. Larger targets need more memory: 3B in fp16 is about 6 GB, which does not
          fit alongside a draft on an 8 GB laptop.
        </p>
      </section>

      <section>
        <h2>Hardware and time expectations</h2>
        <ul>
          <li>
            <strong>Downloads.</strong> The default pair is about 1 GB (draft) plus 3 GB (target)
            from the Hugging Face Hub, fetched on first start.
          </li>
          <li>
            <strong>Memory.</strong> Both models in fp16 need about 4 GB. 8 GB machines work but
            swap under load; 16 GB is comfortable.
          </li>
          <li>
            <strong>Speed.</strong> On a GPU or Apple Silicon a 64-token comparison takes seconds.
            On a CPU-only machine expect tens of seconds per run and several minutes for a K
            sweep. The first request after start-up is slower again while kernels warm up.
          </li>
          <li>
            <strong>Full harness.</strong> <code>run_experiments.py</code> runs 6 prompts × 6
            values of K × 3 repeats, 126 timed generations. The reference run took about 8
            minutes on an 8 GB Apple M2; expect much longer on a CPU-only machine. Use{" "}
            <code>--quick</code> (2 prompts, K in 1 and 4, 1 repeat) in class.
          </li>
        </ul>
      </section>

      <section>
        <h2>Instructor notes</h2>
        <p>
          <strong>Prepare reference results.</strong> Run the harness once on the machine you
          will present from and keep its <code>summary.txt</code>. The repository ships one such
          set from an 8 GB Apple M2 in <code>experiments/reference/</code>, with the exact
          command that produced it.
        </p>
        <p>
          <strong>Expect different machines to disagree, and use it.</strong> Because{" "}
          <Tex>{"c"}</Tex> depends on the execution environment as well as the model pair, two
          learners can see qualitatively different speedup curves from identical code. Collecting
          each table's <Tex>{"\\hat\\alpha"}</Tex> and <Tex>{"\\hat c"}</Tex> on the board makes the
          point better than any slide: <Tex>{"\\hat\\alpha"}</Tex> should agree across machines
          (it depends on the models and prompts), <Tex>{"\\hat c"}</Tex> should not.
        </p>
        <p>
          <strong>Keep conclusions proportionate to the data.</strong> A single 64-token run
          produces a few dozen rounds. Encourage learners to quote intervals, not point values,
          and to pool repeats before claiming a trend.
        </p>
      </section>
    </div>
  );
}
