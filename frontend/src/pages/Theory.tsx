import { Link } from "react-router-dom";
import { Tex } from "../components/Tex";
import { SamplingLab } from "../components/SamplingLab";

function Core() {
  return <span className="path-tag path-core">Core path</span>;
}

function Advanced() {
  return <span className="path-tag path-advanced">Advanced path</span>;
}

export function Theory() {
  return (
    <div className="page page-prose">
      <h1>The theory</h1>
      <p className="lede">
        Speculative decoding is an <em>exact</em> acceleration method: it changes how many
        expensive forward passes you need, not what the model outputs. This page builds that claim
        up from the sampling rule, derives the speedup model, then states what has changed since
        the original 2023 papers.
      </p>
      <p className="panel-note">
        Sections tagged <Core /> make up the conceptual path for a first session. Sections tagged{" "}
        <Advanced /> add the systems and statistics detail. The{" "}
        <Link to="/lab">Lab guide</Link> lays out both paths with timings and prerequisites.
      </p>

      <section>
        <h2>
          1. Why decoding is slow in the first place <Core />
        </h2>
        <p>
          Generating <Tex>{"n"}</Tex> tokens autoregressively takes <Tex>{"n"}</Tex> sequential
          forward passes through the target model, because each token depends on the one before
          it. At batch size 1, each of those passes reads every weight of the model from memory to
          produce a single token, so the hardware spends most of the pass waiting on memory, not
          doing arithmetic. Speculative decoding puts that idle arithmetic to work: it lets one
          pass score several candidate tokens at once.
        </p>
      </section>

      <section>
        <h2>
          2. Why scoring K tokens costs about as much as scoring one <Advanced />
        </h2>
        <p>
          The whole method rests on this premise, so it is worth seeing why it holds and when it
          stops holding.
        </p>
        <p>
          <strong>What a pass reads.</strong> A decoding step does not reprocess the prompt. The
          attention keys and values of every earlier token are kept in a <em>KV cache</em>, so a
          pass only computes the new positions. What it cannot avoid is reading the weights:
          every new position multiplies against every weight matrix. For Qwen2.5-1.5B in fp16
          that is about <Tex>{"1.54 \\times 10^9 \\times 2 \\text{ bytes} \\approx 3.1"}</Tex> GB
          per pass. The KV cache is small by comparison: with 28 layers and 2 grouped key/value
          heads of width 128, one token's cache entry is about 28 KB, so even a 1,000-token
          context adds only about 28 MB of reads.
        </p>
        <p>
          <strong>Arithmetic intensity.</strong> Scoring <Tex>{"n"}</Tex> positions costs about{" "}
          <Tex>{"2Nn"}</Tex> floating-point operations for a model with <Tex>{"N"}</Tex>{" "}
          parameters, against <Tex>{"2N"}</Tex> bytes of weight traffic. The ratio,
        </p>
        <Tex display>{"\\text{intensity} \\;\\approx\\; \\frac{2Nn}{2N} \\;=\\; n \\ \\text{FLOP/byte},"}</Tex>
        <p>
          grows with the number of positions scored in one pass, while the bytes do not. A device
          whose peak compute is <Tex>{"F"}</Tex> FLOP/s and memory bandwidth <Tex>{"B"}</Tex>{" "}
          bytes/s stays memory-bound until intensity reaches its ridge point (Williams et al., 2009),{" "}
          <Tex>{"F/B"}</Tex>. Below that point, adding positions adds arithmetic that the
          hardware was going to sit idle for anyway, and the pass takes about as long as reading
          the weights.
        </p>
        <p>
          <strong>A worked example on a laptop.</strong> An Apple M2 has roughly 100 GB/s of
          memory bandwidth and roughly 3.6 TFLOP/s of GPU compute, a ridge point near 36
          FLOP/byte. Reading 3.1 GB of weights takes at least 31 ms. The arithmetic for one token,
          about 3.1 GFLOP, takes under 1 ms at peak. Scoring <Tex>{"K+1 = 5"}</Tex> positions
          raises that to about 4 to 5 ms, still well under the 31 ms the weights take to arrive.
          So in this idealised roofline picture a 5-token verification pass costs about the same
          as a 1-token pass, and the same holds until roughly 36 positions. (For comparison, an
          A100's ridge point is about 312 TFLOP/s ÷ 2 TB/s ≈ 156 FLOP/byte.)
        </p>
        <p>
          <strong>Where the premise weakens.</strong>
        </p>
        <ul>
          <li>
            <strong>Large batches.</strong> Serving <Tex>{"b"}</Tex> requests at once already
            multiplies intensity by <Tex>{"b"}</Tex>. Once{" "}
            <Tex>{"b\\,(K+1)"}</Tex> passes the ridge point, the pass becomes compute-bound and
            verification cost grows with <Tex>{"K"}</Tex>.
          </li>
          <li>
            <strong>Small models.</strong> For models this small, fixed per-pass costs (kernel
            launches, framework dispatch, Python) are a large share of a pass. They are also flat
            in <Tex>{"n"}</Tex>, which helps verification, but they make each <em>draft</em> pass
            disproportionately expensive, which pushes <Tex>{"c"}</Tex> up.
          </li>
          <li>
            <strong>Real kernels.</strong> Attention over a long cache, and kernels that never
            reach peak bandwidth or peak compute, move the actual crossover away from the
            idealised one.
          </li>
        </ul>
        <p className="callout">
          <strong>Measure it rather than trust it.</strong> Level 3 of the Playground (Try it live) times a single target
          pass over 1, 2, 3, 5, 9, 17 and 33 tokens on your hardware, and every run reports the
          measured cost of a verification pass relative to a 1-token pass. If that ratio is near
          1, the premise holds on your machine; if it climbs with <Tex>{"K"}</Tex>, the speedup
          model below over-predicts.
        </p>
      </section>

      <section>
        <h2>
          3. The algorithm <Core />
        </h2>
        <p>
          Write <Tex>{"p(\\cdot \\mid x_{<t})"}</Tex> for the target model's next-token
          distribution and <Tex>{"q(\\cdot \\mid x_{<t})"}</Tex> for the draft's. One round of
          speculation, with speculation length <Tex>{"\\gamma = K"}</Tex>:
        </p>
        <ol className="algo">
          <li>
            <strong>Draft.</strong> Sample <Tex>{"\\gamma"}</Tex> tokens autoregressively from the
            small model: <Tex>{"\\hat{x}_i \\sim q(\\cdot \\mid x_{<t}, \\hat{x}_{<i})"}</Tex>.
            This costs <Tex>{"\\gamma"}</Tex> cheap forward passes.
          </li>
          <li>
            <strong>Verify.</strong> Run the target model <em>once</em> over the whole speculated
            block, obtaining <Tex>{"p(\\cdot \\mid x_{<t}, \\hat{x}_{<i})"}</Tex> for every{" "}
            <Tex>{"i = 1 \\ldots \\gamma+1"}</Tex> in parallel.
          </li>
          <li>
            <strong>Accept.</strong> Walk the block left to right, accepting <Tex>{"\\hat{x}_i"}</Tex>{" "}
            with probability
            <Tex display>
              {"\\min\\!\\left(1,\\ \\frac{p(\\hat{x}_i \\mid x_{<t}, \\hat{x}_{<i})}{q(\\hat{x}_i \\mid x_{<t}, \\hat{x}_{<i})}\\right)"}
            </Tex>
          </li>
          <li>
            <strong>Correct or continue.</strong> At the first rejection, discard that token and
            every draft token after it, and resample from the <em>residual</em> distribution
            <Tex display>
              {"p'(x) \\;=\\; \\frac{\\max\\!\\left(0,\\ p(x) - q(x)\\right)}{\\sum_{x'} \\max\\!\\left(0,\\ p(x') - q(x')\\right)}"}
            </Tex>
            If instead all <Tex>{"\\gamma"}</Tex> drafts are accepted, the verification pass has
            already produced <Tex>{"p(\\cdot \\mid x_{<t+\\gamma})"}</Tex>, so one extra token is
            sampled from it at no additional cost.
          </li>
        </ol>
        <p className="callout">
          Either way, <strong>a round always emits at least one token</strong>, so the loop cannot
          stall, no matter how bad the draft model is.
        </p>
      </section>

      <section>
        <h2>
          4. Why the output distribution is unchanged <Core />
        </h2>
        <p>
          The acceptance rule above is ordinary rejection sampling arranged so the marginal
          distribution of each emitted token is exactly <Tex>{"p"}</Tex>. Sketch: a token{" "}
          <Tex>{"x"}</Tex> is emitted either by being drafted and accepted, with probability{" "}
          <Tex>{"q(x)\\min(1, p(x)/q(x)) = \\min(q(x), p(x))"}</Tex>, or by being drawn from the
          residual after a rejection, which happens with total probability{" "}
          <Tex>{"\\sum_{x'}\\max(0, p(x')-q(x'))"}</Tex> and contributes{" "}
          <Tex>{"\\max(0, p(x)-q(x))"}</Tex> to token <Tex>{"x"}</Tex>. Adding the two paths:
        </p>
        <Tex display>{"\\min(q(x), p(x)) + \\max(0,\\ p(x) - q(x)) \\;=\\; p(x)"}</Tex>
        <p>
          which holds in both cases (<Tex>{"q(x) \\ge p(x)"}</Tex> and{" "}
          <Tex>{"q(x) < p(x)"}</Tex>). So speculative sampling is <strong>exact</strong>, not an
          approximation. The draft model influences throughput only. This is the result of
          Leviathan et al. (2023) and, independently, Chen et al. (2023).
        </p>
        <p>
          The guarantee is about <em>distributions</em>, so a single sampled run cannot show it.
          The experiment below repeats one speculation step thousands of times and compares the
          histogram of emitted tokens against <Tex>{"p"}</Tex>.
        </p>

        <SamplingLab />

        <p>
          The Playground runs both models greedily (<Tex>{"\\arg\\max"}</Tex>), the deterministic
          special case: acceptance reduces to "did the draft's choice match the target's choice,"
          and a rejection is repaired with the target's own choice. There the distribution
          collapses to a single sequence, which is why the Playground can check exactness by
          comparing texts <em>character for character</em> on every run.
        </p>
        <p>
          <strong>One honest caveat about floating point.</strong> The guarantee holds in exact
          arithmetic. The models here run in 16-bit floats, and a verification pass that scores{" "}
          <Tex>{"K+1"}</Tex> tokens at once rounds slightly differently from a pass that scores
          one. When the target is almost exactly tied between two tokens, the two runs can break
          the tie in opposite directions and the texts part ways from that point. In this lab's
          reference run that happened on one prompt out of six, where the two candidates
          (" of" and " casting") scored 22.500 and 22.484, a single fp16 rounding step apart. The
          experiment harness finds the split point of every mismatch and fails its exactness check
          if any gap is larger than a rounding-level tie.
        </p>
      </section>

      <section>
        <h2>
          5. How much faster, step by step <Core />
        </h2>
        <p>
          The classic speedup model needs two quantities: the acceptance rate{" "}
          <Tex>{"\\alpha"}</Tex>, the probability that one draft token is accepted, and the cost
          ratio <Tex>{"c"}</Tex>, the time of one draft step as a fraction of one target pass. It
          then makes one simplifying assumption: every draft token is accepted independently with
          the same probability <Tex>{"\\alpha"}</Tex> (the i.i.d. assumption, examined in section
          6).
        </p>
        <p>
          <strong>Step 1: how many drafts survive.</strong> Let <Tex>{"N"}</Tex> be the number of
          drafts accepted in a round. The first <Tex>{"i"}</Tex> drafts all survive with
          probability <Tex>{"\\alpha^i"}</Tex>, so
        </p>
        <Tex display>{"P(N \\ge i) \\;=\\; \\alpha^i \\qquad (i = 1, \\ldots, \\gamma)."}</Tex>
        <p>
          <strong>Step 2: tokens per round.</strong> A round emits the <Tex>{"N"}</Tex> accepted
          drafts plus one token from the target. For a count, the expectation is the sum of its
          tail probabilities, <Tex>{"\\mathbb{E}[N] = \\sum_{i=1}^{\\gamma} P(N \\ge i)"}</Tex>, so
        </p>
        <Tex display>
          {"\\mathbb{E}[N + 1] \\;=\\; 1 + \\alpha + \\alpha^2 + \\cdots + \\alpha^\\gamma \\;=\\; \\frac{1 - \\alpha^{\\gamma+1}}{1-\\alpha},"}
        </Tex>
        <p>a finite geometric series.</p>
        <p>
          <strong>Step 3: cost per round.</strong> Measure cost in units of one ordinary target
          pass. A round runs <Tex>{"\\gamma"}</Tex> draft steps at <Tex>{"c"}</Tex> each, plus one
          verification pass. Section 2 is what lets that verification pass count as 1 even though
          it scores <Tex>{"\\gamma+1"}</Tex> positions. So a round costs{" "}
          <Tex>{"\\gamma c + 1"}</Tex>.
        </p>
        <p>
          <strong>Step 4: divide.</strong> Ordinary decoding produces one token per unit of cost.
          Speculation produces <Tex>{"\\mathbb{E}[N+1]"}</Tex> tokens per{" "}
          <Tex>{"\\gamma c + 1"}</Tex> units, so the expected speedup is
        </p>
        <Tex display>
          {"\\text{Speedup}(\\alpha, \\gamma, c) \\;=\\; \\frac{1 - \\alpha^{\\gamma+1}}{(1-\\alpha)\\,(\\gamma c + 1)}"}
        </Tex>
        <p>
          <strong>Worked example.</strong> With <Tex>{"\\alpha = 0.8"}</Tex>,{" "}
          <Tex>{"\\gamma = 4"}</Tex> and <Tex>{"c = 0.1"}</Tex>: a round emits{" "}
          <Tex>{"(1 - 0.8^5)/0.2 = 3.36"}</Tex> tokens on average and costs{" "}
          <Tex>{"4 \\times 0.1 + 1 = 1.4"}</Tex> passes, a speedup of{" "}
          <Tex>{"3.36 / 1.4 = 2.4\\times"}</Tex>. The same <Tex>{"\\alpha"}</Tex> with a slower
          draft, <Tex>{"c = 0.4"}</Tex>, costs 2.6 passes per round and the speedup falls to{" "}
          <Tex>{"1.29\\times"}</Tex>, even though the number of target passes is identical.
        </p>
        <p>
          <strong>Sanity checks.</strong> With <Tex>{"\\alpha = 0"}</Tex> every round yields one
          token for <Tex>{"\\gamma c + 1"}</Tex> units of cost, a slowdown. With{" "}
          <Tex>{"c = 0"}</Tex> the speedup is just the expected tokens per round. The numerator
          saturates as <Tex>{"\\gamma"}</Tex> grows (you cannot accept more than the draft gets
          right) while the denominator keeps growing linearly, which is why speedup versus{" "}
          <Tex>{"K"}</Tex> rises, peaks, and then declines.
        </p>

        <h3>
          Reading α and c off a real run <Advanced />
        </h3>
        <p>
          <strong>What α is.</strong> Under sampling, the expected acceptance at one position is{" "}
          <Tex>{"\\sum_x \\min(p(x), q(x)) = 1 - \\mathrm{TV}(p, q)"}</Tex>, one minus the total
          variation distance between the two distributions; the experiment above prints it. Under
          greedy decoding it is the probability that the two models' top choices agree.
        </p>
        <p>
          <strong>Estimating α correctly.</strong> The tempting estimate, accepted drafts divided
          by proposed drafts, is biased low. After the first rejection the remaining drafts are
          discarded without ever being evaluated, so counting them as failures adds failures the
          target never observed. The maximum-likelihood estimate under the model counts only what
          was evaluated:
        </p>
        <Tex display>
          {"\\hat\\alpha \\;=\\; \\frac{\\text{accepted}}{\\text{accepted} + \\text{rounds that ended in a rejection}}."}
        </Tex>
        <p>
          The gap is not small: at a true <Tex>{"\\alpha = 0.8"}</Tex> and{" "}
          <Tex>{"\\gamma = 4"}</Tex>, accepted ÷ proposed averages about 0.59. The Playground
          reports <Tex>{"\\hat\\alpha"}</Tex> this way and shows the share of drafts kept as a
          separate number.
        </p>
        <p>
          <strong>What c depends on.</strong> <Tex>{"c"}</Tex> is the measured time of one draft
          step divided by the measured time of one target pass. It is not a constant of the
          algorithm, and it is not a property of the hardware alone. It depends on the{" "}
          <em>model pair</em> (a smaller draft is cheaper relative to the same target){" "}
          <em>and</em> on the <em>execution environment</em>{" "}
          (device, precision, kernels, framework overhead, batch size, memory pressure). That is
          why the Playground measures it on every run, and why a figure measured on one
          configuration does not transfer to another.
        </p>
      </section>

      <section>
        <h2>
          6. The assumption worth testing <Advanced />
        </h2>
        <p>
          The i.i.d. assumption says every draft position is accepted with the same probability,
          independently of the others. The Playground's per-position chart is a direct, if
          partial, test of it.
        </p>
        <p>
          <strong>What the chart measures.</strong> Position <Tex>{"i"}</Tex> is only evaluated
          when positions <Tex>{"1, \\ldots, i-1"}</Tex> were all accepted. So each bar is a{" "}
          <em>conditional</em> rate, <Tex>{"P(\\text{accept } i \\mid \\text{reached } i)"}</Tex>,
          and under the i.i.d. model every bar should equal the same <Tex>{"\\alpha"}</Tex>.
        </p>
        <p>
          <strong>Reading it with finite samples.</strong> Later positions are reached by fewer
          rounds, so their bars rest on less evidence. Each bar carries a 95% Wilson interval, and
          the chart reports a chi-square test of the hypothesis that all positions share one rate.
          A run of 20 rounds that reads 100% at position 1 is consistent with a true rate as low
          as about 84%. Two bars whose intervals overlap heavily are not evidence of a difference,
          and a pattern like 1.00, 0.88, 1.00, 0.60 from a few dozen rounds is suggestive at most:
          it is not monotone, and the intervals are wide. Pool rounds across prompts and repeats
          (the experiment harness does this) before drawing a conclusion.
        </p>
        <p>
          <strong>What a difference would and would not show.</strong> If the test rejects
          homogeneity, acceptance is <em>position-dependent</em>: the "identically distributed"
          half of the assumption fails. That alone does not establish statistical{" "}
          <em>dependence</em> between acceptance events, and these data cannot separate the two,
          because a position is only ever observed after every earlier one succeeded. Mixing also
          matters: if some rounds are easy (high <Tex>{"\\alpha"}</Tex>) and others hard, the
          rounds that reach late positions are disproportionately easy ones, so pooled conditional
          rates can <em>rise</em> with position even when each round is perfectly i.i.d. A falling
          curve is the classic story (the draft conditions on more of its own guesses); a flat or
          rising one is also possible, and both are informative about where Equation (1) will
          over- or under-predict.
        </p>
      </section>

      <section>
        <h2>
          7. What changed after 2023 <Core />
        </h2>
        <p>
          The original formulation needs a <em>separate, independently trained</em> draft model that
          shares the target's tokenizer, a real deployment burden. Most subsequent work attacks
          either <Tex>{"\\alpha"}</Tex> (accept more) or <Tex>{"c"}</Tex> (draft cheaper), often
          by eliminating the second model entirely.
        </p>
        <dl className="lit">
          <dt>Medusa (Cai et al., 2024)</dt>
          <dd>
            Attaches several extra decoding heads to the target model, each predicting a token
            further ahead. A tree of their joint top-<Tex>{"k"}</Tex> candidates is verified in one
            pass with tree attention. No separate model, and the heads train cheaply on a frozen
            backbone.
          </dd>

          <dt>EAGLE, EAGLE-2 and EAGLE-3 (Li et al., 2024a, 2024b, 2025)</dt>
          <dd>
            Drafts at the <em>feature</em> level: a single small layer predicts the target's own
            next hidden state from its current one plus the token just chosen, and the target's
            lm_head reads a token off the prediction. EAGLE-2 reshapes the draft tree per step
            using the draft's confidence; EAGLE-3 trains the head on its own multi-step
            predictions ("training-time test").
          </dd>

          <dt>Lookahead decoding (Fu et al., 2024)</dt>
          <dd>
            Removes the draft model altogether: it maintains n-gram continuations generated by
            Jacobi iteration and verifies them in the same pass, trading draft cost for extra
            target-side parallel work. Attractive when no aligned small model exists.
          </dd>

          <dt>Self-speculative decoding (Zhang et al., 2024)</dt>
          <dd>
            The target model drafts for itself by skipping a subset of its own layers, so there is
            no second checkpoint to load, serve, or keep aligned, at the cost of a draft whose
            quality you cannot tune independently.
          </dd>

          <dt>SpecInfer and tree-based verification (Miao et al., 2024)</dt>
          <dd>
            Proposes a <em>tree</em> of candidate continuations rather than one chain, so a single
            verification pass can rescue a round that a linear draft would have lost at position 1.
            Raises expected accepted length per target pass at the cost of more draft compute.
          </dd>

          <dt>Online speculative decoding (Liu et al., 2024)</dt>
          <dd>
            Continuously fine-tunes the draft on the live query distribution, so{" "}
            <Tex>{"\\alpha"}</Tex> climbs as the draft specialises to the traffic actually being
            served, turning the acceptance rate into something you operate rather than inherit.
          </dd>
        </dl>
        <p>
          This playground deliberately implements the plain 2023 algorithm with an off-the-shelf
          draft model, because it is the variant Transformers exposes through{" "}
          <code>assistant_model</code>, which keeps every number on the playground a direct
          measurement of a stock library path rather than of a bespoke reimplementation.
        </p>
      </section>

      <section>
        <h2>
          8. When it does not help <Core />
        </h2>
        <ul>
          <li>
            <strong>Large batches.</strong> The free capacity speculative decoding exploits exists
            because batch-1 decoding is bandwidth bound (section 2). At high batch sizes the
            target pass is already compute-saturated, and verifying <Tex>{"K"}</Tex> extra
            positions stops being nearly free.
          </li>
          <li>
            <strong>Low acceptance.</strong> If <Tex>{"\\alpha"}</Tex> is small, nearly every round
            collapses to one token while still paying <Tex>{"\\gamma c"}</Tex> of draft cost, and
            the formula above drops below 1, a real slowdown.
          </li>
          <li>
            <strong>Expensive drafting.</strong> If the draft is not much cheaper than the target
            on your setup (high <Tex>{"c"}</Tex>, common for small models on laptops where
            per-pass overhead dominates), fewer target passes do not buy proportionally less time.
          </li>
          <li>
            <strong>Mismatched vocabularies.</strong> The vanilla algorithm requires the draft and
            target to share a tokenizer; crossing tokenizers needs the universal-assisted-decoding
            machinery and costs alignment overhead.
          </li>
        </ul>
      </section>

      <section className="refs">
        <h2>References</h2>
        <ul className="apa">
          <li>
            Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., &amp; Dao, T. (2024). Medusa:
            Simple LLM inference acceleration framework with multiple decoding heads.{" "}
            <em>Proceedings of Machine Learning Research, 235</em>, 5209–5235.
            https://proceedings.mlr.press/v235/cai24b.html
          </li>
          <li>
            Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., &amp; Jumper, J. (2023).{" "}
            <em>Accelerating large language model decoding with speculative sampling</em>{" "}
            (arXiv:2302.01318). arXiv. https://doi.org/10.48550/arXiv.2302.01318
          </li>
          <li>
            Fu, Y., Bailis, P., Stoica, I., &amp; Zhang, H. (2024). Break the sequential dependency of
            LLM inference using lookahead decoding.{" "}
            <em>Proceedings of Machine Learning Research, 235</em>, 14060–14079.
            https://proceedings.mlr.press/v235/fu24a.html
          </li>
          <li>
            Leviathan, Y., Kalman, M., &amp; Matias, Y. (2023). Fast inference from transformers via
            speculative decoding. <em>Proceedings of Machine Learning Research, 202</em>,
            19274–19286. https://proceedings.mlr.press/v202/leviathan23a.html
          </li>
          <li>
            Li, Y., Wei, F., Zhang, C., &amp; Zhang, H. (2024a). EAGLE: Speculative sampling requires
            rethinking feature uncertainty. <em>Proceedings of Machine Learning Research, 235</em>,
            28935–28948. https://proceedings.mlr.press/v235/li24bt.html
          </li>
          <li>
            Li, Y., Wei, F., Zhang, C., &amp; Zhang, H. (2024b). EAGLE-2: Faster inference of language
            models with dynamic draft trees. In Y. Al-Onaizan, M. Bansal, &amp; Y.-N. Chen (Eds.),{" "}
            <em>Proceedings of the 2024 Conference on Empirical Methods in Natural Language
            Processing</em> (pp. 7421–7432). Association for Computational Linguistics.
            https://doi.org/10.18653/v1/2024.emnlp-main.422
          </li>
          <li>
            Li, Y., Wei, F., Zhang, C., &amp; Zhang, H. (2025). EAGLE-3: Scaling up inference
            acceleration of large language models via training-time test.{" "}
            <em>Advances in Neural Information Processing Systems, 38</em>.
            https://proceedings.neurips.cc/paper_files/paper/2025/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html
          </li>
          <li>
            Liu, X., Hu, L., Bailis, P., Cheung, A., Deng, Z., Stoica, I., &amp; Zhang, H. (2024).
            Online speculative decoding. <em>Proceedings of Machine Learning Research, 235</em>,
            31131–31146. https://proceedings.mlr.press/v235/liu24y.html
          </li>
          <li>
            Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A.,
            Yang, L., Shi, X., Shi, C., Chen, Z., Arfeen, D., Abhyankar, R., &amp; Jia, Z. (2024).
            SpecInfer: Accelerating large language model serving with tree-based speculative
            inference and verification. In <em>Proceedings of the 29th ACM International Conference
            on Architectural Support for Programming Languages and Operating Systems, Volume 3</em>{" "}
            (pp. 932–949). Association for Computing Machinery. https://doi.org/10.1145/3620666.3651335
          </li>
          <li>
            Williams, S., Waterman, A., &amp; Patterson, D. (2009). Roofline: An insightful visual
            performance model for multicore architectures. <em>Communications of the ACM, 52</em>(4),
            65–76. https://doi.org/10.1145/1498765.1498785
          </li>
          <li>
            Zhang, J., Wang, J., Li, H., Shou, L., Chen, K., Chen, G., &amp; Mehrotra, S. (2024). Draft
            &amp; verify: Lossless large language model acceleration via self-speculative decoding. In
            L.-W. Ku, A. Martins, &amp; V. Srikumar (Eds.),{" "}
            <em>Proceedings of the 62nd Annual Meeting of the Association for Computational
            Linguistics (Volume 1: Long Papers)</em> (pp. 11263–11282). Association for Computational
            Linguistics. https://doi.org/10.18653/v1/2024.acl-long.607
          </li>
        </ul>
      </section>

      <div className="page-cta">
        <Link className="btn btn-primary" to="/playground">
          Now measure it yourself →
        </Link>
      </div>
    </div>
  );
}
