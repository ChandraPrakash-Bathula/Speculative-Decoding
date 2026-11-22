import { Link } from "react-router-dom";
import { CodeBlock } from "../components/CodeBlock";

const TRANSFORMERS_CODE = `# pip install torch transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# Target model: the model whose output is wanted.
target = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
# Draft model: must share the target's tokenizer.
draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

inputs = tokenizer("Explain what a hash map is.", return_tensors="pt")

# The only change from ordinary generation is the assistant_model argument.
output = target.generate(**inputs, assistant_model=draft, max_new_tokens=64)
print(tokenizer.decode(output[0], skip_special_tokens=True))`;

const PROMPT_LOOKUP_CODE = `# No draft model: candidate tokens are copied from n-grams in the prompt.
# Most effective when the output repeats the input, as in summarisation,
# code editing, or question answering over a document.
output = target.generate(**inputs, prompt_lookup_num_tokens=10, max_new_tokens=64)`;

const VLLM_CODE = `# pip install vllm   (requires a supported GPU)
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",            # target model
    speculative_config={
        "model": "Qwen/Qwen2.5-0.5B-Instruct",     # draft model
        "num_speculative_tokens": 4,               # K, proposals per round
    },
)
out = llm.generate(["Explain what a hash map is."], SamplingParams(max_tokens=64))
print(out[0].outputs[0].text)`;

const VLLM_SERVE_CODE = `vllm serve Qwen/Qwen2.5-1.5B-Instruct \\
  --speculative-config '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}'`;

const LLAMACPP_CODE = `# target model with -m, draft model with -md (GGUF files sharing a tokenizer)
llama-server -m qwen2.5-1.5b-instruct-q8_0.gguf \\
             -md qwen2.5-0.5b-instruct-q8_0.gguf \\
             --draft-max 8 --draft-min 1`;

export function UseIt() {
  return (
    <div className="page page-prose">
      <h1>Using speculative decoding in practice</h1>
      <p className="lede">
        Speculative decoding is built into the widely used inference libraries, so applying it
        requires no implementation: one chooses a draft model and enables the feature. This page
        shows the configuration for three common tools and sets out how to judge whether it will
        reduce latency in a particular setting.
      </p>

      <section>
        <h2>Requirements</h2>
        <ol className="algo">
          <li>
            <strong>A target model</strong>, the model whose output is wanted. Its output is not
            affected.
          </li>
          <li>
            <strong>A draft model that shares the target's tokenizer.</strong> Proposals can only be
            verified if both models segment text into the same tokens. In practice the draft is a
            smaller member of the same model family, for example Qwen2.5-0.5B for Qwen2.5-7B, or
            Llama 3.2 1B for Llama 3.1 8B.
          </li>
          <li>
            <strong>One configuration option</strong>, shown below for each tool.
          </li>
        </ol>
      </section>

      <section>
        <h2>Hugging Face Transformers</h2>
        <p>
          This is the code path used throughout this site (Wolf et al., 2020). The only change from
          ordinary generation is the <code>assistant_model</code> argument.
        </p>
        <CodeBlock label="Python · Transformers" code={TRANSFORMERS_CODE} />
        <p>
          When no suitable draft model is available, Transformers also supports{" "}
          <em>prompt lookup decoding</em> (Saxena, 2023), which proposes tokens by matching n-grams
          already present in the prompt. It requires no second model and is most effective when the
          output reuses the input.
        </p>
        <CodeBlock label="Python · Transformers, without a draft model" code={PROMPT_LOOKUP_CODE} />
      </section>

      <section>
        <h2>vLLM</h2>
        <p>
          vLLM is a serving engine designed for high-throughput inference (Kwon et al., 2023). The
          draft model and K are passed through <code>speculative_config</code>.
        </p>
        <CodeBlock label="Python · vLLM" code={VLLM_CODE} />
        <CodeBlock label="Command line · vLLM OpenAI-compatible server" code={VLLM_SERVE_CODE} />
      </section>

      <section>
        <h2>llama.cpp</h2>
        <p>
          llama.cpp runs quantised models on commodity hardware (ggml-org, 2023). The draft model is
          supplied with <code>-md</code>.
        </p>
        <CodeBlock label="Command line · llama.cpp" code={LLAMACPP_CODE} />
        <p className="panel-note">
          Option names change between releases of these tools; recent llama.cpp builds, for example,
          also accept <code>--spec-draft-n-max</code>. If an option is rejected, consult{" "}
          <code>--help</code> for the installed version.
        </p>
      </section>

      <section>
        <h2>When it is likely to help</h2>
        <div className="checklist-grid">
          <div className="checklist checklist-good">
            <h3>Conditions that favour speculation</h3>
            <ul>
              <li>Small batch sizes, such as a single interactive user or a local application.</li>
              <li>
                A draft model that is much cheaper per step than the target, typically with 5 to 20
                times fewer parameters.
              </li>
              <li>
                Predictable output, such as code, structured responses, or text that repeats the
                prompt.
              </li>
              <li>A target model large enough that each pass is limited by memory bandwidth.</li>
            </ul>
          </div>
          <div className="checklist checklist-bad">
            <h3>Conditions that work against it</h3>
            <ul>
              <li>
                Large batches, where the hardware is already compute-bound and verifying extra tokens
                is no longer nearly free.
              </li>
              <li>
                Draft and target models close in size. The pair used on this site (0.5B and 1.5B)
                did not produce a consistent speedup on either an Apple M2 laptop or an NVIDIA T4
                GPU, because a draft step cost between a quarter and nearly all of a target step.
              </li>
              <li>Highly varied or creative text, where most proposals are rejected.</li>
              <li>A draft model with a different tokenizer from the target.</li>
            </ul>
          </div>
        </div>
      </section>

      <section>
        <h2>Choosing K</h2>
        <ul>
          <li>
            <strong>Begin with K between 3 and 5.</strong> Most configurations reach their best
            speedup in this range.
          </li>
          <li>
            <strong>Increase K</strong> when most proposals are accepted, visible in the Playground as
            long runs of accepted tokens.
          </li>
          <li>
            <strong>Decrease K</strong> when most rounds end at the first or second proposal; further
            proposals are discarded and add cost.
          </li>
          <li>
            <strong>Measure on the target configuration.</strong> The best K depends on the models,
            the text and the hardware. Level 3 of the Playground includes a sweep over K.
          </li>
        </ul>
      </section>

      <section>
        <h2>The guarantee</h2>
        <p className="callout">
          For any draft model and any K, the target model's output is unchanged. With greedy
          decoding the text is identical token for token; with sampling, the output follows the
          target model's distribution exactly (Leviathan et al., 2023; Chen et al., 2023). The{" "}
          <Link to="/theory">Theory</Link> page proves this and includes an experiment that tests it.
        </p>
      </section>

      <section className="refs">
        <h2>References</h2>
        <ul className="apa">
          <li>
            Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., &amp; Jumper, J. (2023).{" "}
            <em>Accelerating large language model decoding with speculative sampling</em>{" "}
            (arXiv:2302.01318). arXiv. https://doi.org/10.48550/arXiv.2302.01318
          </li>
          <li>
            ggml-org. (2023). <em>llama.cpp</em> [Computer software]. GitHub.
            https://github.com/ggml-org/llama.cpp
          </li>
          <li>
            Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H.,
            &amp; Stoica, I. (2023). Efficient memory management for large language model serving
            with PagedAttention. In <em>Proceedings of the 29th Symposium on Operating Systems
            Principles</em> (pp. 611–626). Association for Computing Machinery.
            https://doi.org/10.1145/3600006.3613165
          </li>
          <li>
            Leviathan, Y., Kalman, M., &amp; Matias, Y. (2023). Fast inference from transformers via
            speculative decoding. <em>Proceedings of Machine Learning Research, 202</em>,
            19274–19286. https://proceedings.mlr.press/v202/leviathan23a.html
          </li>
          <li>
            Saxena, A. (2023). <em>Prompt lookup decoding</em> [Computer software]. GitHub.
            https://github.com/apoorvumang/prompt-lookup-decoding
          </li>
          <li>
            Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T.,
            Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y.,
            Plu, J., Xu, C., Le Scao, T., Gugger, S., . . . Rush, A. (2020). Transformers:
            State-of-the-art natural language processing. In Q. Liu &amp; D. Schlangen (Eds.),{" "}
            <em>Proceedings of the 2020 Conference on Empirical Methods in Natural Language
            Processing: System Demonstrations</em> (pp. 38–45). Association for Computational
            Linguistics. https://doi.org/10.18653/v1/2020.emnlp-demos.6
          </li>
        </ul>
      </section>

      <div className="page-cta next-steps">
        <Link className="btn btn-primary" to="/playground">
          Try it live
        </Link>
        <Link className="btn btn-ghost" to="/theory">
          The theory
        </Link>
      </div>
    </div>
  );
}
