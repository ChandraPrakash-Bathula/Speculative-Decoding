import { Link } from "react-router-dom";
import { CodeBlock } from "../components/CodeBlock";

const TRANSFORMERS_CODE = `# pip install torch transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# The big model: the one whose answers you want.
big = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
# The small model: does the guessing. Must use the same tokenizer as the big one.
small = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

inputs = tokenizer("Explain what a hash map is.", return_tensors="pt")

# The only change from normal generation is assistant_model=small.
output = big.generate(**inputs, assistant_model=small, max_new_tokens=64)
print(tokenizer.decode(output[0], skip_special_tokens=True))`;

const PROMPT_LOOKUP_CODE = `# No small model at all: guess by copying from the prompt itself.
# Works well when the answer repeats parts of the input
# (summaries, editing code, answering questions about a document).
output = big.generate(**inputs, prompt_lookup_num_tokens=10, max_new_tokens=64)`;

const VLLM_CODE = `# pip install vllm   (needs an NVIDIA GPU)
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",          # big model
    speculative_config={
        "model": "Qwen/Qwen2.5-0.5B-Instruct",   # small model
        "num_speculative_tokens": 4,             # K: guesses per round
    },
)
out = llm.generate(["Explain what a hash map is."], SamplingParams(max_tokens=64))
print(out[0].outputs[0].text)`;

const VLLM_SERVE_CODE = `vllm serve Qwen/Qwen2.5-1.5B-Instruct \\
  --speculative-config '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}'`;

const LLAMACPP_CODE = `# big model with -m, small model with -md (both GGUF files, same tokenizer)
llama-server -m qwen2.5-1.5b-instruct-q8_0.gguf \\
             -md qwen2.5-0.5b-instruct-q8_0.gguf \\
             --draft-max 8 --draft-min 1`;

export function UseIt() {
  return (
    <div className="page page-prose">
      <h1>Use it yourself</h1>
      <p className="lede">
        Speculative decoding is already built into the popular tools. You do not implement anything:
        you pick a small model and switch it on. This page shows how, and how to tell whether it
        will actually make <em>your</em> setup faster.
      </p>

      <section>
        <h2>The 3 things you need</h2>
        <ol className="algo">
          <li>
            <strong>A big model</strong>: the one whose answers you want. Its answers do not change
            at all.
          </li>
          <li>
            <strong>A small model from the same family</strong>: it must split text into tokens the
            same way (the same <em>tokenizer</em>), or its guesses cannot be checked. In practice
            this means a smaller size of the same model, for example Qwen2.5-0.5B for Qwen2.5-7B, or
            Llama-3.2-1B for Llama-3.1-8B.
          </li>
          <li>
            <strong>One setting turned on</strong>, shown below for each tool.
          </li>
        </ol>
      </section>

      <section>
        <h2>In Python with Hugging Face Transformers</h2>
        <p>
          This is exactly what this website runs. The only difference from normal generation is one
          argument, <code>assistant_model</code>.
        </p>
        <CodeBlock label="Python · Transformers" code={TRANSFORMERS_CODE} />
        <p>
          <strong>Do not have a small model?</strong> Transformers can also guess by copying
          stretches of the prompt, called <em>prompt lookup decoding</em>. It needs no second model
          and helps most when the answer reuses the input.
        </p>
        <CodeBlock label="Python · Transformers, no small model" code={PROMPT_LOOKUP_CODE} />
      </section>

      <section>
        <h2>On a GPU server with vLLM</h2>
        <p>
          vLLM is a popular engine for serving models to many users. It takes the small model and K
          through <code>speculative_config</code>.
        </p>
        <CodeBlock label="Python · vLLM" code={VLLM_CODE} />
        <CodeBlock label="Command line · vLLM OpenAI-compatible server" code={VLLM_SERVE_CODE} />
      </section>

      <section>
        <h2>On a laptop with llama.cpp</h2>
        <p>
          llama.cpp runs models on ordinary computers. Give it the small model with <code>-md</code>.
        </p>
        <CodeBlock label="Command line · llama.cpp" code={LLAMACPP_CODE} />
        <p className="panel-note">
          These tools rename options between versions (newer llama.cpp builds also accept{" "}
          <code>--spec-draft-n-max</code>, for example). If a flag is rejected, check{" "}
          <code>--help</code> for your installed version.
        </p>
      </section>

      <section>
        <h2>Will it make my setup faster? A checklist</h2>
        <div className="checklist-grid">
          <div className="checklist checklist-good">
            <h3>Likely to help</h3>
            <ul>
              <li>One user or a few at a time (a chatbot, a coding assistant, a local app).</li>
              <li>
                The small model is <strong>much</strong> smaller: 5 to 20 times fewer parameters than
                the big one.
              </li>
              <li>
                Predictable text: code, structured answers, summaries, anything that repeats the
                prompt.
              </li>
              <li>A GPU, where the big model spends most of each pass waiting on memory.</li>
            </ul>
          </div>
          <div className="checklist checklist-bad">
            <h3>Likely not to help</h3>
            <ul>
              <li>
                Many users at once (big batches). The GPU is already busy, so checking extra guesses
                is no longer nearly free.
              </li>
              <li>
                Small models on a laptop, like the pair on this website. The small model is not cheap
                enough compared with the big one, so guessing can cost more than it saves.
              </li>
              <li>Very creative or random text, where the small model guesses wrong most of the time.</li>
              <li>A small model with a different tokenizer from the big one.</li>
            </ul>
          </div>
        </div>
      </section>

      <section>
        <h2>Choosing K, the number of guesses per round</h2>
        <ul>
          <li>
            <strong>Start with K = 3 to 5.</strong> That is where most setups land.
          </li>
          <li>
            <strong>Raise K</strong> if most guesses are being kept (you see long green runs in the
            Playground's round-by-round view).
          </li>
          <li>
            <strong>Lower K</strong> if most rounds stop at the first or second guess. Extra guesses
            just get thrown away and cost time.
          </li>
          <li>
            <strong>Always measure.</strong> The best K depends on your models, your text and your
            hardware. The Playground's level 3 has a K sweep that finds it for you.
          </li>
        </ul>
      </section>

      <section>
        <h2>One promise that always holds</h2>
        <p className="callout">
          Whatever small model and K you pick, the big model's answers do not change. A bad small
          model only makes things slower, never wrong. With greedy decoding the text is identical
          word for word; with sampling, the answers follow exactly the same probabilities. The{" "}
          <Link to="/theory">Theory</Link> page proves it and lets you test it.
        </p>
      </section>

      <div className="page-cta next-steps">
        <Link className="btn btn-primary" to="/playground">
          Try it live first →
        </Link>
        <Link className="btn btn-ghost" to="/theory">
          Understand the math
        </Link>
      </div>
    </div>
  );
}
