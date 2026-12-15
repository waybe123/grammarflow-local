# GrammarFlow Local

Generate structured text with a local causal language model. GrammarFlow
intersects a byte-level grammar with the tokenizer vocabulary at every step.
It sets illegal logits to negative infinity before sampling and permits EOS
only at an accepting state. A failed constraint stops generation.

**[API and supported syntax](API.md) · [Examples](examples) · [Measurements](reports) · [Release](https://github.com/waybe123/grammarflow-local/releases/tag/v1.0.0)**

## Install

Use Python 3.12. The distribution and import names use a local suffix to
avoid the existing grammarflow package. The executable is `grammarflow`.

```powershell
python -m pip install "grammarflow-local[model,bench] @ https://github.com/waybe123/grammarflow-local/releases/download/v1.0.0/grammarflow_local-1.0.0-py3-none-any.whl"
grammarflow --help
```

The base wheel needs only jsonschema. Install a suitable PyTorch build for
your device before the model extra. The release contains no weights. To
reproduce the tests, use local copies of HuggingFaceTB/SmolLM2-135M-Instruct
or HuggingFaceTB/SmolLM2-360M-Instruct. For example, download the small model
once with the Hugging Face CLI if needed.

```powershell
hf download HuggingFaceTB/SmolLM2-135M-Instruct config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors --local-dir SmolLM2-135M-Instruct
```

The loader requests local files only. No prompts are uploaded. Library code
does not execute generated functions, expressions or commands.

## Quick start

```python
from grammarflow_local import GrammarEngine, ConstrainedGenerator
from grammarflow_local.decode import load

schema = {
    "type": "object",
    "properties": {"label": {"enum": ["bug", "question", "idea"]}},
    "required": ["label"],
    "additionalProperties": False,
}
grammar = GrammarEngine.from_json_schema(schema)
model, tok, vocab = load("./SmolLM2-135M-Instruct", "cpu")
generator = ConstrainedGenerator(model, tok, grammar, vocab)
prompt = tok.apply_chat_template(
    [
        {
            "role": "user",
            "content": "Classify this ticket as JSON. It crashes on launch.",
        }
    ],
    tokenize=False,
    add_generation_prompt=True,
)
result = generator.generate(prompt, max_new_tokens=32)
if result.status != "complete":
    raise RuntimeError(result.status)
print(result.text)
```

For streamed weather arguments run `python examples/generate.py ./SmolLM2-135M-Instruct cpu`.
Review the chosen city before using it. A valid record can contain the wrong answer.

## CLI

Run these in a source checkout. The compile and schema commands print
productions as JSON. Inspect returns legal next bytes and completion.
Validate checks the compact grammar language and exits with 1 on rejection.
Generate accepts a literal prompt, returns JSON metadata and exits with 2
on unfinished generation. Use `--temperature`, `--top-k` and `--top-p` for sampling.

```powershell
grammarflow compile examples/expression.ebnf
grammarflow validate examples/expression.ebnf "(2+4)*5"
grammarflow inspect examples/command.ebnf --prefix "MOVE "
grammarflow schema examples/record.json
grammarflow generate examples/record.json "Classify: excellent service" --model ./SmolLM2-135M-Instruct --device cpu
grammarflow benchmark --model ./SmolLM2-135M-Instruct --device cuda --out run
grammarflow compare run.json --out comparison
```

## How it works

1. The compiler lowers EBNF or a restricted JSON Schema to productions over
   byte sets and named rules. It rejects undefined, unreachable and
   nonproductive rules.
2. A bounded nondeterministic pushdown parser expands pending rules until
   a terminal is expected. Each byte advances all viable stacks. An empty
   stack permits completion even when longer alternatives remain.
3. The vocabulary trie shares work across token prefixes. Illegal subtrees
   are skipped. Every byte of each retained piece has a live transition.
   Partial UTF-8 is buffered across steps.
4. LRU caches retain transitions, legal IDs and device index tensors.
   The model loop reuses its attention cache. The selected token advances
   the parser, and only complete Unicode fragments reach the callback.

## Scope

Local tests used Windows 11, Python 3.12.9, PyTorch 2.14.1+cu126 and
Transformers 5.27.1. The tested models use fast ByteLevel tokenizers.
Other tokenizer decoders and arbitrary JSON Schema documents are unsupported.
Generated JSON uses canonical ordering and compact whitespace. Ambiguous
grammars and unrestricted strings can make mask construction expensive.
Batch generation is serial. The optional llama.cpp adapter has a stub test
only. See [limits](API.md) and [security considerations](SECURITY.md).

## Measured CUDA results

| SmolLM2 Instruct | Prompt schema pass | Cached schema pass | Cached answer accuracy | Mean masking per response, cold¹ / cached | Cached tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 135M | 2/70 | 70/70 | 33/80 | 2.48 / 1.28 ms | 27.37 |
| 360M | 6/70 | 70/70 | 38/80 | 2.79 / 1.53 ms | 21.27 |

¹ The first measurement disables both parser and token-mask caching. The
trie and model KV cache remain active. All 80 constrained responses per
model reached EOS and passed their grammar. The prompt-only baseline hit
the 32-token cap on 68 and 58 tasks respectively. These are small,
template-based tasks. Caching reduced masking time without a consistent
throughput advantage. See the [protocol, charts and raw runs](reports)
and [sample outputs](reports/demos.json).

