# Python API

## Grammars

`GrammarEngine.from_ebnf(source, **limits)` requires a rule named `root`.
Separate rules with semicolons. Use Unicode identifiers, JSON double-quoted
strings, whitespace-separated sequences, alternatives with `|`, groups in
parentheses, and postfix `?`, `+` or `*`. Whitespace outside terminals is ignored.
Use `""` for epsilon. Positive ASCII classes support individual bytes and
ascending ranges like `[0-9a-f]`. Put a literal hyphen last. There are no
class escapes, negation, comment syntax, regex imports or executable actions.
Use quoted strings for closing brackets and Unicode. Prefer recursion after
consuming a terminal. Left recursion that expands indefinitely hits a budget.

```python
from grammarflow_local import GrammarEngine

g = GrammarEngine.from_ebnf('root = "go " ("east" | "west") ;')
s = g.feed(b"go ")
assert g.allowed_chars(s, "northwest") == {"e", "w"}
assert g.allowed_bytes(s) == {101, 119}
assert g.complete(g.feed("east", s))
assert not g.accepts("go")
```

The low-level CFG constructor takes a mapping from names to lists of productions.
Each production is a tuple of rule names or frozensets of byte values. An empty
tuple accepts epsilon. Treat the grammar as immutable. `initial` and `feed`
return immutable parser states. `step(state, byte)` returns an empty set on an
invalid edge. `feed(str_or_bytes, state=None)` raises ValueError on that edge.
Prefix validity means a live grammatical continuation, independent of vocabulary
coverage or future resource limits. `FSM(transitions, final)` is a separate
deterministic transition table with integer states and byte keys.

Defaults are 256 pending symbols per stack, 2,048 states/work items per
closure, 65,536 symbol slots per closure, 4,096 cached state-byte transitions,
and 1,024 generated tokens. Configure with `depth`, `states`, `stack_slots`,
`cache`, and `limit`. A Limit exception aborts the request, including during trie
exploration. Large literals, deep repetition and ambiguous grammars can hit these
caps. EBNF input is capped at 65,536 characters and 64 nested groups.

## JSON Schema

`GrammarEngine.from_json_schema(schema, **limits)` checks Draft 2020-12 schema
syntax. Its compiler generates a restricted JSON language. All supported
constraints below apply **during token selection**.

| Input | Generated language |
| --- | --- |
| object | Compact keys in declaration order. At most 64 declared properties, optional unless required. All required names must be declared. Boolean additionalProperties accepted. Even when true or omitted only declared keys are generated. |
| array | One items schema. minItems defaults to zero, maxItems defaults to the larger of 16 and minItems. Hard maximum 64. |
| string | Well-formed UTF-8 and JSON escapes, including four-hex-digit escapes. Escaped surrogate pairs are not checked for pairing. |
| pattern | Anchored ASCII class A-Z, a-z or 0-9 with one of +, * or ? such as `^[A-Z]+$`. Only literal matching characters are emitted. |
| integer | JSON integer notation. Optional inclusive minimum and maximum must both be integers, at most 512 apart. |
| number | JSON decimal syntax including optional fraction and exponent. No range keywords. |
| boolean, null | Standard JSON literals. |
| enum, const | Canonical compact JSON literals, optionally filtered by one type and each other. No sibling validation keywords. |

Specify one type unless using enum or const. Unsupported keywords, including
references, unions, format, string lengths and annotations, are rejected.
The serialized schema limit is 32,768 characters with up to 32 levels of
recursive schema compilation. Empty domains fail. The decoder never defers a
supported constraint to a repair step. Independent JSON syntax, Draft 2020-12
validation, field presence and reference-answer scoring are evaluation-only.
Applications should check semantics and numeric precision separately.

## Model loop

```python
from grammarflow_local import ConstrainedGenerator, GrammarEngine
from grammarflow_local.decode import load

model, tokenizer, vocab = load("./SmolLM2-135M-Instruct", "cpu")
grammar = GrammarEngine.from_json_schema({"enum": ["yes", "no"]})
generator = ConstrainedGenerator(model, tokenizer, grammar, vocab)
r = generator.generate(
    "Is 2 even?",
    max_new_tokens=12,
    temperature=0.7,
    top_k=8,
    top_p=0.95,
    cancel=lambda: False,
    on_text=print,
)
if r.status == "complete":
    print(r.text)
```

Use an already formatted prompt or apply the model's chat template first.
`batch(prompts, **options)` processes prompts sequentially with shared masks.
`on_text` receives complete UTF-8 fragments. Cancellation is checked before
each model step. Result status is complete only when EOS is selected.
Truncated, cancelled, dead_end and special (unconstrained baseline) results
are partial. An unfinished UTF-8 sequence is withheld. Token counts include
EOS. Times are seconds. Greedy uses temperature zero. Otherwise temperature,
top-k (zero disables) and nucleus filtering follow masking.

`Vocabulary.hf(tokenizer)` reverses ByteLevel bytes including leading spaces,
excludes added and special tokens and reserves a single EOS. Other decoders
are rejected. `Vocabulary({id: bytes, ...}, eos)` takes explicit byte pieces.
Limits are 300,000 pieces, 8 million total bytes and 512 bytes per piece.
`Mask(grammar, vocab, cache=256, memory_mb=256)` lazily intersects the trie
with parser states. The budget limits worst-case retained index payloads,
excluding Python object overhead. `allowed(state)` returns legal IDs.
`apply(scores, state)` scatters their scores into a negative-infinity vector.
Set both grammar and mask caches to zero for uncached traversal.

```python
from grammarflow_local import GrammarLogitsProcessor, Mask

ids = tokenizer("Choose yes or no", return_tensors="pt").input_ids.to(model.device)
processor = GrammarLogitsProcessor(Mask(grammar, vocab), ids.shape[1])
out = model.generate(
    ids,
    logits_processor=[processor],
    max_new_tokens=12,
    do_sample=False,
    eos_token_id=vocab.eos,
    pad_token_id=vocab.eos,
)
```

The processor replays generated suffixes per row. It also handles reordered
rows. Put it last and disable forced tokens. Check EOS and the final grammar
yourself when using external generation loops.

For a different local provider call `decode(provider, vocab, mask, **options)`.
The provider receives None for prefill, then the previous token ID, and returns
one floating PyTorch logits vector. A None mask is reserved for unconstrained
benchmarking. The experimental `grammarflow_local.llama.generate(llm, prompt,
grammar, vocab, **options)` bridge expects a llama-cpp-python Llama object with
scores and an explicitly audited matching byte vocabulary. It resets the context.
No GGUF model was tested. Do not infer byte pieces by decoding individual
tokens with Unicode replacement.

