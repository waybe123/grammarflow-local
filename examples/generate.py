"""Run with python examples/generate.py MODEL_DIRECTORY [cpu|cuda]."""

import sys

from grammarflow_local import ConstrainedGenerator, GrammarEngine
from grammarflow_local.decode import load

model, tok, vocab = load(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu")
schema = {
    "type": "object",
    "properties": {
        "name": {"const": "weather"},
        "args": {
            "type": "object",
            "properties": {"city": {"enum": ["İzmir", "Paris", "東京"]}},
            "required": ["city"],
        },
    },
    "required": ["name", "args"],
}
engine = GrammarEngine.from_json_schema(schema)
gen = ConstrainedGenerator(model, tok, engine, vocab)
prompt = tok.apply_chat_template(
    [{"role": "user", "content": "Represent a weather request for Paris as JSON."}],
    tokenize=False,
    add_generation_prompt=True,
)
result = gen.generate(
    prompt, max_new_tokens=64, on_text=lambda text: print(text, end="", flush=True)
)
print()
if result.status != "complete":
    raise RuntimeError(result.status)
