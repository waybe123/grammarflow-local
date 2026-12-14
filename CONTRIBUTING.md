# Contributing

Use Python 3.12. In a checkout run `python -m pip install -e ".[test,model,bench]"`,
then `ruff check .`, `ruff format --check .` and `pytest -q`.
Set GRAMMARFLOW_MODEL to a local SmolLM2-135M-Instruct directory for the CPU
integration test. The remaining tests use no weights.

Include the smallest failing prefix, tokenizer type and expected byte set in
parser issues. Include a controlled-logits regression test for changes to
sampling. Keep benchmark prompts public and synthetic. Never commit weights,
private prompts, credentials or machine-local paths.
