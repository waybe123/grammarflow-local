"""Optional llama-cpp-python adapter for independently audited byte vocabularies."""

from .decode import Mask, Result, Vocabulary, decode
from .grammar import GrammarEngine


def generate(
    llm, prompt: str, grammar: GrammarEngine, vocab: Vocabulary, **options
) -> Result:
    """The caller supplies exact non-special token bytes for this GGUF."""
    import torch

    if llm.token_eos() != vocab.eos or max([vocab.eos, *vocab.tokens]) >= llm.n_vocab():
        raise ValueError("GGUF vocabulary mismatch")
    ids = llm.tokenize(prompt.encode(), add_bos=True)
    if len(ids) + options.get("max_new_tokens", 64) > llm.n_ctx():
        raise ValueError("context length")
    llm.reset()

    def provider(last):
        llm.eval(ids if last is None else [last])
        return torch.as_tensor(llm.scores[llm.n_tokens - 1], dtype=torch.float32)

    return decode(provider, vocab, Mask(grammar, vocab), **options)
