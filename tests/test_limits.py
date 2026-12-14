import pytest
import torch

from grammarflow_local import (
    DeadEnd,
    GrammarEngine,
    GrammarLogitsProcessor,
    Limit,
    Mask,
    Vocabulary,
)
from grammarflow_local.llama import generate


def test_memory():
    with pytest.raises(Limit):
        GrammarEngine.from_ebnf('root="a";', stack_slots=1)
    with pytest.raises(Limit):
        Mask(
            GrammarEngine.from_ebnf('root="a";'), Vocabulary({0: b"a"}, 1), memory_mb=0
        )


def test_all_invalid():
    v = Vocabulary({0: b"a"}, 1)
    p = GrammarLogitsProcessor(Mask(GrammarEngine.from_ebnf('root="a";'), v), 1)
    with pytest.raises(DeadEnd):
        p(torch.tensor([[0]]), torch.tensor([[-torch.inf, 1.0]]))


def test_bridge_contract():
    class Stub:
        def reset(self):
            self.n_tokens = 0

        def tokenize(self, data, add_bos):
            return [0]

        def n_vocab(self):
            return 2

        def n_ctx(self):
            return 100

        def token_eos(self):
            return 1

        def eval(self, ids):
            self.n_tokens += len(ids)
            self.scores = [[0.0, 1.0]] * self.n_tokens

    v = Vocabulary({0: b"a"}, 1)
    r = generate(Stub(), "choose", GrammarEngine.from_ebnf('root="a";'), v)
    assert r.text == "a" and r.status == "complete"
