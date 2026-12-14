import pytest
import torch

from grammarflow_local import (
    DeadEnd,
    GrammarLogitsProcessor,
    Limit,
    Mask,
    Vocabulary,
    decode,
)
from grammarflow_local import GrammarEngine as G
from grammarflow_local.decode import sample


def test_trie():
    v = Vocabulary({0: b" a", 1: b" ab", 2: b" ax", 3: b"b", 4: b" "}, 5)
    g = G.from_ebnf('root=" ab"|" a";')
    m = Mask(g, v)
    assert m.allowed(g.initial) == (0, 1, 4)
    assert m.allowed(g.feed(" a")) == (3, 5)
    scores = GrammarLogitsProcessor(m, 1)(
        torch.tensor([[22, 0], [22, 1]]), torch.zeros(2, 6)
    )
    assert torch.isfinite(scores).tolist() == [
        [False, False, False, True, False, True],
        [False] * 5 + [True],
    ]
    assert m.apply(torch.arange(6.0), g.initial).argmax() == 4


def test_stream():
    v = Vocabulary({0: b"\xf0\x9f", 1: b"\x8c\x8d", 2: b"bad"}, 3)
    m = Mask(G.from_ebnf('root="🌍";'), v)
    chunks = []

    def provider(_):
        return torch.tensor([0.0, 1.0, 999.0, 8.0])

    r = decode(provider, v, m, on_text=chunks.append)
    assert r.text == "🌍" and chunks == ["🌍"] and r.status == "complete"
    assert decode(provider, v, m, max_new_tokens=1).status == "truncated"
    assert decode(provider, v, m, cancel=lambda: True).status == "cancelled"
    assert decode(provider, v, m).hits == 3
    with pytest.raises(Limit):
        decode(provider, v, m, max_new_tokens=1025)
    assert decode(provider, v, Mask(G.from_ebnf('root="a";'), v)).status == "dead_end"


def test_sampling():
    x = torch.tensor([-torch.inf, 4.0, 1.0, 0.0])
    for k, p in [(1, 1.0), (0, 0.2), (2, 0.5)]:
        assert sample(x, 1.0, k, p) == 1
    with pytest.raises(DeadEnd):
        sample(torch.tensor([-torch.inf]))
    with pytest.raises(ValueError):
        sample(x, 1, 0, 0)


def test_real():
    import os

    path = os.environ.get("GRAMMARFLOW_MODEL")
    if not path:
        pytest.skip("set GRAMMARFLOW_MODEL for local inference")
    from grammarflow_local.decode import ConstrainedGenerator, load

    model, tok, v = load(path, "cpu")
    g = G.from_json_schema({"enum": ["yes", "no"]})
    gen = ConstrainedGenerator(model, tok, g, v)
    torch.set_num_threads(4)
    for r in gen.batch(["Choose yes", "Choose no"], max_new_tokens=8):
        assert g.accepts(r.text) and r.status == "complete"
    inputs = tok("Choose", return_tensors="pt").input_ids
    out = model.generate(
        inputs,
        attention_mask=torch.ones_like(inputs),
        max_new_tokens=8,
        do_sample=False,
        logits_processor=[GrammarLogitsProcessor(gen.mask, inputs.shape[1])],
        pad_token_id=v.eos,
    )
    assert g.accepts(tok.decode(out[0, inputs.shape[1] :], skip_special_tokens=True))
