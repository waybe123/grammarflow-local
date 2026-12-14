"""Isolate legal-ID lookup from model execution using a real tokenizer."""

import json
import sys
from statistics import median
from time import perf_counter

from transformers import AutoTokenizer

from grammarflow_local import GrammarEngine, Mask, Vocabulary

tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
v = Vocabulary.hf(tok)
g = GrammarEngine.from_ebnf('root = "{" [a-z]+ ":" [0-9]+ "}" ;')
uncached = Mask(g, v, 0)
cached = Mask(g, v)
state = g.initial


def viable(state, data):
    for b in data:
        state = g.step(state, b)
        if not state:
            return False
    return True


reference = tuple(sorted(i for i, b in v.tokens.items() if viable(state, b)))
assert reference == uncached.allowed(state) == cached.allowed(state)


def scan():
    return tuple(sorted(i for i, b in v.tokens.items() if viable(state, b)))


def measure(fn, n):
    samples = []
    for _ in range(7):
        t = perf_counter()
        for _ in range(n):
            fn()
        samples.append((perf_counter() - t) * 1e6 / n)
    return median(samples)


print(
    json.dumps(
        {
            "vocabulary": len(v.tokens),
            "legal": len(reference),
            "scan_us": measure(scan, 1),
            "trie_us": measure(lambda: uncached.allowed(state), 100),
            "warm_us": measure(lambda: cached.allowed(state), 10000),
        },
        indent=2,
    )
)
