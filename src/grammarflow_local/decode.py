import codecs
import inspect
import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache

from .grammar import GrammarEngine, Limit


class DeadEnd(RuntimeError):
    pass


class Vocabulary:
    def __init__(self, tokens: dict[int, bytes], eos: int):
        self.tokens, self.eos, self.root = tokens, eos, {}
        if eos in tokens or eos < 0:
            raise ValueError("invalid EOS")
        if len(tokens) > 300000 or sum(map(len, tokens.values())) > 8000000:
            raise Limit("vocabulary")
        for i, data in tokens.items():
            if not data or i < 0 or len(data) > 512:
                raise ValueError("bad token")
            node = self.root
            for b in data:
                node = node.setdefault(b, {})
            node.setdefault(None, []).append(i)

    @classmethod
    def hf(cls, tok):
        backend = json.loads(tok.backend_tokenizer.to_str())
        if backend["decoder"]["type"] != "ByteLevel" or tok.eos_token_id is None:
            raise ValueError("requires ByteLevel and EOS")
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        table = {chr(b): b for b in visible}
        for i, b in enumerate(b for b in range(256) if b not in visible):
            table[chr(256 + i)] = b
        skip = set(tok.all_special_ids) | {x["id"] for x in backend["added_tokens"]}
        return cls(
            {
                i: bytes(table[c] for c in s)
                for s, i in tok.get_vocab().items()
                if i not in skip
            },
            tok.eos_token_id,
        )


class Mask:
    def __init__(self, g: GrammarEngine, v: Vocabulary, cache=256, memory_mb=256):
        if cache < 0 or memory_mb < 1:
            raise Limit("invalid mask cache budget")
        cache = min(cache, int(memory_mb * 2**20) // (16 * (1 + len(v.tokens))))
        self.g, self.v = g, v
        self.allowed = lru_cache(cache)(self._walk)
        self.indices = lru_cache(cache)(self._indices)

    def _walk(self, state):
        ids = [self.v.eos] if self.g.complete(state) else []
        todo = [(state, self.v.root)]
        while todo:
            s, node = todo.pop()
            ids.extend(node.get(None, ()))
            for b in self.g.allowed_bytes(s).intersection(node):
                todo.append((self.g.step(s, b), node[b]))
        if not ids:
            raise DeadEnd("no valid token")
        return tuple(sorted(ids))

    def _indices(self, state, device):
        import torch

        return torch.tensor(self.allowed(state), device=device, dtype=torch.long)

    def apply(self, scores, state):
        import torch

        ids = self.indices(state, scores.device)
        return torch.full_like(scores, -torch.inf).index_copy_(
            -1, ids, scores.index_select(-1, ids)
        )


class GrammarLogitsProcessor:
    def __init__(self, mask: Mask, prompt_length: int):
        self.mask, self.offset = mask, prompt_length

    def __call__(self, input_ids, scores):
        import torch

        rows = []
        for ids, row in zip(input_ids[:, self.offset :].tolist(), scores, strict=True):
            state = self.mask.g.initial
            for i in ids:
                if i == self.mask.v.eos and self.mask.g.complete(state):
                    break
                state = self.mask.g.feed(self.mask.v.tokens[i], state)
            masked = self.mask.apply(row, state)
            if not torch.isfinite(masked.max()):
                raise DeadEnd("no finite legal score")
            rows.append(masked)
        return torch.stack(rows)


def sample(scores, temperature=0.0, top_k=0, top_p=1.0) -> int:
    import torch

    if (
        not math.isfinite(temperature)
        or temperature < 0
        or top_k < 0
        or not 0 < top_p <= 1
    ):
        raise ValueError("sampling settings")
    if not torch.isfinite(scores.max()):
        raise DeadEnd("invalid scores")
    if temperature == 0:
        return scores.argmax().item()
    values, ids = scores.float().sort(descending=True)
    if top_k:
        values, ids = values[:top_k], ids[:top_k]
    probs = ((values - values[0]) / temperature).softmax(-1)
    probs[probs.cumsum(-1) - probs >= top_p] = 0
    return ids[torch.multinomial(probs, 1)].item()


@dataclass
class Result:
    text: str
    status: str
    tokens: int
    seconds: float
    first: float | None
    masking: float
    hits: int
    calls: int


def decode(
    provider,
    vocab: Vocabulary,
    mask: Mask | None,
    max_new_tokens=64,
    cancel=None,
    on_text=None,
    **sampling,
) -> Result:
    """provider(last token ID or None) -> one torch logits vector."""
    if not 1 <= max_new_tokens <= (mask.g.limit if mask else 4096):
        raise Limit("generation length")
    if mask and mask.v is not vocab:
        raise ValueError("vocabulary mismatch")
    state = mask.g.initial if mask else None
    last = first = None
    chunks = []
    utf = codecs.getincrementaldecoder("utf8")("strict" if mask else "replace")
    status = "truncated"
    elapsed = count = calls = 0
    before = mask.indices.cache_info().hits if mask else 0
    start = time.perf_counter()
    for _ in range(max_new_tokens):
        if cancel and cancel():
            status = "cancelled"
            break
        scores = provider(last)
        try:
            if mask:
                calls += 1
                if scores.is_cuda:
                    import torch

                    torch.cuda.synchronize(scores.device)
                t = time.perf_counter()
                scores = mask.apply(scores, state)
                if scores.is_cuda:
                    torch.cuda.synchronize(scores.device)
                elapsed += time.perf_counter() - t
            last = sample(scores, **sampling)
        except DeadEnd:
            status = "dead_end"
            break
        count += 1
        if first is None:
            first = time.perf_counter() - start
        if last == vocab.eos:
            status = "complete"
            break
        if last not in vocab.tokens:
            status = "special"
            break
        raw = vocab.tokens[last]
        if mask:
            state = mask.g.feed(raw, state)
        chunk = utf.decode(raw)
        chunks.append(chunk)
        if chunk and on_text:
            on_text(chunk)
    return Result(
        "".join(chunks),
        status,
        count,
        time.perf_counter() - start,
        first,
        elapsed,
        mask.indices.cache_info().hits - before if mask else 0,
        calls,
    )


class ConstrainedGenerator:
    def __init__(self, model, tokenizer, grammar: GrammarEngine, vocab=None, cache=256):
        self.model, self.tokenizer = model.eval(), tokenizer
        self.vocab = vocab or Vocabulary.hf(tokenizer)
        self.mask = Mask(grammar, self.vocab, cache)

    def generate(self, prompt: str, **options) -> Result:
        return run_hf(
            self.model, self.tokenizer, prompt, self.vocab, self.mask, **options
        )

    def batch(self, prompts, **options):
        return [self.generate(p, **options) for p in prompts]


def run_hf(model, tok, prompt, vocab, mask, **options):
    import torch

    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    if ids.shape[1] == 0:
        raise ValueError("empty input")
    past = None
    modern = "cache" in inspect.signature(model.forward).parameters

    def provider(last):
        nonlocal past
        x = ids if last is None else torch.tensor([[last]], device=model.device)
        out = model(
            input_ids=x,
            use_cache=True,
            **{("cache" if modern else "past_key_values"): past},
        )
        past = out.cache if modern else out.past_key_values
        return out.logits[0, -1]

    with torch.inference_mode():
        return decode(provider, vocab, mask, **options)


def load(path: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32 if device == "cpu" else torch.float16,
        )
        .to(device)
        .eval()
    )
    return model, tok, Vocabulary.hf(tok)
