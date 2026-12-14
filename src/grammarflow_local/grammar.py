import json
import re
from dataclasses import dataclass
from functools import lru_cache


class Limit(ValueError):
    pass


@dataclass
class FSM:
    transitions: dict
    final: set

    def step(self, state: int, b: int) -> int:
        if b not in self.transitions.get(state, {}):
            raise ValueError("invalid edge")
        return self.transitions[state][b]


def literal(s):
    return tuple(frozenset([b]) for b in s.encode())


class GrammarEngine:
    """A state is a frozen set of pending symbol stacks, top first."""

    def __init__(
        self,
        rules: dict,
        depth=256,
        states=2048,
        cache=4096,
        limit=1024,
        stack_slots=65536,
    ):
        if stack_slots < 1:
            raise Limit("stack memory")
        self.stack_slots = stack_slots
        if min(depth, states, limit) < 1 or cache < 0:
            raise ValueError("bad limits")
        self.rules, self.depth, self.states, self.limit = rules, depth, states, limit
        reached = set()
        todo = ["root"]
        while todo:
            k = todo.pop()
            if k not in rules:
                raise ValueError(f"undefined {k}")
            if k not in reached:
                reached.add(k)
                todo.extend(v for p in rules[k] for v in p if isinstance(v, str))
        if reached != rules.keys():
            raise ValueError(f"unreachable {rules.keys() - reached}")
        good = set()
        while True:
            more = {
                k
                for k, ps in rules.items()
                if any(all(not isinstance(v, str) or v in good for v in p) for p in ps)
            } - good
            if not more:
                break
            good.update(more)
        if good != reached:
            raise ValueError("nonproductive grammar")
        self.step = lru_cache(cache)(self._step)
        self.initial = self.close([("root",)])

    def close(self, todo):
        """Expand nonterminals until each branch expects a byte or accepts."""
        slots = 0
        seen = set()
        out = set()
        while todo:
            p = todo.pop()
            if p in seen:
                continue
            slots += len(p)
            if slots > self.stack_slots:
                raise Limit("stack memory")
            seen.add(p)
            if len(seen) + len(todo) > self.states or len(p) > self.depth:
                raise Limit("parser budget")
            if p and isinstance(p[0], str):
                if len(self.rules[p[0]]) + len(todo) > self.states:
                    raise Limit("branch budget")
                todo.extend(q + p[1:] for q in self.rules[p[0]])
            else:
                out.add(p)
        return frozenset(out)

    def _step(self, state, b):
        return self.close([p[1:] for p in state if p and b in p[0]])

    def feed(self, data: str | bytes, state=None):
        state = self.initial if state is None else state
        for b in data.encode() if isinstance(data, str) else data:
            state = self.step(state, b)
            if not state:
                raise ValueError("invalid transition")
        return state

    @staticmethod
    def complete(state):
        return () in state

    def accepts(self, data):
        try:
            return self.complete(self.feed(data))
        except Limit:
            raise
        except ValueError:
            return False

    def allowed_bytes(self, state):
        return set().union(*(p[0] for p in state if p))

    def allowed_chars(self, state, alphabet):
        result = set()
        for c in alphabet:
            try:
                self.feed(c, state)
            except Limit:
                raise
            except ValueError:
                continue
            result.add(c)
        return result

    @classmethod
    def from_json_schema(cls, schema: dict, **options):
        from .schema import compile_schema

        return cls(compile_schema(schema), **options)

    @classmethod
    def from_ebnf(cls, text: str, **options):
        if len(text) > 65536:
            raise Limit("grammar size")
        tokens = []
        pos = 0
        text = text.strip()
        while pos < len(text):
            m = re.compile(r'\s*("(?:\\.|[^"\\])*"|\[[^\]]+\]|\w+|[()=?*+;|])').match(
                text, pos
            )
            if not m:
                raise ValueError(f"syntax at {pos}")
            tokens.append(m[1])
            pos = m.end()
        tokens.reverse()
        rules = {}

        def peek():
            return tokens[-1] if tokens else None

        def take(expected=None):
            if not tokens or expected and expected != peek():
                raise ValueError(f"expected {expected}")
            return tokens.pop()

        def group(n):
            if n > 64:
                raise Limit("group nesting")
            alts = []
            while True:
                p = []
                while peek() not in (None, "|", ")", ";"):
                    t = take()
                    if t == "(":
                        atom = group(n + 1)
                        take(")")
                    elif t.startswith('"'):
                        atom = [literal(json.loads(t))]
                    elif t.startswith("["):
                        chars = set()
                        s = t[1:-1]
                        if not s.isascii() or s.startswith("^"):
                            raise ValueError("ASCII positive class required")
                        while s:
                            if len(s) >= 3 and s[1] == "-":
                                if s[0] > s[2]:
                                    raise ValueError("bad range")
                                chars.update(range(ord(s[0]), ord(s[2]) + 1))
                                s = s[3:]
                            else:
                                chars.add(ord(s[0]))
                                s = s[1:]
                        atom = [(frozenset(chars),)]
                    elif t.isidentifier():
                        atom = [(t,)]
                    else:
                        raise ValueError("expected atom")
                    name = f"@{len(rules)}"
                    if peek() in ("?", "*", "+"):
                        op = take()
                        if op == "?":
                            atom = atom + [()]
                        else:
                            if op == "+":
                                rules[name] = atom
                                p.append(name)
                                atom = [(name,)]
                                name = f"@{len(rules)}"
                            atom = [q + (name,) for q in atom] + [()]
                    rules[name] = atom
                    p.append(name)
                if not p:
                    raise ValueError("empty branch")
                alts.append(tuple(p))
                if peek() != "|":
                    return alts
                take()

        while tokens:
            k = take()
            if not k.isidentifier() or k in rules:
                raise ValueError("bad rule")
            take("=")
            rules[k] = group(0)
            take(";")
        return cls(rules, **options)
