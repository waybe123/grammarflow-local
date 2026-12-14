import json
import re

from jsonschema import Draft202012Validator as Validator

from .grammar import GrammarEngine, Limit
from .grammar import literal as L


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def compile_schema(schema: dict) -> dict:
    if len(compact(schema)) > 32768:
        raise Limit("schema size")
    Validator.check_schema(schema)
    rules = {}

    def add(ps):
        name = f"s{len(rules)}"
        rules[name] = ps
        return (name,)

    def fragment(expr):
        g = GrammarEngine.from_ebnf("root=" + expr + ";")
        prefix = f"x{len(rules)}"
        for k, ps in g.rules.items():
            rules[prefix + k] = [
                tuple(prefix + v if isinstance(v, str) else v for v in p) for p in ps
            ]
        return (prefix + "root",)

    def build(s, n=0):
        if n > 32:
            raise Limit("schema depth")
        if not isinstance(s, dict):
            raise TypeError("expected schema object")
        t = s.get("type")
        if "enum" in s or "const" in s:
            if set(s) - {"type", "enum", "const"} or isinstance(t, list):
                raise ValueError("unsupported enum combination")
            ps = [
                L(compact(v))
                for v in s.get("enum", [s.get("const")])
                if Validator(s).is_valid(v)
            ]
            if not ps:
                raise ValueError("empty domain")
            return add(ps)
        keys = {
            "object": {"properties", "required", "additionalProperties"},
            "array": {"items", "minItems", "maxItems"},
            "string": {"pattern"},
            "integer": {"minimum", "maximum"},
            "boolean": set(),
            "number": set(),
            "null": set(),
        }
        if not isinstance(t, str) or t not in keys or set(s) - keys[t] - {"type"}:
            raise ValueError("unsupported schema")
        if t == "object":
            props = s.get("properties", {})
            required = set(s.get("required", []))
            if not required <= props.keys() or not isinstance(
                s.get("additionalProperties", False), bool
            ):
                raise ValueError("undeclared property or unsupported extension")
            if len(props) > 64:
                raise Limit("properties")
            empty = used = ()
            for key, value in reversed(list(props.items())):
                pair = L(compact(key) + ":") + build(value, n + 1) + used
                optional = key not in required
                empty = add([pair] + ([empty] if optional else []))
                used = add([L(",") + pair] + ([used] if optional else []))
            return L("{") + empty + L("}")
        if t == "array":
            lo = s.get("minItems", 0)
            hi = s.get("maxItems", max(16, lo))
            if (
                type(lo) is not int
                or type(hi) is not int
                or not lo <= hi <= 64
                or "items" not in s
            ):
                raise ValueError("array bounds/items")
            item = build(s["items"], n + 1)
            return add(
                [
                    L("[") + (item + (L(",") + item) * (i - 1) if i else ()) + L("]")
                    for i in range(lo, hi + 1)
                ]
            )
        if t == "integer" and len(s) > 1:
            a, b = s.get("minimum"), s.get("maximum")
            if not all(type(x) is int for x in (a, b)) or not 0 <= b - a <= 512:
                raise ValueError("need small closed integer interval")
            return add([L(str(i)) for i in range(a, b + 1)])
        if t in ("integer", "number"):
            return fragment(
                '"-"? ("0"|[1-9][0-9]*)'
                + (' ("." [0-9]+)? ([eE] [+-]? [0-9]+)?' if t == "number" else "")
            )
        if t == "null":
            return L("null")
        if t == "boolean":
            return add([L("true"), L("false")])
        if "pattern" in s:
            m = re.fullmatch(r"\^\[(A-Z|a-z|0-9)\]([+*?])\$", s["pattern"])
            if not m:
                raise ValueError("unsupported pattern")
            return L('"') + fragment(s["pattern"][1:-1]) + L('"')

        def span(a, b):
            return frozenset(range(a, b + 1))

        c = span(128, 191)
        char = add(
            [
                (span(32, 127) - {34, 92},),
                L("\\") + (frozenset(b'"\\/bfnrt'),),
                L("\\u") + (frozenset(b"0123456789abcdefABCDEF"),) * 4,
                (span(194, 223), c),
                (span(224, 224), span(160, 191), c),
                (span(225, 239) - {237}, c, c),
                (span(237, 237), span(128, 159), c),
                (span(240, 240), span(144, 191), c, c),
                (span(241, 243), c, c, c),
                (span(244, 244), span(128, 143), c, c),
            ]
        )
        tail = add([()])
        rules[tail[0]].append(char + tail)
        return L('"') + tail + L('"')

    rules["root"] = [build(schema)]
    seen = set()
    todo = ["root"]
    while todo:
        k = todo.pop()
        if k not in seen:
            seen.add(k)
            todo.extend(v for p in rules[k] for v in p if isinstance(v, str))
    return {k: rules[k] for k in seen}
