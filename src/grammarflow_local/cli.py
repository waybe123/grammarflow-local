import argparse
import json
from pathlib import Path

from .decode import ConstrainedGenerator, load
from .grammar import GrammarEngine as G


def read(path):
    return Path(path).read_text(encoding="utf8")


def main():
    parser = argparse.ArgumentParser(prog="grammarflow")
    sub = parser.add_subparsers(dest="action", required=True)
    for name in (
        "compile",
        "validate",
        "inspect",
        "generate",
        "schema",
        "benchmark",
        "compare",
    ):
        p = sub.add_parser(name)
        if name in ("compare", "benchmark"):
            p.add_argument("--out", default="results")
            if name == "compare":
                p.add_argument("report")
            else:
                p.add_argument("--plain", action="store_true")
                p.add_argument("--count", type=int, default=80)
        else:
            p.add_argument("source", help="JSON schema (.json) or EBNF")
        if name == "validate":
            p.add_argument("text")
        if name == "inspect":
            p.add_argument("--prefix", default="")
        if name in ("generate", "benchmark"):
            p.add_argument("--model", required=True)
            p.add_argument("--device", default="cpu")
        if name == "generate":
            p.add_argument("prompt")
            p.add_argument("--max-new-tokens", type=int, default=64)
            p.add_argument("--temperature", type=float, default=0)
            p.add_argument("--top-k", type=int, default=0)
            p.add_argument("--top-p", type=float, default=1)
    a = parser.parse_args()
    if a.action in ("benchmark", "compare"):
        from .bench import benchmark, report

        if a.action == "benchmark":
            benchmark(a.model, a.device, a.out, a.count, plain=a.plain)
        else:
            report(json.loads(read(a.report)), a.out)
        return
    source = read(a.source)
    g = (
        G.from_json_schema(json.loads(source))
        if a.action == "schema" or a.source.endswith(".json")
        else G.from_ebnf(source)
    )
    if a.action == "generate":
        m, t, v = load(a.model, a.device)
        r = ConstrainedGenerator(m, t, g, v).generate(
            a.prompt,
            max_new_tokens=a.max_new_tokens,
            temperature=a.temperature,
            top_k=a.top_k,
            top_p=a.top_p,
        )
        print(json.dumps(vars(r)))
        if r.status != "complete":
            raise SystemExit(2)
    elif a.action == "validate":
        ok = g.accepts(a.text)
        print(json.dumps({"accepted": ok}))
        if not ok:
            raise SystemExit(1)
    elif a.action == "inspect":
        s = g.feed(a.prefix)
        print(
            json.dumps(
                {
                    "complete": g.complete(s),
                    "allowed_bytes": sorted(g.allowed_bytes(s)),
                    "stacks": len(s),
                }
            )
        )
    else:
        print(json.dumps(g.rules, default=sorted, sort_keys=True))


if __name__ == "__main__":
    main()
