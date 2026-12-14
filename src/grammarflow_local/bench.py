import csv
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import psutil
from jsonschema import Draft202012Validator

from .decode import Mask, load, run_hf
from .grammar import GrammarEngine as G
from .schema import compact


def obj(**fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def tasks():
    cities = [
        "İzmir",
        "東京",
        "Lima",
        "München",
        "دبي",
        "서울",
        "Łódź",
        "深圳",
        "Αθήνα",
        "Paris",
    ]
    marks = list("🐈🍇🌍🦊🍕🐙🌷🚆🎲🎁")
    labels = [
        "red",
        "blue",
        "teal",
        "gold",
        "gray",
        "pink",
        "tan",
        "navy",
        "lime",
        "cyan",
    ]
    num = {"type": "integer", "minimum": 0, "maximum": 9}
    for i in range(10):
        j = (7 * i + 3) % 10
        city = cities[i]
        label = labels[j]
        yield (
            "extract",
            f"Read the ticket ID from T-{j}. Return id as a digit.",
            obj(id=num),
            {"id": j},
        )
        yield (
            "nested",
            f"Write user with nested city equal to {city}.",
            obj(user=obj(city={"enum": cities})),
            {"user": {"city": city}},
        )
        yield (
            "array",
            f"List the digits of {i}{j} in order.",
            {"type": "array", "items": num, "minItems": 2, "maxItems": 2},
            [i, j],
        )
        yield (
            "choice",
            f"Select option {j + 1} (one based) from {labels}.",
            {"enum": labels},
            label,
        )
        yield (
            "call",
            f"Represent move(x={j},y={i}) with name and args.",
            obj(name={"const": "move"}, args=obj(x=num, y=num)),
            {"name": "move", "args": {"x": j, "y": i}},
        )
        yield (
            "emoji",
            f"Copy {marks[i]} as icon.",
            obj(icon={"enum": marks}),
            {"icon": marks[i]},
        )
        values = [f'row "{k}"\n\\' for k in labels]
        yield (
            "escape",
            f"Return string row followed by a space, quoted {label}, newline and backslash.",
            {"enum": values},
            values[j],
        )
        yield (
            "arithmetic",
            f"Write {i} plus {j} as digit+digit, no spaces.",
            "root=[0-9] [+-] [0-9];",
            f"{i}+{j}",
        )


def required(s, x):
    if s.get("type") == "object":
        return isinstance(x, dict) and all(
            k in x and required(s["properties"][k], x[k]) for k in s["required"]
        )
    return True


def score(spec, g, text, expected):
    isjson = isinstance(spec, dict)

    def invalid(_):
        raise ValueError("invalid constant")

    valid = True
    try:
        x = json.loads(text, parse_constant=invalid) if isjson else text
    except ValueError:
        valid = False
        x = None
    return {
        "syntax": valid if isjson else None,
        "schema": (valid and Draft202012Validator(spec).is_valid(x))
        if isjson
        else None,
        "required": required(spec, x) if isjson and spec.get("required") else None,
        "accepted": g.accepts(text),
        "accuracy": valid
        and json.dumps(x, sort_keys=True) == json.dumps(expected, sort_keys=True),
    }


def benchmark(path, device, out, count=80, limit=32, plain=False):
    import torch

    if not 1 <= count <= 80:
        raise ValueError("count 1..80")
    torch.set_num_threads(4)
    m, t, v = load(path, device)

    def chat(p):
        return t.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )

    run_hf(m, t, chat("Warm up"), v, None, max_new_tokens=4)
    rows = []
    compiled = {}
    for index, (kind, q, spec, expected) in enumerate(tasks()):
        if index >= count:
            break
        factory = G.from_ebnf if isinstance(spec, str) else G.from_json_schema
        g = factory(spec, cache=0)
        key = compact(spec)
        if key not in compiled:
            compiled[key] = Mask(factory(spec), v)
        prompt = chat(
            q
            + (
                " Output only JSON matching " + key
                if isinstance(spec, dict)
                else " Output only text matching " + spec
            )
        )
        for mode, mask in [
            ("plain" if plain else "raw", None),
            ("prompt", None),
            ("validation", None),
            ("uncached", Mask(g, v, 0)),
            ("cached", compiled[key]),
        ]:
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            request = chat(q) if mode == "plain" else prompt
            if mode != "validation":
                r = run_hf(m, t, request, v, mask, max_new_tokens=limit)
                peak = (
                    torch.cuda.max_memory_allocated()
                    if device.startswith("cuda")
                    else 0
                )
            start = time.perf_counter()
            metrics = score(spec, g, r.text, expected)
            check = time.perf_counter() - start
            row = dict(
                task=index,
                kind=kind,
                mode=mode,
                model=Path(path).name,
                device=device,
                prompt=request,
                expected=compact(expected),
                **asdict(r),
                **metrics,
                complete=r.status == "complete",
                truncated=r.status == "truncated",
                dead_end=r.status == "dead_end",
                ram_mb=getattr(
                    psutil.Process().memory_info(),
                    "peak_wset",
                    psutil.Process().memory_info().rss,
                )
                / 2**20,
                vram_mb=peak / 2**20,
            )
            if mode == "validation":
                row["seconds"] += check
                row["rejected"] = not (
                    metrics["schema"] if isinstance(spec, dict) else metrics["accepted"]
                )
            rows.append(row)
        print(index, kind, r.status, flush=True)
        Path(out).with_suffix(".json").write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf8"
        )
    report(rows, out)


def summary(rows):
    result = []
    for mode in dict.fromkeys(r["mode"] for r in rows):
        group = [r for r in rows if r["mode"] == mode]

        def total(k, group=group):
            return sum(r[k] for r in group)

        data = {"mode": mode, "n": len(group)}
        for k in [
            "syntax",
            "schema",
            "required",
            "accepted",
            "accuracy",
            "complete",
            "truncated",
            "dead_end",
            "first",
            "seconds",
            "masking",
            "rejected",
        ]:
            xs = [r[k] for r in group if r.get(k) is not None]
            data[k] = round(statistics.mean(xs), 5) if xs else "-"
        data.update(
            tok_s=round(total("tokens") / total("seconds"), 2),
            hit=round(total("hits") / total("calls"), 4) if total("calls") else "-",
            **{k: round(max(r[k] for r in group), 1) for k in ("ram_mb", "vram_mb")},
        )
        result.append(data)
    return result


def report(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = summary(rows)
    with open(str(out) + ".csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    lines = [" | ".join(data[0]), " | ".join(["---"] * len(data[0]))] + [
        " | ".join(map(str, d.values())) for d in data
    ]
    Path(str(out) + ".md").write_text("\n".join(lines) + "\n", encoding="utf8")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, k, title in zip(
        axes,
        ["accepted", "accuracy", "tok_s"],
        ["Grammar acceptance", "Answer accuracy", "Tokens / s"],
        strict=True,
    ):
        ax.barh(
            [d["mode"] for d in data],
            [d[k] for d in data],
            color=["#778899"] * 3 + ["#188488", "#054655"],
        )
        ax.set_title(title)
        if k != "tok_s":
            ax.set_xlim(0, 1)
    fig.suptitle(rows[0]["model"] + " · " + rows[0]["device"])
    fig.tight_layout()
    fig.savefig(str(out) + ".png", dpi=150)
    plt.close(fig)
