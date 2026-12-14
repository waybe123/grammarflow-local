import json
from pathlib import Path

import pytest

from grammarflow_local import GrammarEngine as G
from grammarflow_local.bench import score, tasks
from grammarflow_local.cli import main
from grammarflow_local.schema import compact


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("code", "let x = 42;"),
        ("csv", "12,Ada,true\n3,Bob,false"),
        ("expression", "(42+3)*5"),
        ("xml", "<item>Blue<item>X</item></item>"),
        ("command", "DRAW 43,2"),
    ],
)
def test_examples(name, text):
    g = G.from_ebnf(Path(f"examples/{name}.ebnf").read_text())
    assert g.accepts(text) and not g.accepts(text + "!")


@pytest.mark.parametrize("action", ["compile", "inspect", "schema", "validate"])
def test_cli(action, monkeypatch, capsys):
    args = ["grammarflow", action, "examples/record.json"]
    if action == "validate":
        args.append('{"label":"positive","priority":1}')
    monkeypatch.setattr("sys.argv", args)
    main()
    assert json.loads(capsys.readouterr().out)


def test_suite():
    assert len({q for _, q, _, _ in tasks()}) == 80
    for _, _, spec, target in tasks():
        if isinstance(spec, dict):
            g = G.from_json_schema(spec)
            assert all(
                v is not False for v in score(spec, g, compact(target), target).values()
            )
        else:
            assert G.from_ebnf(spec).accepts(target)
