import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from grammarflow_local import FSM, Limit
from grammarflow_local import GrammarEngine as G


@pytest.mark.parametrize(
    "source",
    [
        "",
        "root=;",
        "root=x;",
        "root=root;",
        'root="a";extra="b";',
        'root="a"|;',
        'root="a"',
        "root=[z-a];",
        'root="a";root="b";',
        'root=("a";',
        'root=__import__("os");',
        "root=[é];",
    ],
)
def test_bad(source):
    with pytest.raises(ValueError):
        G.from_ebnf(source)


def test_recursive():
    g = G.from_ebnf('root="(" root ")" | "π";', cache=2)
    assert g.accepts("((π))")
    assert g.allowed_chars(g.initial, "(πx") == {"(", "π"}
    assert g.allowed_bytes(g.initial) == {40, 207}
    assert not g.accepts("((π)")
    assert g.step.cache_info().currsize <= 2
    with pytest.raises(Limit):
        g.feed("(" * 300)
    with pytest.raises(Limit):
        G.from_ebnf('root="x";', states=1)
    with pytest.raises(Limit):
        G.from_ebnf('root=root "x"|"y";', depth=8)


def test_fsm():
    f = FSM({0: {48: 1}, 1: {}}, {1})
    assert f.step(0, 48) in f.final
    with pytest.raises(ValueError):
        f.step(1, 48)


@pytest.mark.parametrize("s", ["-1.0", "0", "-0", "1e+9", "2E-4", "12345"])
def test_numbers(s):
    assert G.from_json_schema({"type": "number"}).accepts(s)


@pytest.mark.parametrize("s", ["+1", "01", "1.", "1E", "NaN", "--1", ".2", "1e++2"])
def test_bad_numbers(s):
    assert not G.from_json_schema({"type": "number"}).accepts(s)


@given(st.text())
def test_strings(s):
    g = G.from_json_schema({"type": "string"})
    for ascii_only in (True, False):
        assert g.accepts(json.dumps(s, ensure_ascii=ascii_only))


@pytest.mark.parametrize(
    "data",
    [
        b'"\xc0\x80"',
        b'"\xed\xa0\x80"',
        b'"\xf4\x90\x80\x80"',
        b'"\xe0\x80\x80"',
        b'"\n"',
        b'"\\q"',
        b'"\\u000"',
    ],
)
def test_invalid_utf(data):
    assert not G.from_json_schema({"type": "string"}).accepts(data)


def test_optional():
    g = G.from_json_schema(
        {
            "type": "object",
            "properties": {
                "a": {"type": "null"},
                "b": {"type": "boolean"},
                "c": {"type": "integer"},
            },
            "required": ["b"],
            "additionalProperties": False,
        }
    )
    for s in ['{"b":true}', '{"a":null,"b":false,"c":0}', '{"b":false,"c":-23}']:
        assert g.accepts(s)
    for s in ["{}", '{"a":null}', '{"b":false,"d":2}', '{"b":true,}']:
        assert not g.accepts(s)


def test_bounds():
    g = G.from_json_schema(
        {
            "type": "array",
            "minItems": 1,
            "maxItems": 2,
            "items": {"type": "integer", "minimum": -1, "maximum": 2},
        }
    )
    assert g.accepts("[-1,2]") and g.accepts("[0]")
    assert all(not g.accepts(x) for x in ("[]", "[3]", "[1,2,0]", "[1.0]"))
    g = G.from_json_schema({"type": "string", "pattern": "^[A-Z]+$"})
    assert g.accepts('"ABC"') and not g.accepts('"Ab"')


@pytest.mark.parametrize(
    "s",
    [
        {"oneOf": []},
        {"type": "integer", "maximum": 1},
        {"type": "number", "minimum": 0},
        {"type": "string", "pattern": "abc"},
        {"enum": []},
        {"enum": ["a"], "const": "b"},
        {"type": "array", "items": {"type": "null"}, "minItems": 3, "maxItems": 1},
        {"type": "object", "required": ["a"]},
    ],
)
def test_unsupported(s):
    from jsonschema import SchemaError

    with pytest.raises((ValueError, SchemaError)):
        G.from_json_schema(s)
