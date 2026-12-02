"""Arguments the English `wording` functions really get, for calling the
Spanish twins the same way (test_wording_es_parity).

Recording is off unless FOODOPT_RECORD_WORDING_CALLS=1 (see conftest.py):

    FOODOPT_RECORD_WORDING_CALLS=1 ~/.cache/food-opt/venv-locked/bin/python -m pytest tests -q

wraps every public `wording` function during that English run and writes up
to MAX_CALLS distinct argument sets per function to CALLS_FILE. Only calls
whose arguments are plain values (None, bool, int, float, str, and lists,
tuples and text-keyed dicts of them) are kept, and only calls that returned.
"""
import functools
import json
import math
import threading
import types
from pathlib import Path

CALLS_FILE = Path(__file__).with_name("fixtures") / "wording_calls.json"
MAX_CALLS = 5
# Helpers and shared values that are not language: never translated.
NOT_LANGUAGE = {"LANGUAGE", "EN", "accepted", "num", "decimal_mark", "parse_number",
                "SUPPORT_EMAIL", "on_windows"}

_recorded = {}
_lock = threading.Lock()


class NotPlain(TypeError):
    """An argument that JSON cannot carry (an engine object, a frame, …)."""


def _encode(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        value = value.item()
        if not isinstance(value, (bool, int, float)):
            raise NotPlain(type(value).__name__)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else {"__float__": repr(float(value))}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(v) for v in value]}
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {"__dict__": {k: _encode(v) for k, v in value.items()}}
    raise NotPlain(type(value).__name__)


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        if "__tuple__" in value:
            return tuple(_decode(v) for v in value["__tuple__"])
        if "__float__" in value:
            return float(value["__float__"])
        return {k: _decode(v) for k, v in value["__dict__"].items()}
    return value


def encode(args, kwargs):
    """One call as JSON-ready data; NotPlain if any argument is not plain."""
    return {"args": [_encode(a) for a in args],
            "kwargs": {k: _encode(v) for k, v in kwargs.items()}}


def decode(call):
    """(args, kwargs) back from encode()'s data."""
    return [_decode(a) for a in call["args"]], {k: _decode(v) for k, v in call["kwargs"].items()}


def load_calls():
    """{function name: [recorded call, …]} from CALLS_FILE."""
    return json.loads(CALLS_FILE.read_text(encoding="utf-8"))


def _recording(name, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            call = encode(args, kwargs)
        except NotPlain:
            call = None
        result = fn(*args, **kwargs)
        if call is not None:
            with _lock:
                kept = _recorded[name]
                if len(kept) < MAX_CALLS and call not in kept:
                    kept.append(call)
        return result
    return wrapper


def start_recording():
    """Wrap every public function of the English `wording` in a recorder."""
    import wording
    for name, value in list(vars(wording).items()):
        if (name.startswith("_") or name in NOT_LANGUAGE
                or not isinstance(value, types.FunctionType)
                or value.__module__ != "wording"):
            continue
        _recorded[name] = []
        setattr(wording, name, _recording(name, value))


def write_recording():
    """Write what start_recording() saw to CALLS_FILE (every function, [] if
    no plain call reached it)."""
    with _lock:
        data = {n: _recorded[n] for n in sorted(_recorded)}
    CALLS_FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n",
                          encoding="utf-8")
