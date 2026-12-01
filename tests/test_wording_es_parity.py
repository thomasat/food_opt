"""The Spanish twin of `wording` keeps in step with the English.

Every public English name has a Spanish twin in `wording_es`, or is listed
in tests/spanish_todo.txt until it is translated. A twin is the same kind of
value as the English: same type, same length, same keys, same signature.
"""
import inspect
import json
import types
from pathlib import Path

import pytest

import wording
import wording_es
from tests.spanish_calls import NOT_LANGUAGE, decode, load_calls
from tests.spanish_run import run_in_spanish

TODO = Path(__file__).with_name("spanish_todo.txt")

# Translated values (text, or lists of it) allowed to read exactly as the
# English, one reason each.
IDENTICAL_OK = {
    "APP_TITLE",  # The app name stays "Food Optimizer" in both languages.
    "TOTAL_ROW",  # "Total" is the same word in Spanish.
    "TOTAL_LABEL",  # "Total" is the same word in Spanish.
    "SKU_LABEL",  # "SKU" is an initialism used as is in Spain.
    "KERNEL_LABEL",  # "Kernel" is the Spanish term of art too (glossary).
    "DOES_NOT_APPLY",  # "—", a symbol.
    "SHEET_GOAL_SEPARATOR",  # " · ", a symbol.
    "TICK_BOX",  # "☐", a symbol.
    "TICKED_BOX",  # "☒", a symbol.
    "REPLAY_PREV",  # "◀", a symbol.
    "REPLAY_NEXT",  # "▶", a symbol.
    # Technical ids validated by food_bo.py; shown through a translated
    # format_func (Task 9).
    "KERNEL_OPTIONS",  # Technical ids validated by food_bo.py (see above).
    "LENGTHSCALE_PRIOR_OPTIONS",  # Technical ids validated by food_bo.py (see above).
    "NOISE_OPTIONS",  # Technical ids validated by food_bo.py (see above).
    "ACQUISITION_OPTIONS",  # Technical ids validated by food_bo.py (see above).
    # Old-file spellings the readers still accept; never shown.
    "OLD_CALCULATED_LABEL",  # Old-file spelling, never shown.
    "OLD_CALCULATED_RANGE",  # Old-file spelling, never shown.
    "OLD_COMPOSITION_LABEL",  # Old-file spelling, never shown.
    "OLD_COMPOSITION_LABEL_UNHYPHENATED",  # Old-file spelling, never shown.
    "OLD_MADE_AS_LABEL",  # Old-file spelling, never shown.
    "OLD_SINGLE_MODE",  # Old-file spelling, never shown.
    "OLD_VARIABLE_BLEND_MODE",  # Old-file spelling, never shown.
    "OLD_VARIABLE_RATIO_MODE",  # Old-file spelling, never shown.
    "OLD_WEIGHED_MODE",  # Old-file spelling, never shown.
    "PREMIX_MADE_AS_PORTIONED_WAS",  # Old-file spellings, never shown.
    "LANGUAGE_LINK_TO_SPANISH",  # A language's own name.
    "LANGUAGE_LINK_TO_ENGLISH",  # A language's own name.
}


def _english_names():
    return {n for n, v in vars(wording).items()
            if not n.startswith("_") and not isinstance(v, types.ModuleType)
            and n not in NOT_LANGUAGE}


def _todo():
    lines = (line.strip() for line in TODO.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def _translated():
    return sorted(_english_names() & set(wording_es.__all__))


def _comparable(sig):
    """A signature with text defaults blanked: a Spanish default may be the
    Spanish words for the English one (e.g. noun='tamaño de lote', or
    labels=('Mínimo', 'Máximo'))."""
    def text(value):
        return isinstance(value, str) or (
            isinstance(value, tuple) and value and all(isinstance(v, str) for v in value))
    return sig.replace(parameters=[
        p.replace(default="<text>") if text(p.default) else p
        for p in sig.parameters.values()])


def test_every_public_name_has_spanish_twin():
    names, todo = _english_names(), _todo()
    missing = names - set(dir(wording_es))
    assert missing <= todo, f"No Spanish twin and not in spanish_todo.txt: {sorted(missing - todo)}"
    assert todo <= names, f"spanish_todo.txt names no English name: {sorted(todo - names)}"
    done = todo & set(wording_es.__all__)
    assert not done, f"Translated, still in spanish_todo.txt: {sorted(done)}"


def test_all_lists_every_spanish_name():
    """Only names in wording_es.__all__ reach the app, so a Spanish name left
    out of it would silently stay English (and a stray one would add a name
    English does not have)."""
    public = {n for n, v in vars(wording_es).items()
              if not n.startswith("_") and not isinstance(v, types.ModuleType)
              and n not in NOT_LANGUAGE}
    assert len(wording_es.__all__) == len(set(wording_es.__all__))
    assert set(wording_es.__all__) == public
    assert public <= _english_names()


def test_twin_kinds_match():
    for name in _translated():
        en, es = wording.EN.__dict__[name], getattr(wording_es, name)
        assert type(es) is type(en), name
        if isinstance(en, (list, tuple)):
            assert len(es) == len(en), name
        if isinstance(en, dict):
            assert es.keys() == en.keys(), name
        if callable(en):
            assert _comparable(inspect.signature(es)) == _comparable(inspect.signature(en)), name


def test_spanish_differs_from_english():
    """Text (a str, or a list, tuple or dict holding text) reads differently
    in Spanish, unless IDENTICAL_OK says why it may not."""
    same = [n for n in _translated()
            if isinstance(wording.EN.__dict__[n], (str, list, tuple, dict))
            and n not in IDENTICAL_OK
            and getattr(wording_es, n) == wording.EN.__dict__[n]]
    assert same == []


def test_overlay_only_when_asked():
    got = run_in_spanish("import wording, json; "
                         "print(json.dumps({'l': wording.LANGUAGE, 'title': wording.APP_TITLE}))")
    assert got == {"l": "es", "title": "Food Optimizer"}
    assert wording.LANGUAGE == "en"


def test_run_in_spanish_takes_code_longer_than_a_windows_command_line():
    """Windows caps a command line at 32,767 characters; the callable test
    sends every recorded call, so the code must not travel on it."""
    filler = "x = " + repr("ñ" * 40_000) + "\n"
    got = run_in_spanish(filler + "import json, wording\n"
                         "print(json.dumps({'n': len(x), 'l': wording.LANGUAGE}))\n")
    assert got == {"n": 40_000, "l": "es"}


def test_en_and_accepted():
    assert wording.EN.APP_TITLE == wording.APP_TITLE
    assert wording.EN.NOT_SCORED == "Not scored"
    # Either language's file reads in either run (spec §7, Task 10).
    assert wording.accepted("NOT_SCORED") == ("Not scored", "Sin puntuar")
    assert wording.accepted("APP_TITLE") == ("Food Optimizer",)
    got = run_in_spanish(
        "import wording, json; "
        "wording.NOT_SCORED = 'Sin puntuar'; "
        "print(json.dumps({'en': wording.EN.APP_TITLE, "
        "'acc': wording.accepted('NOT_SCORED'), 'title': wording.accepted('APP_TITLE')}))")
    assert got == {"en": "Food Optimizer", "acc": ["Sin puntuar", "Not scored"],
                   "title": ["Food Optimizer"]}


def test_num_and_parse_number():
    assert wording.num(1.5, 2) == "1.50"
    assert wording.num(1.5) == "1.5"
    assert wording.num(12345.5, 1) == "12345.5"
    assert wording.decimal_mark("1.50 g") == "1.50 g"
    assert wording.parse_number("1.5") == 1.5
    assert wording.parse_number(" 2 ") == 2.0
    assert wording.parse_number("1,5") is None
    assert wording.parse_number("1.234,5") is None
    assert wording.parse_number("") is None
    assert wording.parse_number("   ") is None
    assert wording.parse_number("abc") is None
    got = run_in_spanish(
        "import wording as w, json; print(json.dumps({"
        "'n2': w.num(1.5, 2), 'n1': w.num(12345.5, 1), 'g': w.num(0.25), 'i': w.num(3, 0), "
        "'d': w.decimal_mark('1.50 g'), 'v': w.decimal_mark('v1.2'), "
        "'r': w.decimal_mark('Round 1. Next'), "
        "'c': w.parse_number('1,5'), 'p': w.parse_number('1.5'), "
        "'neg': w.parse_number('-0,5'), 'both': w.parse_number('1.234,5'), "
        "'blank': w.parse_number(''), 'two': w.parse_number('1,2,3')}))")
    assert got == {"n2": "1,50", "n1": "12345,5", "g": "0,25", "i": "3",
                   "d": "1,50 g", "v": "v1,2", "r": "Round 1. Next",
                   "c": 1.5, "p": 1.5, "neg": -0.5, "both": None,
                   "blank": None, "two": None}


def test_recorded_calls_cover_english_functions():
    """tests/fixtures/wording_calls.json comes from an English full run with
    FOODOPT_RECORD_WORDING_CALLS=1; it names only real functions."""
    calls = load_calls()
    functions = {n for n in _english_names() if callable(getattr(wording, n))}
    assert set(calls) <= functions
    assert any(calls.values())
    for name, recorded in calls.items():
        assert len(recorded) <= 5, name
        for call in recorded:
            decode(call)


def test_functions_callable_like_english():
    """Each translated function, called with the arguments the English one
    got during a full test run, returns what the English returns (same type)
    and never raises."""
    calls = {n: c for n, c in load_calls().items()
             if n in set(_translated()) and c}
    if not calls:
        pytest.skip("No translated function with recorded calls yet")
    english = {n: [type(getattr(wording, n)(*decode(c)[0], **decode(c)[1])).__name__
                   for c in recorded]
               for n, recorded in calls.items()}
    code = (
        "import json, wording\n"
        "from tests.spanish_calls import decode\n"
        f"calls = json.loads({json.dumps(calls)!r})\n"
        "out = {}\n"
        "for name, recorded in calls.items():\n"
        "    got = out[name] = []\n"
        "    for call in recorded:\n"
        "        args, kwargs = decode(call)\n"
        "        try:\n"
        "            got.append(type(getattr(wording, name)(*args, **kwargs)).__name__)\n"
        "        except Exception as e:\n"
        "            got.append(f'raised {type(e).__name__}: {e} with {call}')\n"
        "print(json.dumps(out))\n")
    assert run_in_spanish(code) == english


# ---------- release gates (spec §15) ----------

def test_todo_is_empty():
    """The release gate: every public English name has its Spanish twin, so
    tests/spanish_todo.txt names none and the parity test is strict."""
    assert sorted(_todo()) == []


# Spanish labels, buttons and tab names longer than 1.3 x the English + 4
# characters, kept after review, one reason each (Review Focus 5).
LABEL_LENGTH_ALLOWED = {
    # One character over; "Proyecto nuevo" is the glossary's term.
    "NEW_PROJECT_NAME_LABEL",
    # One character over; "el ejemplo de la hamburguesa" is the glossary's
    # term, and Start Here quotes this label.
    "SEE_EXAMPLE_SETUP_LABEL",
    # The glossary's technical term, shown only in Advanced model settings.
    "LENGTHSCALE_PRIOR_LABEL",
    # Three characters over; the button names the whole mode, FILL_TO_TOTAL,
    # and "Usar" tells it apart from the mode's own name (final review).
    "CALCULATION_USE_FILL_BUTTON",
}


def _label_names():
    return [n for n in _translated()
            if (n.endswith(("_LABEL", "_BUTTON")) or n.startswith(("TAB_", "REVIEW_KEY_")))
            and isinstance(wording.EN.__dict__[n], str)]


def _too_long(name):
    return len(getattr(wording_es, name)) > 1.3 * len(wording.EN.__dict__[name]) + 4


def test_spanish_label_lengths():
    """Review Focus 5, the wording part: a Spanish label much longer than
    the English crowds its button, tab or field. Each *_LABEL, *_BUTTON,
    TAB_* and REVIEW_KEY_* (a chart key's entry: a key wider than its chart
    is cut at the edge, Mac walk-through D2) text is at most 1.3 x its
    English length + 4 characters, or allowed above. (The installer's part lives in
    tests/test_windows_installer.py.)"""
    names = _label_names()
    assert len(names) > 100
    too_long = [(n, wording.EN.__dict__[n], getattr(wording_es, n)) for n in names
                if _too_long(n) and n not in LABEL_LENGTH_ALLOWED]
    assert too_long == []
    assert [n for n in sorted(LABEL_LENGTH_ALLOWED) if n not in names or not _too_long(n)] == []
