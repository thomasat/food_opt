"""The app's screens render in Spanish, with no English wording left over.

One Spanish run (tests.spanish_run) draws the welcome panel on a fresh folder,
then opens the yogurt pilot (a temporary copy of the Round 6 sample, written by
the welcome panel's own button) and draws each of the four tabs. Every text
the reader sees is collected: markdown, captions, headers, tab labels,
info / success / warning / error bodies, and the labels, tooltips and shown
options of buttons, folds and input widgets.

A collected text leaks English when it equals the English value of a
translated wording constant (longer than 3 characters), or, for an English
value longer than 12 characters, contains it.
"""
import pytest

import wording
import wording_es
from tests.spanish_calls import NOT_LANGUAGE
from tests.spanish_run import run_in_spanish
from tests.test_wording_es_parity import IDENTICAL_OK

SPANISH_TABS = ["1 · Configurar", "2 · Preparar una ronda", "3 · Resultados",
                "4 · Revisión"]

# English that reaches a Spanish screen from outside wording.py: each entry is
# an English value found inside a collected text, exempt here until Task 9.
# None on these screens yet (the collected texts were also read by hand).
KNOWN_OUTSIDE_WORDING = set()

_SCREENS = r'''
import json, os, shutil, tempfile
from pathlib import Path
from streamlit.testing.v1 import AppTest
import food_bo
import wording

APP = str(Path("app.py").resolve())

# Task 10: the shipped ingredients template has English headers, and
# ingredients_template_workbook orders its columns by the (now Spanish)
# wording labels, so it raises KeyError on the welcome panel and on 1 · Set up,
# which stops every tab after it. Until Task 10, answer that one call with an
# empty file and report that it failed.
_template = food_bo.ingredients_template_workbook
template_failed = []


def _template_or_empty(path):
    try:
        return _template(path)
    except KeyError as e:
        template_failed.append(str(e))
        return b""


food_bo.ingredients_template_workbook = _template_or_empty

# Task 10: history_frame names its number column with the literal
# "Formulation", while 3 · Results looks it up as wording.FORMULATION_CAP
# ("Formulación"): KeyError, which stops 4 · Review from being drawn. Until
# Task 10, rename the column and report that it had to.
_history_frame = food_bo.FoodOptimizer.history_frame
history_renamed = []


def _history_frame_shown(self, *args, **kwargs):
    frame = _history_frame(self, *args, **kwargs)
    if "Formulation" in frame.columns and wording.FORMULATION_CAP not in frame.columns:
        history_renamed.append(True)
        frame = frame.rename(columns={"Formulation": wording.FORMULATION_CAP})
    return frame


food_bo.FoodOptimizer.history_frame = _history_frame_shown

# Texts shown as an element's value; labelled elements give their label,
# their tooltip and (for choices) their options as shown.
SHOWN = ("markdown", "caption", "header", "subheader", "title",
         "info", "success", "warning", "error")
LABELLED = ("button", "expander", "checkbox", "toggle", "radio", "selectbox",
            "multiselect", "text_input", "number_input", "text_area")


def texts(at):
    out = []
    for kind in SHOWN:
        out += [el.value for el in at.get(kind)]
        out += [getattr(el, "help", None) for el in at.get(kind)]
    for kind in LABELLED:
        for el in at.get(kind):
            out += [el.label, getattr(el, "help", None)]
            out += [str(o) for o in (getattr(el, "options", None) or [])]
    return [t for t in out if isinstance(t, str) and t.strip()]


def screen(at):
    return {"exceptions": [str(e.value) for e in at.exception],
            "tabs": [t.label for t in at.tabs],
            "texts": texts(at)}


out = {}
here, folder = os.getcwd(), tempfile.mkdtemp()
os.chdir(folder)   # the projects are written here, and removed at the end
at = AppTest.from_file(APP, default_timeout=300)
at.run()
out["welcome"] = screen(at)
next(b for b in at.main.button if b.label == wording.OPEN_YOGURT_LABEL).click()
at.run()
for key, tab in (("setup", wording.TAB_SETUP), ("batch", wording.TAB_BATCH),
                 ("results", wording.TAB_RESULTS), ("review", wording.TAB_INSIGHTS)):
    at.session_state["main_tab"] = tab
    at.run()
    out[key] = screen(at)
out["template_failed"] = sorted(set(template_failed))
out["history_renamed"] = bool(history_renamed)
os.chdir(here)
shutil.rmtree(folder, ignore_errors=True)
print(json.dumps(out))
'''


@pytest.fixture(scope="module")
def screens():
    return run_in_spanish(_SCREENS)


def _english_values():
    """English values of the translated str constants a leak is checked for."""
    names = (set(wording_es.__all__) - NOT_LANGUAGE - IDENTICAL_OK)
    return {wording.EN.__dict__[n] for n in names
            if isinstance(wording.EN.__dict__.get(n), str)
            and len(wording.EN.__dict__[n].strip()) > 3}


def _leaks(texts):
    english = _english_values()
    long_english = [e for e in english if len(e) > 12]
    found = []
    for text in texts:
        if text in english and text not in KNOWN_OUTSIDE_WORDING:
            found.append((text, text))
            continue
        for e in long_english:
            if e in text and e not in KNOWN_OUTSIDE_WORDING:
                found.append((e, text))
    return found


def _check(screen, tabs=True):
    assert screen["exceptions"] == []
    if tabs:
        assert screen["tabs"] == SPANISH_TABS
    assert screen["texts"], "nothing collected"
    assert _leaks(screen["texts"]) == []


def test_stubs_still_need_task_10(screens):
    """The two stubs in _SCREENS stand in for Task 10. When an assert here
    fails, Task 10 has fixed that call: delete its stub and its assert."""
    assert screens["template_failed"] == [
        "\"['Nombre', 'Mínimo', 'Máximo', 'Unidad'] not in index\""]
    assert screens["history_renamed"] is True


def test_welcome_renders_in_spanish(screens):
    _check(screens["welcome"], tabs=False)
    assert "## Empieza con un ejemplo" in screens["welcome"]["texts"]


def test_setup_renders_in_spanish(screens):
    _check(screens["setup"])


def test_make_a_round_renders_in_spanish(screens):
    _check(screens["batch"])


def test_results_renders_in_spanish(screens):
    _check(screens["results"])


def test_review_renders_in_spanish(screens):
    _check(screens["review"])
