"""The app's screens render in Spanish, with no English left over.

One Spanish run (tests.spanish_run) draws the welcome panel on a fresh folder,
then opens the yogurt pilot (a temporary copy of the Round 6 sample, written by
the welcome panel's own button) and draws each of the four tabs. Every text
the reader sees is collected:
- markdown, captions, headers, plain text, html (its visible text), tab
  labels and info / success / warning / error bodies;
- the labels, tooltips and shown options of buttons, download buttons, file
  uploaders, popovers, folds and input widgets;
- the column headers of tables, dataframes and editable grids, with their
  column labels, tooltips and choice options.

User data is taken out first: the sample's project, ingredient, measurement,
property and limit names are English and stay so. Then a text leaks English
when, as a whole word or phrase:
- it holds the English value (4 characters or more) of a translated wording
  name;
- or it holds an English stop word (see STOP_WORDS);
- or it holds a number with a decimal point (Spanish uses a comma).
"""
import re

import pytest

import wording
import wording_es
from tests.spanish_calls import NOT_LANGUAGE
from tests.spanish_run import run_in_spanish
from tests.test_wording_es_parity import IDENTICAL_OK

SPANISH_TABS = ["1 · Configurar", "2 · Preparar una ronda", "3 · Resultados",
                "4 · Revisión"]

STOP_WORDS = ("the", "and", "of", "your", "to", "with", "is", "are", "this",
              "from", "for", "not", "click", "round", "formulation", "score")

# English that reaches a Spanish screen from outside wording.py, by the whole
# collected text it is found in, and the task that fixes it.
KNOWN_OUTSIDE_WORDING = {
    # food_bo.history_frame's literal "Note" column (All formulations grid).
    "Note": "Task 10",
    # ui_batch formats the best score with a point before wording.best_column.
    "La mejor hasta ahora (F10 · 95.0)": "Task 9",
}

_SCREENS = r'''
import json, os, re, shutil, tempfile
from pathlib import Path
from streamlit.testing.v1 import AppTest
import food_bo
import sample_projects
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

# Task 9: history_frame names its number column with the literal
# "Formulation", while 3 · Results looks it up as wording.FORMULATION_CAP
# ("Formulación"): KeyError, which stops 4 · Review from being drawn. Until
# Task 9, rename the column and report that it had to.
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
SHOWN = ("markdown", "caption", "header", "subheader", "title", "text",
         "info", "success", "warning", "error")
LABELLED = ("button", "expander", "checkbox", "toggle", "radio", "selectbox",
            "multiselect", "text_input", "number_input", "text_area")
# Elements AppTest does not model: their label and help are on the proto.
PROTO_LABELLED = ("download_button", "file_uploader")


def nodes(node):
    yield node
    for child in getattr(node, "children", {}).values():
        yield from nodes(child)


def visible_html(body):
    body = re.sub(r"(?s)<(style|script)\b.*?</\1>", " ", body)
    return re.sub(r"<[^>]+>", " ", body)


def grid_texts(el):
    out = [str(c) for c in el.value.columns]
    config = json.loads(getattr(el.proto, "columns", "") or "{}")
    for column, cfg in config.items():
        if cfg.get("hidden"):
            out = [c for c in out if c != column]
            continue
        out += [cfg.get("label"), cfg.get("help")]
        out += [str(o) for o in (cfg.get("type_config") or {}).get("options") or []]
    return out


def texts(at):
    out = []
    for kind in SHOWN:
        for el in at.get(kind):
            out += [el.value, getattr(el, "help", None)]
    for kind in LABELLED:
        for el in at.get(kind):
            out += [el.label, getattr(el, "help", None)]
            out += [str(o) for o in (getattr(el, "options", None) or [])]
    for kind in ("dataframe", "table"):
        for el in at.get(kind):
            out += grid_texts(el)
    for node in nodes(at._tree):
        kind = getattr(node, "type", None)
        if kind in PROTO_LABELLED:
            out += [node.proto.label, node.proto.help]
        elif kind == "popover":
            out += [node.proto.popover.label, node.proto.popover.help]
        elif kind == "html":
            out.append(visible_html(node.proto.body))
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
# The sample's own names: user data, English in every language.
opt = food_bo.FoodOptimizer(sample_projects.ROUND6)
out["user_data"] = sorted(
    {*sample_projects.NAMES, *(v["name"] for v in opt.variables),
     *(o["name"] for o in opt.objectives), *opt.property_names,
     *(c["name"] for c in opt.quantity_constraints)})
out["template_failed"] = sorted(set(template_failed))
out["history_renamed"] = bool(history_renamed)
os.chdir(here)
shutil.rmtree(folder, ignore_errors=True)
print(json.dumps(out))
'''


@pytest.fixture(scope="module")
def screens():
    return run_in_spanish(_SCREENS)


def _whole(phrase):
    """`phrase` as a whole word or phrase."""
    return re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")


def _english_patterns():
    """English values of the translated wording names, as whole phrases."""
    names = set(wording_es.__all__) - NOT_LANGUAGE - IDENTICAL_OK
    values = {wording.EN.__dict__[n].strip() for n in names
              if isinstance(wording.EN.__dict__.get(n), str)}
    return [(v, _whole(v)) for v in sorted(values) if len(v) >= 4]


_STOP = re.compile(r"\b(" + "|".join(STOP_WORDS) + r")\b", re.IGNORECASE)
_POINT = re.compile(r"\d\.\d")


def _leaks(texts, user_data):
    """(what, text) for each collected text that leaks English, unless it
    is in KNOWN_OUTSIDE_WORDING."""
    english = _english_patterns()
    found = []
    for text in texts:
        if text in KNOWN_OUTSIDE_WORDING:
            continue
        bare = text
        for name in sorted(user_data, key=len, reverse=True):
            bare = _whole(name).sub(" ", bare)
        hits = [value for value, pattern in english if pattern.search(bare)]
        hits += [f"stop word {m.group(0)!r}" for m in _STOP.finditer(bare)]
        hits += [f"number {m.group(0)!r}" for m in _POINT.finditer(bare)]
        found += [(hit, text) for hit in hits]
    return found


def _check(screens, key, tabs=True):
    screen = screens[key]
    assert screen["exceptions"] == []
    if tabs:
        assert screen["tabs"] == SPANISH_TABS
    assert screen["texts"], "nothing collected"
    assert _leaks(screen["texts"], screens["user_data"]) == []


def test_stubs_still_needed(screens):
    """The two stubs in _SCREENS stand in for fixes still to come: Task 9
    removes the history_frame one, Task 10 the template one. When an assert
    here fails, that fix has landed: delete its stub and its assert."""
    assert screens["template_failed"]
    assert all("Nombre" in e for e in screens["template_failed"])
    assert screens["history_renamed"] is True


def test_leak_check_sees_english():
    """The check itself: each kind of leak is caught, user data is not."""
    leaks = _leaks(["Guardar", "Save changes", "Pulsa Save changes ya",
                    "Abre the libro", "Puntuación 95.0", "Note",
                    "Coconut cream (g)", "Ingredient total: 5 g"],
                   ["Coconut cream", "Ingredient total"])
    assert {text for _, text in leaks} == {
        "Save changes", "Pulsa Save changes ya", "Abre the libro",
        "Puntuación 95.0"}   # "Note" is in KNOWN_OUTSIDE_WORDING


def test_welcome_renders_in_spanish(screens):
    _check(screens, "welcome", tabs=False)
    assert "## Empieza con un ejemplo" in screens["welcome"]["texts"]


def test_setup_renders_in_spanish(screens):
    _check(screens, "setup")


def test_make_a_round_renders_in_spanish(screens):
    _check(screens, "batch")


def test_results_renders_in_spanish(screens):
    _check(screens, "results")


def test_review_renders_in_spanish(screens):
    _check(screens, "review")
