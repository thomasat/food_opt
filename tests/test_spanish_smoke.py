"""The app's screens render in Spanish, with no English left over.

One Spanish run (tests.spanish_run) draws the welcome panel on a fresh folder,
then opens the yogurt pilot (a temporary copy of the Round 6 sample, written by
the welcome panel's own button) and draws each of the four tabs. Every text
the reader sees is collected:
- markdown, captions, headers, plain text, html (its visible text), tab
  labels and info / success / warning / error bodies;
- the labels, tooltips and shown options of buttons, download buttons, file
  uploaders, popovers, folds and input widgets, and the input widgets'
  placeholders (a picker with none shows Streamlit's English default);
- the column headers of tables, dataframes and editable grids, with their
  column labels, tooltips and choice options, and their cells' text: a
  styled table's cells as drawn, and every other table's text cells (number
  cells are drawn by the webview, whose grid columns must be "localized");
- with a saved copy waiting to replace the project, the question that counts
  what each holds (plurals with n of 2 or more).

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
KNOWN_OUTSIDE_WORDING = {}

_SCREENS = r'''
import json, os, re, shutil, tempfile
from pathlib import Path
from streamlit.testing.v1 import AppTest
import food_bo
import sample_projects
import wording

APP = str(Path("app.py").resolve())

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


formats = []   # every grid number column's format, as (column, format)


def cells(el):
    """The text cells as the reader sees them: a styled table's cells as
    the Styler wrote them, otherwise the cells that hold text."""
    styler = getattr(getattr(el.proto, "arrow_data", None), "styler", None)
    if styler is not None and styler.display_values:
        from streamlit import dataframe_util
        frame = dataframe_util.convert_arrow_bytes_to_pandas_df(styler.display_values)
    else:
        frame = el.value
    return [v for v in frame.to_numpy().ravel().tolist() if isinstance(v, str)]


def grid_texts(el):
    out = [str(c) for c in el.value.columns]
    config = json.loads(getattr(el.proto, "columns", "") or "{}")
    for column, cfg in config.items():
        if cfg.get("hidden"):
            out = [c for c in out if c != column]
            continue
        out += [cfg.get("label"), cfg.get("help")]
        type_config = cfg.get("type_config") or {}
        out += [str(o) for o in type_config.get("options") or []]
        if type_config.get("format"):
            formats.append((cfg.get("label") or column, type_config["format"]))
    return out + cells(el)


def placeholder(el, kind):
    """The placeholder the webview draws: the widget's own, or for a picker
    with none, the English default Streamlit 1.55's frontend writes in its
    place (getSelectPlaceholder), which no language setting reaches."""
    own = getattr(el.proto, "placeholder", "")
    if own or kind not in ("selectbox", "multiselect"):
        return own
    many, new = kind == "multiselect", el.proto.accept_new_options
    if not el.proto.options:
        return ("Add options" if many else "Add an option") if new else "No options to select"
    if new:
        return "Choose or add options" if many else "Choose or add an option"
    return "Choose options" if many else "Choose an option"


def texts(at):
    out = []
    for kind in SHOWN:
        for el in at.get(kind):
            out += [el.value, getattr(el, "help", None)]
    for kind in LABELLED:
        for el in at.get(kind):
            out += [el.label, getattr(el, "help", None), placeholder(el, kind)]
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
    formats.clear()
    found = texts(at)
    return {"exceptions": [str(e.value) for e in at.exception],
            "tabs": [t.label for t in at.tabs],
            "texts": found, "formats": sorted(set(formats))}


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
# A saved copy offered back (Manage project): the question counts what the
# copy and the open project hold.
copy = json.loads(sample_projects._shipped_path(sample_projects.ROUND6)
                  .read_text(encoding="utf-8"))
at.session_state["_restore_candidate"] = copy
at.run()
out["restore"] = screen(at)
at.session_state["_restore_candidate"] = None
# The sample's own names: user data, English in every language.
opt = food_bo.FoodOptimizer(sample_projects.ROUND6)
out["user_data"] = sorted(
    {*sample_projects.NAMES, *(v["name"] for v in opt.variables),
     *(o["name"] for o in opt.objectives), *opt.property_names,
     *(c["name"] for c in opt.quantity_constraints),
     # The notes the sample's formulations were recorded with, stored and
     # as shown ("Engine's pick 4.1" is shown "Elegida por el motor 4.1":
     # 4.1 is the pilot's batch label, not a decimal).
     *(n for n in opt.notes_history if n),
     *(food_bo.display_note(n) for n in opt.notes_history if n),
     *(s["note"] for s in opt.skipped if s.get("note"))})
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


# Patching food_bo in a test: an assignment to one of its names, or a
# (monkeypatch.)setattr on it. Written so this file's own pattern does not
# match itself.
_STUB = re.compile(r"(?m)^\s*food_bo\.\w+\s*=[^=]"
                   r"|setattr\(\s*['\"]?food_bo\b")


def test_no_stubs_left():
    """The Spanish checks run the app as it is: no Spanish test file patches
    anything in food_bo (Task 10 removed the ingredients template stubs,
    the last of them)."""
    from pathlib import Path
    here = Path(__file__).parent
    files = sorted(here.glob("test_spanish_*.py")) + [here / "test_language_link.py"]
    assert len(files) >= 5
    stubs = [(f.name, m.group(0)) for f in files
             for m in _STUB.finditer(f.read_text(encoding="utf-8"))]
    assert stubs == []


def test_stub_check_sees_a_stub():
    # Built from parts, so this file holds no stub of its own.
    patch = "monkeypatch.set" + "attr("
    assert _STUB.search("food_bo.ingredients_template_workbook = lambda p: b''")
    assert _STUB.search(patch + "food_bo, 'x', 1)")
    assert _STUB.search(patch + '"food_bo.x", 1)')
    assert not _STUB.search("if food_bo.x == 1:")


SCREEN_KEYS = ("welcome", "setup", "batch", "results", "review", "restore")


def test_known_outside_wording_is_not_stale(screens):
    """Every exemption is still seen on some screen: an entry whose English
    has been fixed must be removed, or it would hide the next leak."""
    seen = {t for key in SCREEN_KEYS for t in screens[key]["texts"]}
    assert [t for t in KNOWN_OUTSIDE_WORDING if t not in seen] == []


def test_known_outside_wording_is_empty():
    """The release gate: no English leak may ship, so nothing is exempt."""
    assert KNOWN_OUTSIDE_WORDING == {}


def test_grid_numbers_are_localized_in_spanish(screens):
    """A printf format ("%.2f") always writes a point: in Spanish every grid
    number column is "localized" (ui_helpers.number_format)."""
    printf = [(key, column, fmt) for key in SCREEN_KEYS
              for column, fmt in screens[key]["formats"] if "%" in fmt]
    assert printf == []


def test_results_numbers_in_spanish(screens):
    """Round 6's Results show decimal commas, and no decimal point outside
    user-typed names."""
    texts = screens["results"]["texts"]
    assert any(re.search(r"\d,\d", t) for t in texts)
    user = sorted(screens["user_data"], key=len, reverse=True)
    points = []
    for text in texts:
        bare = text
        for name in user:
            bare = _whole(name).sub(" ", bare)
        if _POINT.search(bare):
            points.append(text)
    assert points == []


def test_plurals_in_spanish(screens):
    """The saved-copy question counts with Spanish plurals (n of 2 or more):
    never English "s" on a Spanish noun."""
    _check(screens, "restore")
    texts = " ".join(screens["restore"]["texts"])
    assert re.search(r"\b\d+ formulaciones\b", texts)
    assert re.search(r"\b\d+ ingredientes\b", texts)
    assert "formulacións" not in texts and "formulacions" not in texts


def test_every_picker_names_its_placeholder():
    """A select box or multiselect without placeholder= shows Streamlit's
    English default ("Choose options", Mac walk-through D1). The smoke run
    does not draw every picker (the calculation editor, the expert
    settings), so the source is read as well."""
    import ast
    from pathlib import Path
    root = Path(__file__).parent.parent
    files = [root / "app.py", root / "calculation_editor.py",
             root / "custom_records.py", *sorted(root.glob("ui_*.py"))]
    bare = [f"{f.name}:{node.lineno}" for f in files
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", None) in ("selectbox", "multiselect")
            and "placeholder" not in {k.arg for k in node.keywords}]
    assert bare == []


def test_leak_check_sees_english():
    """The check itself: each kind of leak is caught, user data is not."""
    leaks = _leaks(["Guardar", "Save changes", "Pulsa Save changes ya",
                    "Abre the libro", "Puntuación 95.0", "Note",
                    "Coconut cream (g)", "Ingredient total: 5 g"],
                   ["Coconut cream", "Ingredient total"])
    assert {text for _, text in leaks} == {
        "Save changes", "Pulsa Save changes ya", "Abre the libro",
        "Puntuación 95.0", "Note"}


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
