"""Built-in words in Calculation cells (spec §17).

A stored formula keeps today's English built-in words (`rest`, `batch size`,
the `of` in `% of`), so every existing project and the burger sample are
unchanged. In Spanish they are shown as `resto`, `tamaño de lote` and `% de`.
The parser reads either language's words whatever the language; what is
typed is stored in the English form. User names are never touched.

A comma has no other meaning in the formula grammar (names start with a
letter, and nothing else uses it), so in Spanish "1,5" is one and a half;
English refuses it as it always has.
"""
import pytest

import food_bo
import wording
from food_bo import (FoodOptimizer, FormulaError, canonical_formula,
                     display_formula, parse_formula)
from tests.spanish_run import run_in_spanish

NAMES = ["Flour", "Water", "Forest honey", "Rest day flour", "Cream of tartar"]


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opt = FoodOptimizer('calculations', robust=False)
    opt.add_ingredient('Flour', 10, 20, unit='g')
    opt.add_ingredient('Forest honey', 1, 5, unit='g')
    opt.add_ingredient('Water', 0, 100, unit='g')
    opt.set_formulation_total(100)
    return opt


# ------------------------------------------------------------ English --- #

def test_parser_accepts_both_languages():
    assert parse_formula("= rest", NAMES, True).rest
    assert parse_formula("= resto", NAMES, True).rest
    assert parse_formula("=RESTO", NAMES, True).rest
    english = parse_formula("= 10 % of batch size", NAMES, True)
    spanish = parse_formula("= 10 % de tamaño de lote", NAMES, True)
    assert english == spanish == food_bo.LinearForm(batch=0.1)
    assert (parse_formula("= tamaño de lote - Water", NAMES, True)
            == parse_formula("= batch size - Water", NAMES, True))
    assert (parse_formula("= 5 % de Flour", NAMES, True)
            == food_bo.LinearForm(terms={"Flour": 0.05}))


def test_english_words_stay_english():
    """English input is stored byte for byte as typed, and English display
    is the identity: no screen or workbook text changes."""
    for text in ("= rest", "=REST", "=  2 * (Flour + Water)",
                 "= 1.5 % of batch size", "= batch  size - Water",
                 "= 10 % OF Flour", "= Rest day flour * 2"):
        assert canonical_formula(text, NAMES) == text
        assert display_formula(text, NAMES) == text
        assert display_formula(text) == text


def test_spanish_words_typed_in_english_are_stored_english():
    assert canonical_formula("= resto") == "= rest"
    assert canonical_formula("= 10 % de tamaño de lote") == "= 10 % of batch size"
    assert canonical_formula("=  Tamaño de lote - Water", NAMES) == "=  batch size - Water"


@pytest.mark.parametrize("text, named", [
    ("= De Cecco pasta * 2", "De Cecco pasta"),
    ("= de + Flour", "de"),
    ("= De * 2", "De"),
    ("= 10 % of de", "de"),
])
def test_a_name_starting_with_de_is_named_whole(text, named):
    """Spanish 'de' is the percentage word only straight after '%': anywhere
    else it starts a name, and the English refusal names that name whole,
    exactly as before Spanish existed."""
    with pytest.raises(FormulaError) as e:
        parse_formula(text, NAMES, True)
    assert str(e.value) == wording.formula_unknown_name(named)


def test_de_after_a_percentage_still_reads():
    assert (parse_formula("= 10 % de Flour", NAMES, True)
            == food_bo.LinearForm(terms={"Flour": 0.1}))
    assert (parse_formula("= 10% de tamaño de lote", NAMES, True)
            == food_bo.LinearForm(batch=0.1))
    assert canonical_formula("= De Cecco pasta * 2") == "= De Cecco pasta * 2"


def test_english_still_refuses_a_decimal_comma():
    with pytest.raises(FormulaError) as e:
        parse_formula("= 1,5 % of batch size", NAMES, True)
    assert str(e.value) == wording.FORMULA_UNREADABLE
    assert canonical_formula("= 1,5 % of batch size") == "= 1,5 % of batch size"


def test_user_name_containing_rest_untouched():
    """A name holding a built-in word is never rewritten, in either
    direction, and still reads as the name."""
    for text in ("= Forest honey * 2", "= Rest day flour / 2",
                 "= 10 % of Cream of tartar", "= 10 % of Forest honey"):
        assert canonical_formula(text, NAMES) == text
        assert display_formula(text, NAMES) == text
    assert canonical_formula("= 10 % de Cream of tartar", NAMES) == \
        "= 10 % of Cream of tartar"
    assert parse_formula("= 2 * Forest honey", NAMES, True) == \
        food_bo.LinearForm(terms={"Forest honey": 2.0})


def test_a_row_called_by_a_spanish_word_keeps_its_meaning():
    """In an English project a row may be called 'tamaño de lote' or 'de':
    its formulas mean that row, as they did before Spanish existed. (A
    lone rest word is the rest in any language: formula_is_rest knows no
    names, and every reader must agree with it.)"""
    names = ["tamaño de lote", "de", "Flour"]
    assert parse_formula("= 2 * tamaño de lote", names, True) == \
        food_bo.LinearForm(terms={"tamaño de lote": 2.0})
    assert parse_formula("= 10 % of de", names, True) == \
        food_bo.LinearForm(terms={"de": 0.1})
    for text in ("= 2 * tamaño de lote", "= 10 % de", "= 10 % of de"):
        assert canonical_formula(text, names) == text
    # A row called 'de' is read as that row wherever it can be.
    assert canonical_formula("= 10 % de Flour", names) == "= 10 % de Flour"
    assert canonical_formula("= 10 % de Flour", names[:1]) == "= 10 % of Flour"


def test_set_formula_stores_english(project):
    project.set_formula('Water', '= 10 % de tamaño de lote')
    assert project._var_by_name('Water')['formula'] == '= 10 % of batch size'
    project.set_formula('Water', '= resto')
    var = project._var_by_name('Water')
    assert var['formula'] == '= rest' and var['balance']


def test_grid_stores_english(project):
    frame = project.ingredient_grid_frame()
    frame.at[3, wording.FORMULA_LABEL] = '= 2 * Forest honey + 5 % de tamaño de lote'
    errors, _ = project.apply_ingredient_grid(frame)
    assert not errors
    assert (project._var_by_name('Water')['formula']
            == '= 2 * Forest honey + 5 % of batch size')


def test_calculation_editor_english_unchanged():
    import calculation_editor
    assert calculation_editor._WORDS['size'] == 'batch size'
    assert calculation_editor._WORDS['of'] == 'of'
    assert calculation_editor._WORDS['decimal'] == '.'
    assert ' % of ' in calculation_editor._EXPRESSION_HTML
    # The component no longer spells the words itself.
    assert "'batch size'" not in calculation_editor._EXPRESSION_JS
    assert "% of" not in calculation_editor._EXPRESSION_JS


def test_calculation_editor_reads_lowest_and_highest_english():
    import calculation_editor
    assert calculation_editor._initial_number("12.5", 0) == 12.5
    assert calculation_editor._initial_number(7, 0) == 7.0
    assert calculation_editor._initial_number("", 3) == 3.0
    assert calculation_editor._initial_number(None, 3) == 3.0
    assert calculation_editor._initial_number("12,50", 3) == 3.0


# ------------------------------------------------------------ Spanish --- #

_SPANISH = r'''
import json, os, tempfile
import pandas as pd
import calculation_editor, food_bo, sample_projects, wording
from food_bo import (FoodOptimizer, FormulaError, canonical_formula,
                     display_formula, parse_formula)

os.chdir(tempfile.mkdtemp())
NAMES = ["Flour", "Water", "Forest honey", "Rest day flour", "Cream of tartar"]
out = {}
out["stored"] = canonical_formula("= 10 % de tamaño de lote")
out["stored_comma"] = canonical_formula("= 1,5 % de tamaño de lote")
out["stored_english_typed"] = canonical_formula("= 10 % of batch size")
out["shown_rest"] = display_formula("= rest")
out["shown_percent"] = display_formula("= 1.5 % of batch size")
out["shown_spelt"] = [display_formula(t, NAMES) for t in (
    "= batch  size - Water", "= 10 % OF Batch Size", "=REST")]
# A row called by the Spanish words: showing them would read as that row.
out["shown_clash"] = display_formula("= batch size + 1", ["tamaño de lote"])
out["shown_names"] = [display_formula(t, NAMES) for t in (
    "= Forest honey * 2", "= Rest day flour / 2", "= 10 % of Cream of tartar")]
out["stored_names"] = [canonical_formula(t, NAMES) for t in (
    "= Forest honey * 2", "= Rest day flour / 2", "= 10 % de Cream of tartar")]
out["parse_rest"] = [parse_formula(t, NAMES, True).rest
                     for t in ("= rest", "= resto", "=Resto")]
out["parse_comma"] = parse_formula("= 1,5 % de tamaño de lote", NAMES, True).batch
out["parse_point"] = parse_formula("= 1.5 % of batch size", NAMES, True).batch
out["parse_half"] = parse_formula("= 0,5 * Flour", NAMES, True).terms
out["refusals"] = []
for text in ("= De Cecco pasta * 2", "= de + Flour"):
    try:
        parse_formula(text, NAMES, True)
        out["refusals"].append(None)
    except FormulaError as e:
        out["refusals"].append(str(e))
out["unknown"] = [wording.formula_unknown_name(n) for n in ("De Cecco pasta", "de")]
out["shown_de_name"] = display_formula("= De Cecco pasta * 2 + 10 % of Flour")

opt = FoodOptimizer("calc", robust=False)
opt.add_ingredient("Flour", 10, 90, unit="g")
opt.add_ingredient("Forest honey", 1, 5, unit="g")
opt.add_ingredient("Water", 0, 100, unit="g")
opt.set_formulation_total(100)
opt.set_formula("Water", "= 2,5 * Forest honey + 5 % de tamaño de lote")
out["set_formula"] = opt._var_by_name("Water")["formula"]
frame = opt.ingredient_grid_frame()
shown = calculation_editor.display_frame(frame)
out["grid_shown"] = shown.at[3, wording.FORMULA_LABEL]
back = calculation_editor.canonical_frame(shown, frame)
out["grid_untouched"] = back.at[3, wording.FORMULA_LABEL]
shown.at[3, wording.FORMULA_LABEL] = "10 % de tamaño de lote + Forest honey"
back = calculation_editor.canonical_frame(shown, frame)
errors, _ = opt.apply_ingredient_grid(back)
out["grid_errors"] = [str(e) for e in errors]
out["grid_saved"] = opt._var_by_name("Water")["formula"]
out["captions"] = opt.worked_out_captions()
out["total_kept"] = opt.has_formulation_total()
out["fill"] = calculation_editor.canonical_calculation(wording.FILL_TO_TOTAL)
out["fill_english"] = calculation_editor.canonical_calculation("Fill to total")
out["words"] = calculation_editor._WORDS
out["html_of"] = " % de " in calculation_editor._EXPRESSION_HTML
out["initial"] = [calculation_editor._initial_number(v, 3)
                  for v in ("12,50", "12.5", "", "calculado")]

# The burger sample: its calculations read, and Set up shows them in Spanish.
state = sample_projects.shipped_state(sample_projects.BURGER)
burger = FoodOptimizer(sample_projects.BURGER, robust=False)
burger.import_json(state)
names = [v["name"] for v in burger.variables]
rows = [v for v in burger.variables if v.get("formula")]
out["burger_formulas"] = [v["formula"] for v in rows]
out["burger_parse"] = [bool(parse_formula(v["formula"], [n for n in names if n != v["name"]], True))
                       for v in rows]
out["burger_shown"] = [display_formula(burger._formula_text(v), names) for v in rows]
grid = calculation_editor.display_frame(burger.ingredient_grid_frame())
out["burger_grid"] = [t for t in grid[wording.FORMULA_LABEL] if t]
out["burger_captions"] = burger.worked_out_captions()
out["burger_note"] = burger.worked_out_note()
out["burger_export"] = ([v.get("formula") for v in burger.export_json()["variables"]]
                        == [v.get("formula") for v in state["variables"]])

# The workbook's Set up sheet writes the calculation in Spanish.
import io, openpyxl
book = openpyxl.load_workbook(io.BytesIO(burger.all_formulations_workbook()))
cells = [str(c.value) for ws in book for row in ws.iter_rows() for c in row
         if isinstance(c.value, str) and c.value.startswith("= ")]
out["sheet_cells"] = cells
print(json.dumps(out, ensure_ascii=False))
'''


@pytest.fixture(scope="module")
def spanish():
    return run_in_spanish(_SPANISH)


def test_spanish_formula_stored_english(spanish):
    assert spanish["stored"] == "= 10 % of batch size"
    assert spanish["stored_english_typed"] == "= 10 % of batch size"
    assert spanish["shown_rest"] == "= resto"
    assert spanish["shown_percent"] == "= 1,5 % de tamaño de lote"
    assert spanish["shown_spelt"] == ["= tamaño de lote - Water",
                                      "= 10 % de tamaño de lote", "=resto"]
    assert spanish["shown_clash"] == "= batch size + 1"
    assert spanish["parse_rest"] == [True, True, True]
    assert spanish["parse_point"] == pytest.approx(0.015)
    assert spanish["set_formula"] == "= 2.5 * Forest honey + 5 % of batch size"
    assert spanish["grid_shown"] == "2,5 * Forest honey + 5 % de tamaño de lote"
    assert spanish["grid_untouched"] == "= 2.5 * Forest honey + 5 % of batch size"
    assert spanish["grid_errors"] == []
    assert spanish["grid_saved"] == "= 10 % of batch size + Forest honey"
    assert spanish["total_kept"]
    assert spanish["fill"] == spanish["fill_english"] == "= rest"
    assert all("batch size" not in c and "% of" not in c
               for c in spanish["captions"])
    assert any("10 % de tamaño de lote + Forest honey" in c
               for c in spanish["captions"])


def test_decimal_comma_in_formula(spanish):
    """The comma has no other meaning in the grammar, so Spanish reads
    "1,5" as one and a half, and stores it with a point."""
    assert spanish["parse_comma"] == pytest.approx(0.015)
    assert spanish["stored_comma"] == "= 1.5 % of batch size"
    assert spanish["parse_half"] == {"Flour": 0.5}


def test_a_name_starting_with_de_is_named_whole_in_spanish(spanish):
    assert spanish["refusals"] == spanish["unknown"]
    assert spanish["unknown"][0] == ("No hay ningún ingrediente llamado "
                                     "De Cecco pasta; comprueba cómo se escribe.")
    assert spanish["shown_de_name"] == "= De Cecco pasta * 2 + 10 % de Flour"


def test_user_name_containing_rest_untouched_in_spanish(spanish):
    assert spanish["shown_names"] == [
        "= Forest honey * 2", "= Rest day flour / 2", "= 10 % de Cream of tartar"]
    assert spanish["stored_names"] == [
        "= Forest honey * 2", "= Rest day flour / 2", "= 10 % of Cream of tartar"]


def test_burger_sample_opens_in_spanish(spanish):
    assert spanish["burger_formulas"] == [
        "= 2.2 * (Textured pea protein + Textured soy protein)", "= rest"]
    assert spanish["burger_parse"] == [True, True]
    assert spanish["burger_shown"] == [
        "= 2,2 * (Textured pea protein + Textured soy protein)", "= resto"]
    assert spanish["burger_grid"] == [
        "2,2 * (Textured pea protein + Textured soy protein)",
        "Completar hasta el total"]
    assert len(spanish["burger_captions"]) == 2
    assert not any("rest" in c.split() or "batch size" in c or "2.2" in c
                   for c in spanish["burger_captions"])
    assert "2,2 * (Textured pea protein" in spanish["burger_note"]
    assert spanish["burger_export"]


def test_workbook_calculation_cell_in_spanish(spanish):
    assert spanish["sheet_cells"] == [
        "= 2,2 * (Textured pea protein + Textured soy protein)"]


def test_calculation_editor_words_in_spanish(spanish):
    assert spanish["words"]["size"] == "tamaño de lote"
    assert spanish["words"]["of"] == "de"
    assert spanish["words"]["decimal"] == ","
    assert spanish["html_of"]


def test_calculation_editor_reads_spanish_lowest_and_highest(spanish):
    """The grid's Lowest and Highest text cells read "12,50" in Spanish."""
    assert spanish["initial"] == [12.5, 12.5, 3.0, 3.0]


_BURGER_SETUP = r'''
import json, os, tempfile
from pathlib import Path
from streamlit.testing.v1 import AppTest
import food_bo, wording

APP = str(Path("app.py").resolve())
# Until Task 10, the shipped ingredients template raises KeyError in Spanish
# (see test_spanish_smoke's stub); answer it with an empty file.
_template = food_bo.ingredients_template_workbook


def _template_or_empty(path):
    try:
        return _template(path)
    except KeyError:
        return b""


food_bo.ingredients_template_workbook = _template_or_empty
here, folder = os.getcwd(), tempfile.mkdtemp()
os.chdir(folder)
at = AppTest.from_file(APP, default_timeout=300)
at.run()
next(b for b in [*at.main.button, *at.sidebar.button]
     if b.label == wording.SEE_EXAMPLE_SETUP_LABEL).click()
at.run()
at.session_state["main_tab"] = wording.TAB_SETUP
at.run()
grids = [[c for c in df.value[wording.FORMULA_LABEL] if c] for df in at.dataframe
         if wording.FORMULA_LABEL in df.value.columns]
captions = [c.value for c in at.caption if "water" in c.value]
os.chdir(here)
print(json.dumps({"exceptions": [str(e.value) for e in at.exception],
                  "grids": grids, "captions": captions}, ensure_ascii=False))
'''


def test_burger_set_up_shows_its_calculations_in_spanish():
    """Opened from the welcome panel, the burger example's Set up draws its
    two calculations in Spanish: the grid cells and the lines under it."""
    got = run_in_spanish(_BURGER_SETUP)
    assert got["exceptions"] == []
    assert got["grids"] == [["2,2 * (Textured pea protein + Textured soy protein)",
                             "Completar hasta el total"]]
    assert len(got["captions"]) == 2
    assert "= 2,2 * (Textured pea protein + Textured soy protein)" in got["captions"][0]
    assert "tamaño de lote" in got["captions"][1]
