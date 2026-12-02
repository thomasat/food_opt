"""The whole-branch review's last fixes (spec 2026-11-30-spanish-desktop):
the saved-copy file name's word, reserved names on rows a project already
has, the compared-with header in both languages, the upload preview beside
a measurement named like the Note column, two Spanish wordings, and the
import order of wording_es.

English is checked in this process, which is English; Spanish in a Spanish
run (tests.spanish_run).
"""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

import food_bo
import wording
import wording_es
from food_bo import FoodOptimizer
from tests.shared_texts import entries
from tests.spanish_run import REPO, run_in_spanish


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ------------------------------------------------------------------ #
#  Shared by both runs
# ------------------------------------------------------------------ #

def old_project_with(names, measurement=None, parts=()):
    """A project as 0.9.0 could have saved it: ingredients named `names`,
    any of which this version reserves, one unitless measurement
    (`measurement`, or Taste), and, with `parts`, a portioned pre-mix "Dry
    blend" of those parts. Written under stand-in names and renamed in the
    file, as the old version wrote them; then opened again."""
    real = {f"Oldname{i}": name for i, name in enumerate(names)}
    real["Oldmeasure"] = measurement or "Taste"
    real.update({f"Oldpart{i}": name for i, name in enumerate(parts)})
    opt = FoodOptimizer("Old")
    opt.set_amount_unit("g")
    for i, _ in enumerate(names):
        opt.add_ingredient(f"Oldname{i}", 0, 100)
    opt.add_objective("Oldmeasure", 1.0, goal="max", min_val=0, max_val=10)
    if parts:
        opt.add_premix("Dry blend", "portioned")
        opt.set_premix_parts("Dry blend", [{'name': f"Oldpart{i}", 'share': 100 / len(parts)}
                                           for i, _ in enumerate(parts)])
    path = Path("Old.pkl")
    text = path.read_text(encoding="utf-8")
    for stand_in, name in real.items():
        text = text.replace(json.dumps(stand_in), json.dumps(name))
    path.write_text(text, encoding="utf-8")
    return FoodOptimizer("Old")


def save_grid_with(opt, edits=(), add=None):
    """The ingredients grid saved with `edits` ((row, column, value)) typed
    in, and a row named `add` typed on the empty line: the refusals."""
    frame = opt.ingredient_grid_frame().copy()
    for row, column, value in edits:
        frame.loc[row, column] = value
    if add is not None:
        row = {c: None for c in frame.columns}
        row.update({wording.NAME_LABEL: add, wording.TYPE_LABEL: wording.KIND_INGREDIENT,
                    wording.LOWEST_LABEL: 0.0, wording.HIGHEST_LABEL: 10.0,
                    wording.UNIT_LABEL: "g"})
        frame.loc[len(frame) + 1] = row
    errors, _ = opt.apply_ingredient_grid(frame)
    return [[r, m] for r, m in errors]


def preview_rows(measurement):
    """The upload preview's rows for a Round whose one unitless
    measurement is `measurement`: one formulation read with a score and a
    note, one left out with a note."""
    import ui_batch
    opt = old_project_with(["Water"], measurement)
    rows = ui_batch._upload_preview_rows(
        opt, [(1, {measurement: 7.0}, "typed note")], [(2, "left out note")])
    return [{k: v for k, v in row.items()} for row in rows]


# ------------------------------------------------------------------ #
#  MINOR 1: the saved copy's file name
# ------------------------------------------------------------------ #

def test_saved_copy_file_name_is_unchanged_in_english():
    when = datetime(2026, 9, 15, 10, 30)
    assert wording.saved_copy_file_name("burger", when) == "burger copy 2026-09-15.json"


def test_saved_copy_file_name_is_spanish_in_spanish():
    done = run_in_spanish(
        "import json, datetime, wording\n"
        "print(json.dumps({'name': wording.saved_copy_file_name("
        "'burger', datetime.datetime(2026, 9, 15))}))")
    assert done["name"] == "burger copia 2026-09-15.json"


def test_app_builds_both_copy_file_names_from_wording():
    source = (REPO / "app.py").read_text(encoding="utf-8")
    assert " copy {" not in source and ' copy "' not in source
    assert source.count("wording.saved_copy_file_name(") == 2


def test_a_copy_saved_in_either_language_opens_by_its_contents():
    """Open a saved copy reads what is inside the file, whatever it is
    called: nothing finds a copy by the word in its name."""
    source = (REPO / "app.py").read_text(encoding="utf-8")
    assert 'st.file_uploader(wording.OPEN_A_SAVED_COPY, key="restore_json")' in source
    assert "json.loads(uploaded_json.read())" in source


# ------------------------------------------------------------------ #
#  MINOR 2: a reserved name on a row the project already has
# ------------------------------------------------------------------ #

def ingredients_grid_checks():
    """Run in either language: an old project's rows named like this
    version's reserved words save as they are; a new or renamed row of such
    a name is refused."""
    opt = old_project_with(["Water", "Nota", "Prueba", "Fecha de registro"])
    kept = save_grid_with(opt, [(1, wording.HIGHEST_LABEL, 90.0),
                                (2, wording.HIGHEST_LABEL, 80.0)])
    renamed = save_grid_with(opt, [(1, wording.NAME_LABEL, "Ronda")])
    added = save_grid_with(opt, add="Medido")
    # Retyped in other capitals: a rename, refused like any other.
    recased = save_grid_with(opt, [(2, wording.NAME_LABEL, "NOTA")])
    return {"kept": kept, "renamed": renamed, "added": added, "recased": recased,
            "highest": [v['bounds'][1] for v in opt.variables][:2]}


def premix_part_checks():
    """Run in either language: a pre-mix part an old project already has
    keeps its name; a new part of a reserved name is refused."""
    opt = old_project_with(["Water"], parts=["Flour", "Ingrediente"])
    out = {"parts": [p['name'] for p in opt.premixes["Dry blend"]['parts']]}
    try:
        opt.set_premix_parts("Dry blend", [{'name': "Flour", 'share': 60},
                                           {'name': "Ingrediente", 'share': 40}])
        out["kept"] = "saved"
    except ValueError as e:
        out["kept"] = str(e)
    try:
        opt.set_premix_parts("Dry blend", [{'name': "Flour", 'share': 60},
                                           {'name': "Ingrediente", 'share': 30},
                                           {'name': "Nota", 'share': 10}])
        out["added"] = "saved"
    except ValueError as e:
        out["added"] = str(e)
    return out


def test_existing_reserved_rows_save_in_english():
    done = ingredients_grid_checks()
    assert done["kept"] == []
    assert done["highest"] == [90.0, 80.0]
    assert done["renamed"] and done["renamed"][0][0] == 1
    assert done["added"] and done["added"][0][0] == 5
    assert done["recased"] and done["recased"][0][0] == 2


def test_existing_reserved_rows_save_in_spanish():
    done = run_in_spanish(
        "import json\n"
        "from tests.test_spanish_final_review import ingredients_grid_checks\n"
        "import os, tempfile; os.chdir(tempfile.mkdtemp())\n"
        "print(json.dumps(ingredients_grid_checks()))")
    assert done["kept"] == []
    assert done["highest"] == [90.0, 80.0]
    assert done["renamed"] and done["renamed"][0][0] == 1
    assert done["added"] and done["added"][0][0] == 5
    assert done["recased"] and done["recased"][0][0] == 2


def test_existing_reserved_premix_part_keeps_its_name():
    done = premix_part_checks()
    assert done["parts"] == ["Flour", "Ingrediente"]
    assert done["kept"] == "saved"
    assert done["added"] != "saved" and "Nota" in done["added"]


# ------------------------------------------------------------------ #
#  MINOR 4: the compared-with header, reserved in both languages
# ------------------------------------------------------------------ #

COMPARED_HEADERS = ("Compared with Formulation 3", "compared with the allowed amounts",
                    "Comparada con la Formulación 3", "comparada con las cantidades permitidas")


def test_compared_with_headers_reserved_in_both_languages_english_run():
    for name in COMPARED_HEADERS:
        assert food_bo.is_reserved_name(name), name
    assert not food_bo.is_reserved_name("Comparada con la temporada pasada")


def test_compared_with_headers_reserved_in_both_languages_spanish_run():
    done = run_in_spanish(
        "import json, food_bo\n"
        f"names = {COMPARED_HEADERS!r}\n"
        "print(json.dumps({n: food_bo.is_reserved_name(n) for n in names}))")
    assert all(done.values()), done


def test_compared_with_header_text_is_unchanged():
    assert wording.compared_with_column(3) == "Compared with Formulation 3"
    assert wording_es.compared_with_column(3) == "Comparada con la Formulación 3"


# ------------------------------------------------------------------ #
#  MINOR 5: the upload preview beside a measurement named like Note
# ------------------------------------------------------------------ #

def test_upload_preview_english_is_unchanged():
    rows = preview_rows("Taste")
    assert rows[0] == {"Formulation": 1, "Taste": 7.0, "Not scored": "",
                       "Note": "typed note"}
    assert rows[1] == {"Formulation": 2, "Taste": None, "Not scored": "☒",
                       "Note": "left out note"}


def test_upload_preview_keeps_a_measurement_named_note_in_spanish():
    done = run_in_spanish(
        "import json, os, tempfile; os.chdir(tempfile.mkdtemp())\n"
        "from tests.test_spanish_final_review import preview_rows\n"
        "print(json.dumps(preview_rows('Nota')))")
    assert done[0]["Nota"] == 7.0
    assert done[0]["Nota (de la aplicación)"] == "typed note"
    assert done[1]["Nota"] is None
    assert done[1]["Nota (de la aplicación)"] == "left out note"


def test_upload_preview_keeps_a_measurement_named_not_scored_in_english():
    rows = preview_rows("Not scored")
    assert rows[0]["Not scored"] == 7.0
    assert rows[1]["Not scored (app)"] == "☒"


# ------------------------------------------------------------------ #
#  MINOR 6: two Spanish wordings
# ------------------------------------------------------------------ #

def test_starting_line_says_aplicacion():
    entry = next(e for e in entries() if e["id"] == "launcher.status.starting")
    assert entry["text"]["es"]["mac"] == "Iniciando la aplicación"
    assert entry["text"]["mac"] == "Starting the app"


def test_use_fill_button_differs_from_the_mode_name():
    assert wording_es.CALCULATION_USE_FILL_BUTTON == "Usar completar hasta el total"
    assert wording_es.CALCULATION_USE_FILL_BUTTON != wording_es.FILL_TO_TOTAL
    assert wording.CALCULATION_USE_FILL_BUTTON == "Use fill to total"


# ------------------------------------------------------------------ #
#  MINOR 3: the translator notes
# ------------------------------------------------------------------ #

def test_translator_notes_hold_no_drafting_leftovers():
    source = (REPO / "wording_es.py").read_text(encoding="utf-8")
    assert "UNSURE" not in source
    assert "NEW TERMS" not in source
    assert "PUBLIC NAMES" not in source


# ------------------------------------------------------------------ #
#  MINOR 7: wording_es imported before wording
# ------------------------------------------------------------------ #

def test_importing_wording_es_first_in_spanish_fails_loudly():
    env = dict(os.environ, FOODOPT_LANGUAGE="es", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p)
    done = subprocess.run(
        [sys.executable, "-c", "import wording_es; import wording; print(wording.SAVE_A_COPY)"],
        cwd=REPO, env=env, capture_output=True, encoding="utf-8", timeout=300)
    assert done.returncode != 0, done.stdout
    assert "import wording" in done.stderr and "wording_es" in done.stderr


def test_importing_wording_es_first_in_english_is_fine():
    env = {k: v for k, v in os.environ.items() if k != "FOODOPT_LANGUAGE"}
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p)
    done = subprocess.run(
        [sys.executable, "-c", "import wording_es; import wording; print(wording.SAVE_A_COPY)"],
        cwd=REPO, env=env, capture_output=True, encoding="utf-8", timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == wording.SAVE_A_COPY
