"""Stored values stay English; files from either language read back
(spec 2026-11-30-spanish-desktop §6, §7, §8; anti-goal "a project, workbook
or ingredients file that opens in one language but not the other").

English is checked in this process, which is English; Spanish in a Spanish
run (tests.spanish_run). Code both runs share lives here as plain functions,
and the Spanish run imports it from this module.
"""
import io
import json
import os
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import load_workbook

import food_bo
import sample_projects as sp
import ui_helpers
import wording
import wording_es
from food_bo import FoodOptimizer
from tests.spanish_run import run_in_spanish


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ------------------------------------------------------------------ #
#  Shared by both runs
# ------------------------------------------------------------------ #

# What changes between two saves of the same work: the time of day.
_TIMES = ("timestamps_history", "pending_batch_created")


def neutral_project():
    """Through the engine API, in this run's language: a project from the
    shipped ingredients template, a Round of 3 with a fixed seed, the notes
    the screens write (own, repeat, not scored with and without a reason,
    edited, made earlier), saved. Returns the saved file without times."""
    opt = FoodOptimizer("Neutral")
    opt.load_ingredients_from_csv(pd.read_csv(sp.TEMPLATE_CSV))
    opt.add_objective("Taste", 1.0, min_val=0, max_val=10)
    opt.sobol_seed = 7
    opt.ask(3)
    batch = opt.pending_batch_no
    rows = [dict(r) for r in opt.pending_batch]
    own = opt.add_to_pending_batch(dict(rows[0]['recipe']),
                                   wording.OWN_FORMULATION_NOTE)
    repeat = opt.add_to_pending_batch(
        dict(rows[1]['recipe']), wording.repeat_of_formulation(rows[1]['formulation']))
    name = next(iter(rows[2]['recipe']))
    opt.edit_pending_formulations({rows[2]['formulation']: {name: 55.0}})
    edited = next(r for r in opt.pending_batch
                  if r['formulation'] == rows[2]['formulation'])
    opt.tell(rows[0]['recipe'], {"Taste": 7.0},
             formulation_no=rows[0]['formulation'], batch_no=batch, note="")
    opt.record_skipped(rows[1]['formulation'], batch, rows[1]['recipe'],
                       note=wording.NOT_SCORED)
    opt.record_skipped(edited['formulation'], batch, edited['recipe'],
                       note=wording.not_scored_with_note(edited['note']))
    pending = {r['formulation']: r for r in opt.pending_batch}
    opt.tell(pending[own]['recipe'], {"Taste": 6.0}, formulation_no=own,
             batch_no=batch, note=pending[own]['note'])
    opt.tell(pending[repeat]['recipe'], {"Taste": 6.5}, formulation_no=repeat,
             batch_no=batch,
             note=wording.amounts_as_weighed_note(pending[repeat]['note']))
    opt.set_pending_batch(None)
    opt.import_formulation({name: 50.0}, {"Taste": 5.0}, note=wording.IMPORTED_NOTE)
    # A Fill to total row, typed the way this language writes it, and a
    # second Round left open with a result half entered: its draft note is
    # the app's own repeat note, in this language.
    opt.add_ingredient("Water", 0, 100, unit="g")
    opt.set_formulation_total(100)
    opt.set_formula("Water", f"= {wording.REST_TOKEN}")
    opt.ask(2)
    first = opt.pending_batch[0]['formulation']
    opt.save_result_drafts({first: {"results": {"Taste": 4.0},
                                    "note": wording.repeat_of_formulation(1),
                                    "not_scored": False}})
    opt.save()
    saved = json.loads(Path("Neutral.pkl").read_text(encoding="utf-8"))
    for key in _TIMES:
        saved.pop(key, None)
    return saved


def fill_round_workbook(data, numbers):
    """The Round workbook `data` filled in the way a bench does, whatever
    its language: all measurements of the first formulation, all of the
    second with a note of the bench's own, and the third's Not scored box
    ticked. Found by the write-in cells, not by any label."""
    book = load_workbook(io.BytesIO(data))
    sheet = next(ws for ws in book.worksheets if ws.sheet_state == "visible"
                 and any(c.value == wording.TICK_BOX and not c.protection.locked
                         for row in ws for c in row))
    column = {}
    for row in sheet.iter_rows():
        for cell in row:
            match = re.fullmatch(r"\S+ (\d+)", str(cell.value or ""))
            if match and int(match.group(1)) in numbers:
                column.setdefault(int(match.group(1)), (cell.row, cell.column))
    filled = {numbers[0]: ([9, 5, 4, 8], None, None),
              numbers[1]: ([7, 6.5, 5, 6], None, "lumpy"),
              numbers[2]: ([], wording.TICKED_BOX, None)}
    for number, (values, tick, note) in filled.items():
        top, col = column[number]
        cells = [sheet.cell(r, col) for r in range(top + 1, sheet.max_row + 1)
                 if not sheet.cell(r, col).protection.locked]
        tick_at = next(i for i, c in enumerate(cells) if c.value == wording.TICK_BOX)
        for cell, value in zip(cells[:tick_at], values):
            cell.value = value
        if tick:
            cells[tick_at].value = tick
        if note:
            cells[tick_at + 1].value = note
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def read_round_workbook(project_dir, path):
    """The Round 6 sample in `project_dir` reads the workbook at `path` the
    way Save uploaded results does: [(number, results, note)] and the not
    scored [(number, note)], with the lots and the actual amounts."""
    path = os.path.abspath(path)
    with _inside(project_dir):
        opt = FoodOptimizer(sp.ROUND6)
        with open(path, "rb") as fh:
            upload = opt.results_from_workbook(fh)
        sheet, weighed, lots = food_bo.uploaded_parts(upload)
        parsed, left_out = opt.parse_batch_results(
            sheet, opt.pending_batch, with_skipped=True, weighed=weighed)
    return {"parsed": [[int(n), {k: float(v) for k, v in r.items()}, note]
                       for n, r, note in parsed],
            "skipped": [[int(n), note] for n, note in left_out],
            "lots": lots, "weighed": {str(k): v for k, v in weighed.items()}}


def round6_workbook(project_dir, print_pack=False):
    with _inside(project_dir):
        opt = FoodOptimizer(sp.ROUND6)
        return opt.workbook_bytes(opt.pending_batch, None, print_pack=print_pack)


class _inside:
    """Work in `folder` (projects are files in the working folder)."""
    def __init__(self, folder):
        self.folder = folder

    def __enter__(self):
        self.here = os.getcwd()
        os.chdir(self.folder)

    def __exit__(self, *exc):
        os.chdir(self.here)


def _round6_dir(tmp_path):
    folder = tmp_path / "projects"
    folder.mkdir()
    shutil.copy(sp.SAMPLE_DIR / f"{sp.ROUND6}.json", folder / f"{sp.ROUND6}.pkl")
    return folder


def _spanish(code):
    """Run `code` in Spanish with this module's helpers imported."""
    return run_in_spanish("import json, os\n"
                          "from tests.test_spanish_files import *\n" + code)


# ------------------------------------------------------------------ #
#  Project files
# ------------------------------------------------------------------ #

def test_project_json_language_neutral(tmp_path):
    english = neutral_project()
    folder = tmp_path / "es"
    folder.mkdir()
    spanish = _spanish(f"os.chdir({str(folder)!r})\n"
                       "print(json.dumps(neutral_project()))")
    assert spanish == json.loads(json.dumps(english))
    notes = {*english["notes_history"], *(s["note"] for s in english["skipped"])}
    assert wording.EN.IMPORTED_NOTE in notes
    assert wording.EN.OWN_FORMULATION_NOTE in notes
    assert wording.EN.NOT_SCORED in notes
    assert f"{wording.EN.NOT_SCORED} · {wording.EN.EDITED_FORMULATION}" in notes
    assert any(n.startswith(wording.EN.AMOUNTS_AS_WEIGHED) for n in notes)
    water = next(v for v in english["variables"] if v["name"] == "Water")
    assert water["formula"] == "= rest" and water["balance"] is True
    assert [d["note"] for d in english["result_drafts"].values()] == [
        "Repeat of Formulation 1"]
    assert english["pending_batch"]


def test_display_note_english_is_the_identity():
    for note in ("", "Not scored", "Not scored · burner", "Made earlier",
                 "Engine's pick 6.1", "Own formulation", "Repeat of Formulation 3",
                 "Actual amounts · lumpy", "Edited formulation", "anything"):
        assert food_bo.display_note(note) == note
        assert food_bo.stored_note(note) == note


def test_display_note_in_spanish():
    got = _spanish(r'''
import food_bo, wording, sample_projects
stored = ["Not scored", "Not scored · se quemó", "Made earlier",
          "Engine's pick 6.1", "Own formulation", "Repeat of Formulation 3",
          "Actual amounts · Not scored · lumpy", "Edited formulation",
          "Random starting set 1.1", "Made earlier today", ""]
print(json.dumps({"shown": [food_bo.display_note(s) for s in stored],
                  "back": [food_bo.stored_note(food_bo.display_note(s)) for s in stored],
                  "stored": stored}))
''')
    assert got["back"] == got["stored"]
    assert got["shown"] == [
        "Sin puntuar", "Sin puntuar · se quemó", "Preparada antes",
        "Elegida por el motor 6.1", "Formulación propia",
        "Repetición de la Formulación 3",
        "Cantidades reales · Sin puntuar · lumpy", "Formulación editada",
        "Random starting set 1.1", "Made earlier today", ""]


def test_own_source_reads_the_stored_note_in_spanish():
    got = _spanish(r'''
import food_bo, wording
print(json.dumps({"own": wording.own_source(food_bo.display_note("Own formulation")),
                  "kind": wording.OWN_FORMULATION_KIND}))
''')
    assert got["own"] == got["kind"]


# ------------------------------------------------------------------ #
#  Round workbooks, across languages
# ------------------------------------------------------------------ #

_NUMBERS = [16, 17, 18]


def test_workbook_cross_language_roundtrip(tmp_path):
    folder = _round6_dir(tmp_path)
    # English workbook: read in English, and in Spanish.
    en_file = tmp_path / "en.xlsx"
    en_file.write_bytes(fill_round_workbook(round6_workbook(folder), _NUMBERS))
    english_reads_english = read_round_workbook(folder, en_file)
    spanish_reads_english = _spanish(
        f"print(json.dumps(read_round_workbook({str(folder)!r}, {str(en_file)!r})))")
    # Spanish workbook: read in Spanish, and in English.
    es_blank = tmp_path / "es-blank.xlsx"
    _spanish(f"open({str(es_blank)!r}, 'wb').write(round6_workbook({str(folder)!r}))\n"
             "print(json.dumps({}))")
    sheets = load_workbook(es_blank).sheetnames
    assert wording_es.OVERVIEW_SHEET in sheets and wording_es.RESULTS_SHEET in sheets
    es_file = tmp_path / "es.xlsx"
    es_file.write_bytes(fill_round_workbook(es_blank.read_bytes(), _NUMBERS))
    spanish_reads_spanish = _spanish(
        f"print(json.dumps(read_round_workbook({str(folder)!r}, {str(es_file)!r})))")
    english_reads_spanish = read_round_workbook(folder, es_file)

    expected = json.loads(json.dumps(english_reads_english))
    assert [n for n, _, _ in expected["parsed"]] == [16, 17]
    assert expected["parsed"][1][1]["Creaminess"] == 6.5
    assert expected["parsed"][1][2] == "lumpy"
    assert [n for n, _ in expected["skipped"]] == [18]
    assert spanish_reads_english == expected
    assert spanish_reads_spanish == expected
    assert json.loads(json.dumps(english_reads_spanish)) == expected


def test_shipped_round6_results_file_reads_in_spanish(tmp_path):
    """The pilot's own results workbook (English, shipped) opens in Spanish
    with the same results as in English."""
    folder = _round6_dir(tmp_path)
    expected = json.loads(json.dumps(read_round_workbook(folder, sp.ROUND6_RESULTS)))
    assert [n for n, _, _ in expected["parsed"]] == [16, 17, 18]
    assert _spanish(f"print(json.dumps(read_round_workbook({str(folder)!r}, "
                    f"{str(sp.ROUND6_RESULTS)!r})))") == expected


def fill_actual_and_lot(data):
    """The Round 6 workbook with results (fill_round_workbook), one Actual
    amount for Formulation 16 and one lot, found by either language's
    labels."""
    book = load_workbook(io.BytesIO(fill_round_workbook(data, _NUMBERS)))
    headings = {wording.EN.ACTUAL_SHEET_HEADING, wording_es.ACTUAL_SHEET_HEADING}
    lots = {wording.EN.LOT_COLUMN, wording_es.LOT_COLUMN}
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value in headings:
                    header = cell.row + 2
                    col = next(c.column for c in sheet[header]
                               if str(c.value or "").endswith(" 16"))
                    sheet.cell(header + 1, col).value = 52.5
                if cell.value in lots and cell.column > 1:
                    target = next(sheet.cell(r, cell.column)
                                  for r in range(cell.row + 1, sheet.max_row + 1)
                                  if not sheet.cell(r, cell.column).protection.locked)
                    target.value = "L-77"
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def test_actual_amounts_and_lots_cross_language(tmp_path):
    folder = _round6_dir(tmp_path)
    with _inside(folder):
        opt = FoodOptimizer(sp.ROUND6)
        opt.set_records("actual", True)
        opt.set_records("lot", True)
    en_file = tmp_path / "en.xlsx"
    en_file.write_bytes(fill_actual_and_lot(round6_workbook(folder)))
    expected = json.loads(json.dumps(read_round_workbook(folder, en_file)))
    assert expected["weighed"] == {"16": {"Coconut cream": 52.5}}
    assert list(expected["lots"].values()) == ["L-77"]
    assert expected["parsed"][0][2].startswith(wording.EN.AMOUNTS_AS_WEIGHED)
    assert _spanish(f"print(json.dumps(read_round_workbook({str(folder)!r}, "
                    f"{str(en_file)!r})))") == expected
    es_file = tmp_path / "es.xlsx"
    _spanish(f"open({str(es_file)!r}, 'wb').write(fill_actual_and_lot("
             f"round6_workbook({str(folder)!r})))\n"
             "print(json.dumps({}))")
    assert json.loads(json.dumps(read_round_workbook(folder, es_file))) == expected


def test_print_pack_workbook_cross_language(tmp_path):
    """The print pack (a Round sheet and a sheet per formulation) reads
    back in the other language too."""
    folder = _round6_dir(tmp_path)
    en_file = tmp_path / "en.xlsx"
    en_file.write_bytes(fill_round_workbook(round6_workbook(folder, True), _NUMBERS))
    expected = json.loads(json.dumps(read_round_workbook(folder, en_file)))
    assert [n for n, _, _ in expected["parsed"]] == [16, 17]
    assert _spanish(f"print(json.dumps(read_round_workbook({str(folder)!r}, "
                    f"{str(en_file)!r})))") == expected
    es_file = tmp_path / "es.xlsx"
    _spanish(f"open({str(es_file)!r}, 'wb').write(fill_round_workbook("
             f"round6_workbook({str(folder)!r}, True), {_NUMBERS!r}))\n"
             "print(json.dumps({}))")
    assert json.loads(json.dumps(read_round_workbook(folder, es_file))) == expected


_LONG = "Very long dry blend name for the sheet"


def premix_project(name="Premix"):
    """The burger sample with its Dry blend renamed to a long name, and a
    Round of 3 open: its workbook has a pre-mix sheet (Preparation)."""
    text = (sp.BURGER_DIR / f"{sp.BURGER}.json").read_text(encoding="utf-8")
    state = json.loads(text.replace("Dry blend", _LONG))
    state["project_name"] = name
    Path(f"{name}.pkl").write_text(json.dumps(state), encoding="utf-8")
    opt = FoodOptimizer(name)
    if not opt.pending_batch:
        opt.sobol_seed = 3
        opt.ask(3)
    return opt


def premix_workbook_read(path):
    """The premix project reads the workbook at `path`: lots and results."""
    opt = FoodOptimizer("Premix")
    with open(path, "rb") as fh:
        upload = opt.results_from_workbook(fh)
    sheet, weighed, lots = food_bo.uploaded_parts(upload)
    parsed, left_out = opt.parse_batch_results(
        sheet, opt.pending_batch, with_skipped=True, weighed=weighed)
    return {"parsed": [[int(n), {k: float(v) for k, v in r.items()}, note]
                       for n, r, note in parsed],
            "skipped": [[int(n), note] for n, note in left_out],
            "lots": lots}


def fill_premix_workbook(data, numbers, lot):
    """Results as fill_round_workbook, and the pre-mix's lot written on its
    preparation page (the unlocked cell beside the pre-mix lot label)."""
    book = load_workbook(io.BytesIO(fill_round_workbook(data, numbers)))
    labels = {wording.EN.PREMIX_LOT_LABEL, wording_es.PREMIX_LOT_LABEL}
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            if row and str(row[0].value or "").strip() in labels:
                target = next(c for c in row[1:] if not c.protection.locked)
                target.value = lot
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def test_premix_workbook_cross_language(tmp_path):
    opt = premix_project()
    numbers = [r['formulation'] for r in opt.pending_batch]
    for print_pack in (False, True):
        en_file = tmp_path / f"en{print_pack}.xlsx"
        en_file.write_bytes(fill_premix_workbook(
            opt.workbook_bytes(opt.pending_batch, None, print_pack=print_pack),
            numbers, "LOT-7"))
        expected = json.loads(json.dumps(premix_workbook_read(en_file)))
        assert expected["lots"].get(_LONG) == "LOT-7"
        assert len(expected["parsed"]) == 2
        got = _spanish(f"os.chdir({str(tmp_path)!r})\n"
                       f"print(json.dumps(premix_workbook_read({str(en_file)!r})))")
        assert got == expected
        es_file = tmp_path / f"es{print_pack}.xlsx"
        _spanish(f"os.chdir({str(tmp_path)!r})\n"
                 "opt = FoodOptimizer('Premix')\n"
                 f"open({str(es_file)!r}, 'wb').write(fill_premix_workbook("
                 f"opt.workbook_bytes(opt.pending_batch, None, print_pack={print_pack}), "
                 f"{numbers!r}, 'LOT-7'))\n"
                 "print(json.dumps({}))")
        assert json.loads(json.dumps(premix_workbook_read(es_file))) == expected


def sheet_titles():
    """Every sheet name of the workbooks the app writes, in this run's
    language: a Round (both layouts) with a long pre-mix name, the All
    formulations download and the ingredients template."""
    opt = premix_project("Titles")
    out = []
    for print_pack in (False, True):
        out += load_workbook(io.BytesIO(opt.workbook_bytes(
            opt.pending_batch, None, print_pack=print_pack))).sheetnames
    r6 = FoodOptimizer(sp.ROUND6)
    out += load_workbook(io.BytesIO(r6.all_formulations_workbook())).sheetnames
    out += load_workbook(io.BytesIO(food_bo.ingredients_template_workbook(
        sp.TEMPLATE_CSV))).sheetnames
    return out


# ------------------------------------------------------------------ #
#  User names that are the app's words in the other language (R12)
# ------------------------------------------------------------------ #

# Ingredients of an existing project, named before those names were
# reserved: each is a label the app writes in the other language.
_CLASHING = ("Nota", "Medido", "Prueba 2", "Note")


def clashing_project(folder):
    """A project saved before R11, with ingredients named Nota, Medido,
    Prueba 2 and Note (one unit, so the formulation pages print the bare
    names), lots and actual amounts recorded, and a Round of 3 open. Written
    as a file, the way an older version saved it."""
    with _inside(folder):
        opt = FoodOptimizer("Clash")
        opt.load_ingredients_from_csv(pd.DataFrame({
            "Name": ["Ing A", "Ing B", "Ing C", "Ing D"], "Lowest": [10] * 4,
            "Highest": [20] * 4, "Unit": ["g"] * 4}))
        opt.add_objective("Taste", 1.0, min_val=0, max_val=10)
        opt.set_records("actual", True)
        opt.set_records("lot", True)
        text = Path("Clash.pkl").read_text(encoding="utf-8")
        for old, new in zip(("Ing A", "Ing B", "Ing C", "Ing D"), _CLASHING):
            text = text.replace(old, new)
        Path("Clash.pkl").write_text(text, encoding="utf-8")
        opt = FoodOptimizer("Clash")
        opt.sobol_seed = 5
        opt.ask(3)
        return [r['formulation'] for r in opt.pending_batch]


def fill_actual_and_lots_everywhere(data, first):
    """Results (fill_round_workbook), then an Actual amount for every
    ingredient of formulation `first` (11, 12, … in row order) and a lot for
    every ingredient, in either layout and either language. Found by the
    write-in cells under the app's own headers."""
    numbers = [first, first + 1, first + 2]
    book = load_workbook(io.BytesIO(fill_round_workbook(data, numbers)))
    actual_words = {wording.EN.ACTUAL_COLUMN, wording_es.ACTUAL_COLUMN}
    headings = {wording.EN.ACTUAL_SHEET_HEADING, wording_es.ACTUAL_SHEET_HEADING}
    lot_words = {wording.EN.LOT_COLUMN, wording_es.LOT_COLUMN}
    pages = {f"{wording.EN.FORMULATION_CAP} {first}",
             f"{wording_es.FORMULATION_CAP} {first}"}
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                value = str(cell.value or "")
                below = range(cell.row + 1, sheet.max_row + 1)
                if value in headings:            # compact: the Actual matrix
                    header = cell.row + 2
                    col = next(c.column for c in sheet[header]
                               if str(c.value or "").endswith(f" {first}"))
                    for k, r in enumerate(range(header + 1, header + 1 + len(_CLASHING))):
                        sheet.cell(r, col).value = 11.0 + k
                elif (sheet.title in pages and cell.protection.locked
                      and value.split(" (")[0] in actual_words):   # print pack page
                    rows = {}            # each ingredient's own (first) row
                    for r in below:
                        label = str(sheet.cell(r, 2).value or "").split(" (")[0]
                        if label in _CLASHING:
                            rows.setdefault(label, r)
                    for k, r in enumerate(rows.values()):
                        sheet.cell(r, cell.column).value = 11.0 + k
                elif value in lot_words and cell.row > 1:
                    for r in below:
                        target = sheet.cell(r, cell.column)
                        label = str(sheet.cell(r, 1).value or "").split(" (")[0]
                        if label in _CLASHING and not target.protection.locked:
                            target.value = f"L-{label}"
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def clash_read(folder, path):
    with _inside(folder):
        opt = FoodOptimizer("Clash")
        with open(path, "rb") as fh:
            upload = opt.results_from_workbook(fh)
    _, weighed, lots = food_bo.uploaded_parts(upload)
    return {"weighed": {str(k): v for k, v in weighed.items()}, "lots": lots}


def clash_workbook(folder, print_pack):
    with _inside(folder):
        opt = FoodOptimizer("Clash")
        return opt.workbook_bytes(opt.pending_batch, None, print_pack=print_pack)


_CLASH_WEIGHED = {name: 11.0 + k for k, name in enumerate(_CLASHING)}
_CLASH_LOTS = {name: f"L-{name}" for name in _CLASHING}


@pytest.mark.parametrize("print_pack", [False, True])
def test_user_names_like_app_words_keep_their_data_in_english(tmp_path, print_pack):
    """An existing English project whose ingredients are named Nota, Medido
    and Prueba 2 (Spanish labels) reads its own workbook back in English
    with every Actual amount and lot."""
    first = clashing_project(tmp_path)[0]
    path = tmp_path / "clash.xlsx"
    path.write_bytes(fill_actual_and_lots_everywhere(
        clash_workbook(tmp_path, print_pack), first))
    got = clash_read(tmp_path, path)
    assert got["weighed"] == {str(first): _CLASH_WEIGHED}
    assert got["lots"] == _CLASH_LOTS


@pytest.mark.parametrize("print_pack", [False, True])
def test_user_names_like_app_words_keep_their_data_in_spanish(tmp_path, print_pack):
    """The same project in Spanish: "Note" is the English label, "Nota" and
    "Medido" are Spanish labels; a workbook from either language keeps
    every Actual amount and lot."""
    first = clashing_project(tmp_path)[0]
    en_path = tmp_path / "en.xlsx"
    en_path.write_bytes(fill_actual_and_lots_everywhere(
        clash_workbook(tmp_path, print_pack), first))
    es_path = tmp_path / "es.xlsx"
    got = _spanish(
        f"open({str(es_path)!r}, 'wb').write(fill_actual_and_lots_everywhere("
        f"clash_workbook({str(tmp_path)!r}, {print_pack}), {first}))\n"
        f"print(json.dumps([clash_read({str(tmp_path)!r}, {str(es_path)!r}), "
        f"clash_read({str(tmp_path)!r}, {str(en_path)!r})]))")
    for read in got:
        assert read == {"weighed": {str(first): _CLASH_WEIGHED}, "lots": _CLASH_LOTS}
    assert clash_read(tmp_path, es_path) == got[0]


def parse_with_measurement(name, header_case=None):
    """A project whose one measurement is called `name` reads a results
    sheet with that column (and no Note or Not scored column)."""
    opt = FoodOptimizer("Measured")
    if not opt.variables:
        opt.load_ingredients_from_csv(pd.DataFrame({
            "Name": ["Agua"], "Lowest": [10], "Highest": [20], "Unit": ["g"]}))
        opt.add_objective("Placeholder", 1.0, min_val=0, max_val=10)
        text = Path("Measured.pkl").read_text(encoding="utf-8").replace(
            "Placeholder", name)
        Path("Measured.pkl").write_text(text, encoding="utf-8")
        opt = FoodOptimizer("Measured")
        opt.sobol_seed = 1
        opt.ask(1)
    number = opt.pending_batch[0]['formulation']
    frame = pd.DataFrame({"Formulation": [number], header_case or name: [7]})
    parsed, skipped = opt.parse_batch_results(frame, opt.pending_batch,
                                              with_skipped=True)
    return {"parsed": [[int(n), r, note] for n, r, note in parsed],
            "skipped": [[int(n), note] for n, note in skipped]}


@pytest.mark.parametrize("name", ["Nota", "Sin puntuar", "Note", "Not scored"])
def test_a_measurement_column_is_never_note_or_not_scored(tmp_path, name):
    """A column headed with one of the project's measurement names is that
    measurement, in either language, never the Note or Not scored column."""
    folder = tmp_path / name.replace(" ", "_")
    folder.mkdir()
    with _inside(folder):
        english = parse_with_measurement(name)
    spanish = _spanish(f"os.chdir({str(folder)!r})\n"
                       f"print(json.dumps(parse_with_measurement({name!r})))")
    for got in (english, spanish):
        assert got["parsed"][0][1] == {name: 7.0}
        assert got["parsed"][0][2] == ""
        assert got["skipped"] == []


def measured_project(names):
    """A project saved before those names were reserved, whose measurements
    are `names` (in importance order, no units), with a Round of 3 open."""
    opt = FoodOptimizer("Measures")
    opt.load_ingredients_from_csv(pd.DataFrame({
        "Name": ["Agua", "Sal"], "Lowest": [10, 1], "Highest": [20, 3],
        "Unit": ["g", "g"]}))
    for k, _ in enumerate(names):
        opt.add_objective(f"Placeholder{k}", 1.0 - k / 4, min_val=0, max_val=10)
    text = Path("Measures.pkl").read_text(encoding="utf-8")
    for k, name in enumerate(names):
        text = text.replace(f"Placeholder{k}", name)
    Path("Measures.pkl").write_text(text, encoding="utf-8")
    opt = FoodOptimizer("Measures")
    opt.sobol_seed = 3
    opt.ask(3)


_ROUND_FILL = {0: ([9, 5], None, None), 1: ([7, 6.5], None, "lumpy"),
               2: ([], wording.TICKED_BOX, None)}


def fill_formulation_pages(data, numbers):
    """The print pack filled on the formulation pages only (the round sheet
    left empty), as fill_round_workbook fills the round sheet, whatever the
    language. On each page the measurement cells are the write-in cells of
    the Measured column between the row that heads it (Goal beside it) and
    the Not scored box; the note box is the next one under the box."""
    book = load_workbook(io.BytesIO(data))
    goals = {wording.EN.GOAL_LABEL, wording_es.GOAL_LABEL}
    for k, number in enumerate(numbers):
        values, tick, note = _ROUND_FILL[k]
        sheet = next(ws for ws in book.worksheets if ws.title in (
            f"{wording.EN.FORMULATION_CAP} {number}",
            f"{wording_es.FORMULATION_CAP} {number}"))
        head = next(c.row for row in sheet.iter_rows() for c in row
                    if c.column == 3 and c.value in goals)
        box = next(r for r in range(head + 1, sheet.max_row + 1)
                   if sheet.cell(r, 4).value == wording.TICK_BOX)
        cells = [sheet.cell(r, 4) for r in range(head + 1, box)
                 if not sheet.cell(r, 4).protection.locked]
        for cell, value in zip(cells, values):
            cell.value = value
        if tick:
            sheet.cell(box, 4).value = tick
        if note:
            next(sheet.cell(r, 4) for r in range(box + 1, sheet.max_row + 1)
                 if not sheet.cell(r, 4).protection.locked).value = note
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def measured_workbooks():
    """This run's Round workbook filled three ways (the first two
    formulations measured, the second with a note, the third's Not scored
    ticked): the compact workbook's Results sheet, the print pack's round
    sheet, and the print pack's formulation pages only. Saved as
    <language>_<way>.xlsx."""
    opt = FoodOptimizer("Measures")
    numbers = [r['formulation'] for r in opt.pending_batch]
    compact = opt.workbook_bytes(opt.pending_batch, None, print_pack=False)
    pack = opt.workbook_bytes(opt.pending_batch, None, print_pack=True)
    for way, data in (("compact", fill_round_workbook(compact, numbers)),
                      ("round", fill_round_workbook(pack, numbers)),
                      ("pages", fill_formulation_pages(pack, numbers))):
        Path(f"{wording.LANGUAGE}_{way}.xlsx").write_bytes(data)


def measured_reads():
    """Every workbook here read as Save uploaded results reads one."""
    out = {}
    for path in sorted(Path(".").glob("*.xlsx")):
        opt = FoodOptimizer("Measures")
        with open(path, "rb") as fh:
            upload = opt.results_from_workbook(fh)
        sheet, weighed, _ = food_bo.uploaded_parts(upload)
        parsed, skipped = opt.parse_batch_results(
            sheet, opt.pending_batch, with_skipped=True, weighed=weighed)
        out[path.name] = {"parsed": [[int(n), {k: float(v) for k, v in r.items()}, note]
                                     for n, r, note in parsed],
                          "skipped": [[int(n), note] for n, note in skipped]}
    return out


@pytest.mark.parametrize("names", [
    ("Taste", "Nota"), ("Taste", "Note"), ("Nota",), ("Note",),
    # Named like the block's heading or its column header.
    ("Measurements", "Taste"), ("Measurement", "Taste"),
    ("Taste", "Mediciones"), ("Medición",)])
def test_measurement_named_like_the_note_row_reads_back(tmp_path, names):
    """A measurement named like one of the write-in block's own rows (Nota,
    Note, Measurements, Medición, …: a project saved before the names were
    reserved, or a name never reserved), read back through
    results_from_workbook in both runs, from both languages' workbooks,
    filled on the compact Results sheet, on the print pack's round sheet,
    and on its formulation pages only: every value, the Not scored tick and
    the bench's note survive. With that one measurement alone the file is
    read, not refused as empty."""
    measured_project(names)
    measured_workbooks()                                   # English files
    spanish = _spanish(f"os.chdir({str(tmp_path)!r})\n"
                       "measured_workbooks()\n"            # Spanish files
                       "print(json.dumps(measured_reads()))")
    english = measured_reads()
    first, second = [9.0, 5.0], [7.0, 6.5]
    expected = {"parsed": [[1, dict(zip(names, first)), ""],
                           [2, dict(zip(names, second)), "lumpy"]],
                "skipped": [[3, ""]]}
    files = sorted(f"{lang}_{way}.xlsx" for lang in ("en", "es")
                   for way in ("compact", "round", "pages"))
    assert sorted(english) == files and sorted(spanish) == files
    for name in files:
        assert english[name] == expected, (name, english[name])
        assert spanish[name] == expected, (name, spanish[name])


def test_a_measurement_row_deleted_from_the_round_sheet_is_refused():
    """A measurement row taken out of the round sheet's block is not read
    off its neighbour or the tick row: the file is refused, naming it."""
    measured_project(("Taste", "Firmness"))
    opt = FoodOptimizer("Measures")
    numbers = [r['formulation'] for r in opt.pending_batch]
    book = load_workbook(io.BytesIO(fill_round_workbook(
        opt.workbook_bytes(opt.pending_batch, None, print_pack=True), numbers)))
    sheet = book.worksheets[0]
    row = next(c.row for c in sheet["A"] if str(c.value or "").startswith("Firmness"))
    sheet.delete_rows(row)
    out = io.BytesIO()
    book.save(out)
    out.seek(0)
    with pytest.raises(ValueError) as refused:
        opt.results_from_workbook(out)
    assert str(refused.value) == wording.workbook_measurement_missing(
        "Firmness", sheet.title)


def note_headers(names):
    """The Note and Not scored headers of the All formulations tables, for
    a project whose measurements are `names`, after one result."""
    measured_project(names)
    opt = FoodOptimizer("Measures")
    row = opt.pending_batch[0]
    opt.tell(row['recipe'], {n: 5.0 for n in names},
             formulation_no=row['formulation'], note="kept")
    shown = opt.history_frame()
    export = opt.history_export_frame()
    return {"shown": [c for c in shown.columns if c not in names][-1],
            "export": [c for c in export.columns if c not in names][-2:],
            "note": shown[[c for c in shown.columns if c not in names][-1]].tolist()}


@pytest.mark.parametrize("names, english, spanish", [
    (("Taste", "Note"), "Note (app)", "Nota"),
    (("Taste", "Nota"), "Note", "Nota (de la aplicación)")])
def test_note_column_beside_a_measurement_of_that_name(tmp_path, names, english, spanish):
    """A measurement called like the Note column: the tables head the app's
    column 'Note (app)' in this run's language, never the other
    language's word, and the measurement keeps its own column."""
    got = note_headers(names)
    assert got["shown"] == english and got["note"] == ["kept"]
    assert got["export"] == [wording.NOT_SCORED, english]
    folder = tmp_path / "es"
    folder.mkdir()
    es = _spanish(f"os.chdir({str(folder)!r})\n"
                  f"print(json.dumps(note_headers({names!r})))")
    assert es["shown"] == spanish and es["note"] == ["kept"]
    assert es["export"] == [wording_es.NOT_SCORED, spanish]


def test_sheet_names_fit_excel_in_both_languages(tmp_path):
    """Every sheet name the app writes fits Excel's 31 characters, in
    Spanish as in English: a long pre-mix name is cut the same way."""
    shutil.copy(sp.SAMPLE_DIR / f"{sp.ROUND6}.json", f"{sp.ROUND6}.pkl")
    english = sheet_titles()
    spanish = _spanish(f"os.chdir({str(tmp_path)!r})\n"
                       "print(json.dumps({'titles': sheet_titles()}))")["titles"]
    assert len(spanish) == len(english)
    for title in english + spanish:
        assert len(title) <= 31, title
    assert wording.premix_sheet_name(_LONG)[:31] in english
    assert wording_es.premix_sheet_name(_LONG)[:31] in spanish
    assert wording_es.ALL_FORMULATIONS_SHEET in spanish


# ------------------------------------------------------------------ #
#  Ingredients files
# ------------------------------------------------------------------ #

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name


def load_ingredients_csv(text):
    """An ingredients CSV read the way 1 · Set up reads one: the bounds of
    each row, or the refusal."""
    df = ui_helpers.read_uploaded_csv(_Upload(text.encode("utf-8"), "f.csv"))
    opt = FoodOptimizer("Ingredients")
    try:
        opt.load_ingredients_from_csv(df)
    except ValueError as e:
        return {"error": str(e)}
    out = {"bounds": {v['name']: list(v['bounds']) for v in opt.variables},
           "units": {v['name']: v.get('unit') for v in opt.variables}}
    # The formulas as stored (saved to the file), when the file has any.
    opt.save()
    stored = json.loads(Path("Ingredients.pkl").read_text(encoding="utf-8"))
    formulas = {v['name']: v['formula'] for v in stored['variables'] if v.get('formula')}
    if formulas:
        out["formulas"] = formulas
    return out


def test_ingredients_file_spanish_headers():
    spanish_file = 'Nombre,Mínimo,Máximo,Unidad\nAgua,"0,5","2",g\n'
    english_file = "Name,Lowest,Highest,Unit\nAgua,0.5,2,g\n"
    got = _spanish(f"print(json.dumps([load_ingredients_csv({spanish_file!r}), "
                   f"load_ingredients_csv({english_file!r})]))")
    assert got[0] == {"bounds": {"Agua": [0.5, 2.0]}, "units": {"Agua": "g"}}
    assert got[1] == got[0]
    # English reads the Spanish headers too (a file from a Spanish run).
    assert load_ingredients_csv("Nombre,Mínimo,Máximo,Unidad\nAgua,0.5,2,g\n") == got[0]
    # A decimal comma stays a refusal in English, as it always was.
    assert "error" in load_ingredients_csv(spanish_file)


def test_ingredients_file_spanish_premix_words_and_rest():
    """The words a Spanish file writes in Preparation, Part of and
    Calculation read in either language, and the English ones in Spanish."""
    spanish_file = ("Nombre,Parte de,Preparación,Mínimo,Máximo,Composición (%),Cálculo,Unidad\n"
                    "Mezcla seca,,Premezcla: proporciones fijas,10,20,,,g\n"
                    "Harina,Mezcla seca,,,,60,,g\n"
                    "Sal,Mezcla seca,,,,40,,g\n"
                    "Agua,,,0,100,,completar hasta el total,g\n")
    english_file = ("Name,Part of,Preparation,Lowest,Highest,Composition (%),Calculation,Unit\n"
                    "Mezcla seca,,Pre-mix: keep proportions fixed,10,20,,,g\n"
                    "Harina,Mezcla seca,,,,60,,g\n"
                    "Sal,Mezcla seca,,,,40,,g\n"
                    "Agua,,,0,100,,fill to total,g\n")
    english = load_ingredients_csv(english_file)
    assert "error" not in english, english
    assert english["formulas"] == {"Agua": "= rest"}
    assert load_ingredients_csv(spanish_file) == english
    got = _spanish(f"print(json.dumps([load_ingredients_csv({spanish_file!r}), "
                   f"load_ingredients_csv({english_file!r})]))")
    assert got == [english, english]
    # The Spanish "completar hasta el total" row is stored "= rest".
    assert got[0]["formulas"] == {"Agua": "= rest"}


def test_template_workbook_in_spanish_has_spanish_headers():
    got = _spanish(r'''
import io, food_bo, sample_projects as sp
from openpyxl import load_workbook
book = load_workbook(io.BytesIO(food_bo.ingredients_template_workbook(sp.TEMPLATE_CSV)))
sheet = book.worksheets[0]
print(json.dumps({"title": sheet.title,
                  "headers": [c.value for c in sheet[1]]}))
''')
    assert got["title"] == wording_es.INGREDIENTS_SHEET
    assert got["headers"][:4] == ["Nombre", "Mínimo", "Máximo", "Unidad"]
    assert wording_es.FORMULA_LABEL in got["headers"]
    assert "Fat per 100 g" in got["headers"]          # user data, as shipped


def test_template_workbook_english_unchanged():
    book = load_workbook(io.BytesIO(food_bo.ingredients_template_workbook(sp.TEMPLATE_CSV)))
    assert [c.value for c in book.worksheets[0][1]][:4] == ["Name", "Lowest", "Highest", "Unit"]


def test_reserved_name_is_refused_in_both_languages():
    """A row named "Nota" (Spanish for the Note column) is refused in both
    languages, as "Note" is: a file opens the same way in either."""
    for row in ("Nota", "Note", "Sin puntuar", "Ingrediente"):
        text = f"Name,Lowest,Highest,Unit\n{row},0,1,g\n"
        english = load_ingredients_csv(text)
        assert "error" in english, row
        spanish = _spanish(f"print(json.dumps(load_ingredients_csv({text!r})))")
        assert "error" in spanish, row
    assert food_bo.is_reserved_name("Nota")
    assert food_bo.is_reserved_name("Puntuación global")


# ------------------------------------------------------------------ #
#  Results files and numbers
# ------------------------------------------------------------------ #

def parse_one_result(text, formulation_header="Formulation"):
    """Round 6 reads a results sheet of one row whose Consistency cell is
    the text `text`: the results, or the refusal."""
    opt = FoodOptimizer(sp.ROUND6)
    frame = pd.DataFrame({formulation_header: [16], "Consistency": [text],
                          "Creaminess": ["5"], "Tanginess": [4],
                          "Uniformity": [13]})
    try:
        parsed = opt.parse_batch_results(frame, opt.pending_batch)
    except ValueError as e:
        return {"error": str(e)}
    return {"results": parsed[0][1]}


def test_results_csv_decimal_comma_spanish(tmp_path):
    shutil.copy(sp.SAMPLE_DIR / f"{sp.ROUND6}.json", f"{sp.ROUND6}.pkl")
    got = _spanish(f"os.chdir({str(tmp_path)!r})\n"
                   "print(json.dumps([parse_one_result('7,5'), "
                   "parse_one_result('7.5', 'Formulación')]))")
    assert got[0]["results"]["Consistency"] == 7.5
    assert got[1]["results"]["Consistency"] == 7.5
    english = parse_one_result("7,5")
    assert english == {"error": wording.formulation_value_not_a_number(
        16, "Consistency", "7,5")}
    assert parse_one_result("7.5", "Formulación")["results"]["Consistency"] == 7.5


def test_parse_number_reads_cell_numbers():
    assert wording.parse_number(7) == 7.0
    assert wording.parse_number(7.5) == 7.5
    assert isinstance(wording.parse_number(7), float)
    for value in (True, False, None, float("nan"), float("inf"), "1,5"):
        assert wording.parse_number(value) is None
    got = _spanish("import wording\n"
                   "print(json.dumps([wording.parse_number(3), wording.parse_number(2.5),"
                   " wording.parse_number(True), wording.parse_number(float('nan')),"
                   " wording.parse_number('1,5')]))")
    assert got == [3.0, 2.5, None, None, 1.5]


def test_accepted_holds_both_languages_in_either_run():
    assert wording.accepted("NOTE") == ("Note", "Nota")
    assert wording.accepted("TICK_BOX") == ("☐",)
    got = _spanish("import wording\nprint(json.dumps(wording.accepted('NOTE')))")
    assert got == ["Nota", "Note"]


def test_word_lists_hold_english_in_spanish():
    got = _spanish(r'''
import food_bo, wording
print(json.dumps({"points": food_bo.scale_outside_message("Crunch", 12, 0, 10, "points"),
                  "puntos": food_bo.scale_outside_message("Crunch", 12, 0, 10, "puntos")}))
''')
    assert got["points"] == got["puntos"]
    assert "points" not in got["points"]


# ------------------------------------------------------------------ #
#  Smaller fixes found on the way
# ------------------------------------------------------------------ #

def test_decimal_comma_never_touches_the_unit_text():
    got = _spanish(r'''
import food_bo
print(json.dumps(food_bo._per_unit_text(2.5, "v1.2 units")))
''')
    assert got == "2,5 v1.2 units"
    assert food_bo._per_unit_text(2.5, "v1.2 units") == "2.5 v1.2 units"


def test_lengthscale_prior_options_agree_in_spanish():
    """"Escala de longitud" is feminine: its three options read
    predeterminada, larga, corta; the noise options keep predeterminado."""
    got = _spanish(r'''
import ui_setup
print(json.dumps({"prior": [ui_setup._prior_label(o) for o in ("default", "long", "short")],
                  "noise": ui_setup._option_label("default")}))
''')
    assert got == {"prior": ["predeterminada", "larga", "corta"],
                   "noise": "predeterminado"}
    import ui_setup
    assert [ui_setup._prior_label(o) for o in ("default", "long", "short")] == [
        "default", "long", "short"]
