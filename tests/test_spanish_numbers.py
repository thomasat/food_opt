"""Numbers, plurals and dates outside wording.py follow the language.

English stays exactly as it was (checked in this process, which is English);
Spanish is checked in a Spanish run (tests.spanish_run): a decimal comma in
the numbers we write, "localized" grid columns, a chart number locale, Spanish
plurals and Spain-style dates.
"""
from datetime import date, datetime

import altair as alt
import pandas as pd

import food_bo
import ui_helpers
import wording
from tests.spanish_run import run_in_spanish


# ------------------------------------------------------------ English --- #

def test_number_format_english_unchanged():
    assert ui_helpers.number_format("%.2f") == "%.2f"
    assert ui_helpers.number_format("%.1f") == "%.1f"


def test_localize_chart_english_is_the_same_chart():
    chart = alt.Chart(pd.DataFrame({"a": [1.5]})).mark_point().encode(x="a:Q")
    assert ui_helpers.localize_chart(chart) is chart


def test_plural_english_unchanged():
    assert wording.plural(1, wording.FORMULATION) == "1 formulation"
    assert wording.plural(0, wording.FORMULATION) == "0 formulations"
    assert wording.plural(3, wording.PROCESS_SETTING) == "3 process settings"
    assert ui_helpers.plural(2, wording.ROW) == "2 rows"


def test_dates_english_unchanged():
    moment = datetime(2026, 9, 3, 14, 32)
    assert wording.day_month(moment) == f"{moment:%d %b}".lstrip("0") == "3 Sep"
    assert wording.date_shown(date(2026, 9, 3)) == "2026-09-03"


def test_model_option_labels_english_are_the_ids():
    ids = (wording.KERNEL_OPTIONS + wording.LENGTHSCALE_PRIOR_OPTIONS
           + wording.NOISE_OPTIONS + wording.ACQUISITION_OPTIONS)
    assert wording.MODEL_OPTION_LABELS == {i: i for i in ids}


def test_composition_basis_english_unchanged():
    assert wording.BY_MASS == "by mass"
    assert wording.shared_unit_basis("ml") == "on a shared ml basis"


# ------------------------------------------------------------ Spanish --- #

_SPANISH = r'''
import json
from datetime import date, datetime
import altair as alt
import pandas as pd
import food_bo, ui_helpers, ui_insights, wording

chart = (alt.Chart(pd.DataFrame({"a": [1.5]})).mark_point().encode(x="a:Q")
         .configure_axis(labelFontSize=11))
spec = ui_helpers.localize_chart(chart).to_dict()
row = {"Lowest": "12,50", "Highest": "12.5", "Bad": "1,2,3", "Words": "abc"}
out = {
    "format": ui_helpers.number_format("%.2f"),
    "locale": spec["config"]["locale"],
    "axis_kept": spec["config"].get("axis"),
    "door": ui_insights._vega_spec(chart)["config"].get("locale"),
    "plural": {w: [wording.plural(n, w) for n in (0, 1, 2)]
               for w in (wording.FORMULATION, wording.INGREDIENT,
                         wording.PROCESS_SETTING, wording.LIMIT,
                         wording.MEASUREMENT, wording.ROW)},
    "helpers_plural": ui_helpers.plural(3, wording.FORMULATION),
    "day_month": [wording.day_month(datetime(2026, m, 30 if m != 2 else 3, 9, 5))
                  for m in range(1, 13)],
    "date_shown": wording.date_shown(date(2026, 11, 30)),
    "options": wording.MODEL_OPTION_LABELS,
    "tiny": wording.FIXED_TINY_NOISE_CAPTION,
    "basis": [wording.BY_MASS, wording.shared_unit_basis("ml")],
    "fmt_amount": food_bo.fmt_amount(12.5, "g"),
    "fmt_setting": food_bo.fmt_setting(188.494, "°C"),
    "limit_number": food_bo.limit_number(98.69051),
    "placeholder": food_bo.amount_range_placeholder(0.5, 60),
    "scale": food_bo.scale_outside_message("Firmeza", 12.5, 0, 10.5, "N"),
    "outside": food_bo.outside_message("Sal", 2.5, 0.5, 1.5, "g",
                                       wording.ALLOWED_AMOUNTS),
    "cells": {c: food_bo._number_cell(row, c) for c in row},
}
print(json.dumps(out, ensure_ascii=False))
'''


def _spanish():
    if not hasattr(_spanish, "out"):
        _spanish.out = run_in_spanish(_SPANISH)
    return _spanish.out


def test_number_format_spanish_localized():
    assert _spanish()["format"] == "localized"


def test_chart_locale_spanish():
    out = _spanish()
    assert out["locale"]["number"]["decimal"] == ","
    assert out["locale"]["number"]["thousands"] == "."
    # The chart's own config is kept beside the locale.
    assert out["axis_kept"] == {"labelFontSize": 11}
    # The app's one chart door (ui_insights._vega_spec) sends it.
    assert out["door"] == out["locale"]


def test_plural_spanish():
    assert _spanish()["plural"] == {
        "formulación": ["0 formulaciones", "1 formulación", "2 formulaciones"],
        "ingrediente": ["0 ingredientes", "1 ingrediente", "2 ingredientes"],
        "parámetro de proceso": ["0 parámetros de proceso",
                                 "1 parámetro de proceso",
                                 "2 parámetros de proceso"],
        "límite": ["0 límites", "1 límite", "2 límites"],
        "medición": ["0 mediciones", "1 medición", "2 mediciones"],
        "fila": ["0 filas", "1 fila", "2 filas"],
    }
    assert _spanish()["helpers_plural"] == "3 formulaciones"


def test_dates_spanish():
    out = _spanish()
    assert out["day_month"] == [
        "30 ene.", "3 feb.", "30 mar.", "30 abr.", "30 may.", "30 jun.",
        "30 jul.", "30 ago.", "30 sept.", "30 oct.", "30 nov.", "30 dic."]
    assert out["date_shown"] == "30/11/2026"


def test_model_option_labels_spanish():
    out = _spanish()
    labels = out["options"]
    assert labels.keys() == wording.MODEL_OPTION_LABELS.keys()
    for option in ("default", "long", "short", "low", "fixed_tiny", "linear"):
        assert labels[option] != option, option
    # The caption names the two noise options as the dropdown shows them.
    assert labels["fixed_tiny"] in out["tiny"]
    assert labels["default"] in out["tiny"]
    assert "fixed_tiny" not in out["tiny"] and "default" not in out["tiny"]


def test_composition_basis_spanish():
    by_mass, shared = _spanish()["basis"]
    assert by_mass != "by mass" and "ml" in shared and "basis" not in shared


def test_food_bo_numbers_spanish():
    out = _spanish()
    assert out["fmt_amount"] == "12,50 g"
    assert out["fmt_setting"] == "188,49 °C"
    assert out["limit_number"] == "98,6905"
    assert out["placeholder"] == "0,5–60"
    assert "12,5 N" in out["scale"] and "10,5" in out["scale"]
    assert "2,5 g" in out["outside"] and "0,5" in out["outside"]
    assert " is outside " not in out["outside"] and " to " not in out["outside"]


def test_grid_text_cells_read_a_decimal_comma_in_spanish():
    cells = _spanish()["cells"]
    assert cells["Lowest"] == [12.5, True]
    assert cells["Highest"] == [12.5, True]
    assert cells["Bad"] == [None, False]
    assert cells["Words"] == [None, False]


def test_grid_text_cells_refuse_a_comma_in_english():
    assert food_bo._number_cell({"Lowest": "12,50"}, "Lowest") == (None, False)
    assert food_bo._number_cell({"Lowest": "12.50"}, "Lowest") == (12.5, True)
