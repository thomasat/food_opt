"""Calculations typed as text: what is read, and what is refused."""

import pytest

from egbo._formulas import Form, parse, resolve
from test_parity_with_app import load_app_module

NAMES = ["Oil", "Coconut oil", "Water", "Protein", "Butter",
         "Low-fat milk", "Vitamin B12", "Vitamin B1"]

READ = [
    ("= 2.2 * Protein", 0, 0, {"Protein": 2.2}),
    ("2.2 * Protein", 0, 0, {"Protein": 2.2}),
    ("= 50% of Butter", 0, 0, {"Butter": .5}),
    ("= batch size - Water", 0, 1, {"Water": -1}),
    ("= Batch  Size − Water", 0, 1, {"Water": -1}),
    ("= (Oil + Coconut oil) / 2", 0, 0, {"Oil": .5, "Coconut oil": .5}),
    ("= coconut OIL × 3 ÷ 2 − 1", -1, 0, {"Coconut oil": 1.5}),
    ("= Low-fat milk - Oil", 0, 0, {"Low-fat milk": 1, "Oil": -1}),
    ("= Vitamin B12 + 2 * Vitamin B1", 0, 0,
     {"Vitamin B12": 1, "Vitamin B1": 2}),
    ("= -Oil + 5", 5, 0, {"Oil": -1}),
    ("= 1.5 % of batch size", 0, .015, {}),
    ("= 2 x Oil", 0, 0, {"Oil": 2}),
    ("= 7", 7, 0, {}),
]


@pytest.mark.parametrize("text, const, batch, terms", READ)
def test_reads(text, const, batch, terms):
    form = parse(text, NAMES)
    assert (form.const, form.batch) == pytest.approx((const, batch))
    assert form.terms == pytest.approx(terms)
    assert not form.rest


@pytest.mark.parametrize("text, const, batch, terms", READ)
def test_reads_the_same_as_the_app(text, const, batch, terms):
    food_bo = load_app_module()
    app = food_bo.parse_formula(
        text if text.startswith("=") else "= " + text, NAMES, True)
    form = parse(text, NAMES)
    assert (form.const, form.batch, form.terms) == (
        app.const, app.batch, app.terms)


def test_decimal_comma():
    assert parse("1,5 * Oil", NAMES).terms == {"Oil": 1.5}


@pytest.mark.parametrize(
    "text", ["Fill to total", "= fill  to TOTAL", "rest", "= REST"])
def test_fill_to_total(text):
    assert parse(text, NAMES).rest


@pytest.mark.parametrize("text, said", [
    ("A1 * 2", "A1"),
    ("SUM(Oil)", "SUM"),
    ("Sodium citrate * 2", "Sodium citrate"),
    ("Oily", "Oily"),
    ("Oil * Water", "Oil * Water"),
    ("2 / Oil", "2 / Oil"),
    ("Oil / 0", "Oil / 0"),
    ("Oil +", "Oil +"),
    ("Oil Water", "Oil Water"),
    ("(Oil", "(Oil"),
    ("Oil $ 2", "Oil $ 2"),
    ("Oil + rest", "Fill to total"),
    ("", "empty"),
    ("=", "empty"),
])
def test_refuses_and_says_what(text, said):
    with pytest.raises(ValueError) as err:
        parse(text, NAMES)
    assert said in str(err.value)
    assert "\n" not in str(err.value)


def test_resolve_writes_each_over_ingredients_without_one():
    forms = resolve({"Sum": "2 * Half + Oil", "Half": "50% of Butter"},
                    ["Sum", "Half", "Oil", "Butter"], [])
    assert list(forms) == ["Half", "Sum"]
    assert forms["Half"].terms == {"Butter": .5}
    assert forms["Sum"].terms == {"Butter": 1, "Oil": 1}


def test_resolve_fill_to_total_takes_the_others_away():
    forms = resolve({"Water": "Fill to total", "Salt": "10% of Oil"},
                    ["Water", "Salt", "Oil", "Flour"], [])
    assert forms["Water"].batch == 1
    assert forms["Water"].terms == pytest.approx({"Oil": -1.1, "Flour": -1})


@pytest.mark.parametrize("calculations, said", [
    ({"A": "B", "B": "A"}, "A → B → A"),
    ({"A": "2 * A"}, "A → A"),
    ({"A": "Fill to total", "B": "A / 2"}, "A → B → A"),
    ({"A": "Fill to total", "B": "rest"}, "A and B"),
    ({"A": "2 * Oven"}, "Oven"),
    ({"Z": "2 * A"}, "Z"),
])
def test_resolve_refuses(calculations, said):
    with pytest.raises(ValueError) as err:
        resolve(calculations, ["A", "B", "C"], ["Oven"])
    assert said in str(err.value)


def test_resolve_names_the_ingredient_whose_text_is_wrong():
    with pytest.raises(ValueError, match="^A: "):
        resolve({"A": "B *"}, ["A", "B"], [])


def test_forms_combine():
    form = Form(1, 0, {"A": 1}) + Form(0, 1, {"A": 2, "B": 1})
    assert (form - Form(1)).scaled(2) == Form(0, 2, {"A": 6, "B": 2})


def test_a_comma_that_can_mean_two_things_is_refused():
    with pytest.raises(ValueError, match='"1,000" can mean 1000 or 1.000'):
        parse("A * 1,000", ["A"])
    assert parse("0,125 * A", ["A"]).terms == {"A": 0.125}
    assert parse("2,5 * A", ["A"]).terms == {"A": 2.5}
