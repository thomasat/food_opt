"""Calculated ingredients: the same suggestions as the app, and what the
package promises about them."""

import json

import pytest

from egbo import Optimizer
from test_parity_with_app import assert_same_rows, food_bo

SEED = 12345
RANGES = {"Oil": (5, 40), "Flour": (10, 60), "Salt": (0, 10), "Water": (0, 100)}


def taste(recipe):
    return {"Taste": max(0.0, min(10.0, 10 - (recipe["Oil"] - 22) ** 2 / 40
                                  - (recipe["Flour"] - 35) ** 2 / 90
                                  - (recipe["Salt"] - 3) ** 2 / 12))}


def package(calculations=(), total=100, ranges=RANGES):
    opt = Optimizer(seed=SEED)
    for name, (low, high) in ranges.items():
        opt.add_ingredient(name, low, high)
    opt.add_objective("Taste", 1)
    for name, text in dict(calculations).items():
        opt.set_calculation(name, text)
    if total:
        opt.set_formulation_total(total)
    return opt


@pytest.fixture
def both(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def build(calculations, total=100, ranges=RANGES, fill_limits=None):
        app = food_bo.FoodOptimizer("parity")
        app.sobol_seed = SEED
        for name, (low, high) in ranges.items():
            app.add_ingredient(name, low, high)
        app.add_objective("Taste", 1)
        for name, text in calculations.items():
            if "batch size" not in text:
                app.set_formula(name, "= rest" if text == "Fill to total"
                                else text)
        if total:
            app.set_formulation_total(total)
        for name, text in calculations.items():
            if "batch size" in text:
                app.set_formula(name, text)
        if fill_limits:
            app._balance_row()["fill_limits"] = list(fill_limits)
        return app, package(calculations, total, ranges)
    return build


def rounds(app, opt, sizes=(3, 3, 3, 2)):
    """Cold start, then the model, recording every row in both."""
    for n in sizes:
        app.set_pending_batch(None)
        a_rows, b_rows = app.ask(n), opt.ask(n)
        assert_same_rows(a_rows, b_rows)
        for i, (a, b) in enumerate(zip(a_rows, b_rows)):
            app.tell(a, taste(a), formulation_no=app.pending_batch[i]["formulation"])
            opt.tell(b, taste(b))
    return b_rows


FILL = {"Water": "Fill to total"}
RATIO = {"Salt": "= 10% of Oil"}


def test_parity_ratio(both):
    rounds(*both(RATIO))


def test_parity_ratio_without_a_total(both):
    rounds(*both(RATIO, total=None))


def test_parity_ratio_with_a_constant(both):
    rounds(*both({"Salt": "= 12 - 0.4 * Oil"}))


def test_parity_part_of_the_batch(both):
    rounds(*both({"Salt": "= 2% of batch size"}))


def test_parity_fill(both):
    rounds(*both(FILL))


def test_parity_fill_and_ratio(both):
    rounds(*both({**RATIO, **FILL}))


def test_parity_quantity_limit(both):
    app, opt = both({**RATIO, **FILL})
    for o in (app, opt):
        o.add_quantity_constraint(["Oil", "Water"], min_val=50, max_val=70)
    for row in rounds(app, opt):
        assert 50 - 1e-4 <= row["Oil"] + row["Water"] <= 70 + 1e-4


def test_parity_property_limit(both):
    app, opt = both({**RATIO, **FILL})
    fat = {"Oil": 100.0, "Flour": 1.0, "Salt": 0.0, "Water": 0.0}
    app.add_property("Fat")
    for name, value in fat.items():
        app.set_property_value(name, "Fat", value)
    opt.set_property_values("Fat", fat)
    for o in (app, opt):
        o.add_constraint("Fat", max_val=18)
    for row in rounds(app, opt):
        assert row["Oil"] + .01 * row["Flour"] <= 18 + 1e-4


def test_parity_fill_with_lowest_and_highest(both):
    ranges = {**RANGES, "Water": (30, 45)}
    for row in rounds(*both({**RATIO, **FILL}, ranges=ranges,
                            fill_limits=(30, 45))):
        assert 30 - 1e-4 <= row["Water"] <= 45 + 1e-4


def test_parity_fill_held_at_one_amount(both):
    ranges = {**RANGES, "Water": (40, 40)}
    for row in rounds(*both(FILL, ranges=ranges, fill_limits=(40, 40))):
        assert row["Water"] == pytest.approx(40, abs=1e-4)


def test_parity_own_formulation_that_ignores_the_calculation(both):
    app, opt = both({**RATIO, **FILL})
    rounds(app, opt, (3, 3))
    for own in ({"Oil": 20.0, "Flour": 30.0, "Salt": 9.0, "Water": 41.0},
                {"Oil": 20.0, "Flour": 30.0, "Salt": 9.0, "Water": 80.0}):
        app.tell(own, taste(own))
        opt.tell(own, taste(own))
    rounds(app, opt, (3,))


def test_parity_calculation_written_mid_run(both):
    app, opt = both({})
    rounds(app, opt, (3, 3))
    app.set_formula("Salt", "= 10% of Oil")
    opt.set_calculation("Salt", "10% of Oil")
    rounds(app, opt, (3,))
    app.clear_formula("Salt")
    opt.clear_calculation("Salt")
    rounds(app, opt, (3,))


# ------------------------------------------------------------ own promises


def test_every_suggestion_follows_the_calculations():
    opt = package({"Salt": "= 12 - 0.4 * Oil", **FILL})
    for n in (4, 4, 4):
        for row in opt.ask(n):
            assert row["Salt"] == pytest.approx(12 - .4 * row["Oil"], abs=1e-9)
            assert row["Water"] == pytest.approx(
                100 - row["Oil"] - row["Flour"] - row["Salt"], abs=1e-9)
            assert min(row.values()) >= -1e-4
            opt.tell({k: max(v, 0.0) for k, v in row.items()}, taste(row))


def test_a_limit_on_only_calculated_ingredients():
    opt = package({**RATIO, **FILL})
    opt.add_quantity_constraint(["Salt", "Water"], max_val=40)
    for n in (5, 4):
        for row in opt.ask(n):
            assert row["Salt"] + row["Water"] <= 40 + 1e-4
            opt.tell(row, taste(row))


def test_calculated_ingredients_are_not_searched():
    opt = package({**RATIO, **FILL})
    assert opt.active_variables() == ["Oil", "Flour"]


def test_saved_project_without_calculations_is_unchanged():
    data = package().to_dict()
    assert data["format_version"] == 1
    assert "calculation" not in json.dumps(data)


def test_saved_project_with_calculations_reopens_the_same():
    opt = package({**RATIO, **FILL})
    for row in opt.ask(5):
        opt.tell(row, taste(row))
    data = json.loads(json.dumps(opt.to_dict()))
    assert data["format_version"] == 2
    assert Optimizer.from_dict(data).ask(3) == opt.ask(3)


def test_fill_calculations_writes_only_what_is_missing():
    opt = package({**RATIO, **FILL})
    typed = {"Oil": 20, "Flour": 30, "Salt": 5}
    assert opt.fill_calculations(typed) == {**typed, "Water": 45}
    assert opt.fill_calculations({"Oil": 20, "Flour": 30}) == {
        "Oil": 20, "Flour": 30, "Salt": 2, "Water": 48}
    whole = {**typed, "Water": 1}
    assert opt.fill_calculations(whole) == whole
    with pytest.raises(ValueError, match="Oil"):
        opt.fill_calculations({"Flour": 30})


@pytest.mark.parametrize("name, text, said", [
    ("Salt", "Pepper * 2", "Pepper"),
    ("Salt", "Water + 1", "Salt → Water → Salt"),
    ("Pepper", "Oil", "Pepper"),
    ("Bake", "Oil", "Bake"),
    ("Salt", "1 - Oil", "below 0"),
    ("Salt", "Fill to total", "Salt and Water"),
])
def test_refusals_leave_the_project_as_it_was(name, text, said):
    opt = package(FILL)
    opt.add_process_parameter("Bake", 5, 10)
    before = opt.to_dict()
    with pytest.raises(ValueError, match=said):
        opt.set_calculation(name, text)
    assert opt.to_dict() == before


def test_a_calculation_that_puts_the_total_out_of_reach_is_refused():
    opt = package(ranges={"Oil": (0, 50), "Flour": (0, 50), "Salt": (0, 50)})
    opt.set_calculation("Salt", "10% of Oil")
    with pytest.raises(ValueError, match="total 100"):
        opt.set_calculation("Flour", "Oil / 2")


def test_the_batch_size_is_needed_before_generating():
    opt = package(FILL, total=None)
    with pytest.raises(ValueError, match="formulation total"):
        opt.ask(2)


def test_fill_range_nothing_can_reach_names_the_ingredient():
    opt = package(FILL, ranges={**RANGES, "Water": (90, 95)})
    with pytest.raises(ValueError, match="Water"):
        opt.ask(2)


def test_no_suggestion_has_an_amount_just_below_zero():
    for seed in (13, 14, 15):
        opt = Optimizer(seed=seed)
        opt.add_ingredient("A", 0, 80)
        opt.add_ingredient("B", 0, 80)
        opt.add_ingredient("W", 0, 100)
        opt.add_objective("Taste", 1)
        opt.set_formulation_total(100)
        opt.set_calculation("W", "Fill to total")
        for _ in range(2):
            for recipe in opt.ask(5):
                assert min(recipe.values()) >= 0
                opt.tell(recipe, {"Taste": 5 + recipe["A"] / 40})


@pytest.mark.parametrize("change", [
    lambda opt: opt.fix("B", 0),
    lambda opt: opt.set_range("B", 0, 3),
    lambda opt: opt.add_ingredient("B", 0, 3)])
def test_a_range_that_would_not_be_used_is_refused(change):
    opt = Optimizer(seed=0)
    opt.add_ingredient("A", 10, 20)
    opt.add_ingredient("B", 0, 50)
    opt.add_objective("Taste", 1)
    opt.set_calculation("B", "2 * A")
    before = opt.to_dict()
    with pytest.raises(ValueError, match="B is calculated .*clear_calculation"):
        change(opt)
    assert opt.to_dict() == before
    opt.clear_calculation("B")
    change(opt)


def test_fill_to_total_can_still_be_held_at_one_amount():
    opt = Optimizer(seed=0)
    opt.add_ingredient("A", 10, 90)
    opt.add_ingredient("B", 10, 90)
    opt.add_ingredient("W", 0, 50)
    opt.set_formulation_total(100)
    opt.set_calculation("W", "Fill to total")
    opt.fix("W", 20)
    assert [r["W"] for r in opt.ask(2)] == pytest.approx([20, 20])
