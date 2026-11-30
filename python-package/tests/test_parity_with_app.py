"""Parity with the app: egbo.Optimizer and food_bo.FoodOptimizer, driven
through the same seeded rounds, must suggest the same formulations."""

import importlib
import os
import sys
from pathlib import Path

import pytest

from egbo import Optimizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_app_module():
    """food_bo, or a skip; a failure when EGBO_REQUIRE_PARITY=1 (CI)."""
    if os.environ.get("EGBO_REQUIRE_PARITY") == "1":
        try:
            return importlib.import_module("food_bo")
        except ImportError as exc:
            raise RuntimeError(
                f"EGBO_REQUIRE_PARITY=1 but food_bo cannot be imported: {exc}"
            ) from exc
    return pytest.importorskip("food_bo")


food_bo = load_app_module()

SEED = 12345
PROTEIN = {"A": 20.0, "B": 2.0, "C": 0.0}


def toy(recipe):
    """One deterministic tasting result for any suggestion."""
    taste = 10 - (recipe["A"] - 30) ** 2 / 50 - (recipe["B"] - 20) ** 2 / 80
    return {"Taste": max(0.0, min(10.0, taste))}


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = food_bo.FoodOptimizer("parity")
    app.sobol_seed = SEED
    return app, Optimizer(seed=SEED)


def build(pair, *, quantity_limit=False, total=False, protein=False):
    app, opt = pair
    for o in (app, opt):
        o.add_ingredient("A", 0, 60)
        o.add_ingredient("B", 0, 50)
        o.add_ingredient("C", 0, 40)
        o.add_objective("Taste", 1)
        if quantity_limit:
            o.add_quantity_constraint(["A", "B"], max_val=70)
        if total:
            o.set_formulation_total(100)
    if protein:
        app.add_property("Protein")
        for name, value in PROTEIN.items():
            app.set_property_value(name, "Protein", value)
        opt.set_property_values("Protein", PROTEIN)
        for o in (app, opt):
            o.add_constraint("Protein", min_val=8)
    return app, opt


def assert_same_rows(app_rows, pkg_rows):
    assert len(app_rows) == len(pkg_rows)
    for a, b in zip(app_rows, pkg_rows):
        assert set(a) == set(b)
        for key in a:
            assert b[key] == pytest.approx(a[key], abs=1e-8), key


def ask_both(app, opt, n):
    """Ask both for n; assert the rows and their numbers match."""
    app.set_pending_batch(None)
    app_rows = app.ask(n)
    pkg_rows = opt.ask(n)
    assert_same_rows(app_rows, pkg_rows)
    assert ([r["formulation"] for r in app.pending_batch]
            == [r["formulation"] for r in opt.pending()])
    return app_rows, pkg_rows


def tell_both(app, opt, app_rows, pkg_rows):
    for i, (a, b) in enumerate(zip(app_rows, pkg_rows)):
        app.tell(a, toy(a), formulation_no=app.pending_batch[i]["formulation"])
        opt.tell(b, toy(b))


def round_both(app, opt, n):
    app_rows, pkg_rows = ask_both(app, opt, n)
    tell_both(app, opt, app_rows, pkg_rows)


def six_results(app, opt):
    round_both(app, opt, 3)
    round_both(app, opt, 3)
    assert len(opt.history()) == 6


def test_parity_cold_start(pair):
    app, opt = build(pair)
    ask_both(app, opt, 3)
    ask_both(app, opt, 2)


def test_parity_warm(pair):
    app, opt = build(pair)
    six_results(app, opt)
    ask_both(app, opt, 3)


def test_parity_fixed_variable(pair):
    app, opt = build(pair)
    six_results(app, opt)
    app.add_ingredient("C", 10, 10)
    opt.fix("C", 10)
    ask_both(app, opt, 2)


def test_parity_fixed_outside_the_range_it_varied_over(pair):
    """Learned on the range it varied over, widened to reach the value."""
    app, opt = build(pair)
    six_results(app, opt)
    app.add_ingredient("C", 45, 45)
    opt.fix("C", 45)
    ask_both(app, opt, 2)


def test_parity_fixed_moved_then_saved_and_loaded(pair):
    """Moving a fixed variable keeps the remembered range, and so does a
    save and load."""
    app, opt = build(pair)
    six_results(app, opt)
    app.add_ingredient("C", 10, 10)
    opt.fix("C", 10)
    app.add_ingredient("C", 20, 20)
    opt.fix("C", 20)
    opt.save("fixed.json")
    opt = Optimizer.load("fixed.json")
    ask_both(app, opt, 2)


def test_parity_fixed_then_varied_again(pair):
    """A new range drops the remembered one."""
    app, opt = build(pair)
    six_results(app, opt)
    app.add_ingredient("C", 10, 10)
    opt.fix("C", 10)
    app.add_ingredient("C", 5, 30)
    opt.set_range("C", 5, 30)
    ask_both(app, opt, 2)


def test_parity_fixed_setting(pair):
    app, opt = build(pair)
    round_both(app, opt, 3)
    for o in (app, opt):
        o.add_process_parameter("Bake", 8, 14, baseline=10, step=1)
    round_both(app, opt, 3)
    app.add_process_parameter("Bake", 12, 12)
    opt.fix("Bake", 12)
    ask_both(app, opt, 2)


def test_parity_quantity_limit_and_total(pair):
    app, opt = build(pair, quantity_limit=True, total=True)
    six_results(app, opt)
    ask_both(app, opt, 2)


def test_parity_property_limit(pair):
    app, opt = build(pair, protein=True)
    six_results(app, opt)
    ask_both(app, opt, 2)


def test_parity_regenerate_after_discard(pair):
    """A batch asked again, unrecorded, retires its rows in both."""
    app, opt = build(pair)
    ask_both(app, opt, 3)
    ask_both(app, opt, 3)
    round_both(app, opt, 3)
    round_both(app, opt, 3)
    ask_both(app, opt, 2)


def test_parity_mid_run_variables_and_own_formulation(pair):
    app, opt = build(pair)
    round_both(app, opt, 5)
    for o in (app, opt):
        o.add_ingredient("D", 0, 10)
        o.add_process_parameter("Bake", 8, 14, baseline=10, step=1)
    own = {"A": 31.23, "B": 18.5, "C": 3.0, "D": 1.0, "Bake": 11.0}
    app.tell(own, toy(own))
    opt.tell(own, toy(own))
    for o in (app, opt):
        o.add_objective("Taste", 2, goal="target", target=8)
    ask_both(app, opt, 3)


def build_ab(pair):
    app, opt = pair
    for o in (app, opt):
        o.add_ingredient("A", 0, 60)
        o.add_ingredient("B", 0, 50)
        o.add_objective("Taste", 1)
    return app, opt


def test_parity_mid_run_kept_lowest_with_a_limit_on_it(pair):
    """D added mid-run keeping its Lowest 4: the frame widens to 0 for the
    past rows, but suggestions stay in 4..10 and "D >= 8" means 8."""
    app, opt = build_ab(pair)
    round_both(app, opt, 5)
    for o in (app, opt):
        o.add_ingredient("D", 4, 10, keep_lowest=True)
        o.add_quantity_constraint(["D"], min_val=8)
    _, rows = ask_both(app, opt, 3)
    for r in rows:
        assert 8 - 1e-6 <= r["D"] <= 10 + 1e-6, r


def test_parity_mid_run_kept_lowest_opening_round(pair):
    """The same in an opening Round: Sobol points outside D's own 4..10
    are dropped, as the app drops them."""
    app, opt = build_ab(pair)
    round_both(app, opt, 3)
    for o in (app, opt):
        o.add_ingredient("D", 4, 10, keep_lowest=True)
    _, rows = ask_both(app, opt, 2)
    for r in rows:
        assert 4 - 1e-9 <= r["D"] <= 10 + 1e-9, r


@pytest.mark.parametrize("low, total", [(30.0, None), (70.0, 100)])
def test_parity_thin_limit_fills_the_opening_round(pair, low, total):
    """A + B within a hair (low to low + 0.001) is a slab the Sobol pool
    all but misses; both fill Round 1 from inside the limits instead."""
    app, opt = build(pair)
    for o in (app, opt):
        o.add_quantity_constraint(["A", "B"], min_val=low, max_val=low + 0.001)
        if total is not None:
            o.set_formulation_total(total)
    _, rows = ask_both(app, opt, 5)
    assert len(rows) == 5
    for r in rows:
        assert low - 1e-6 <= r["A"] + r["B"] <= low + 0.001 + 1e-6, r
    # A regenerate draws a different chain, in both.
    ask_both(app, opt, 5)


def test_parity_unreachable_property_limit_opening_round(pair):
    """Protein >= 25 when no ingredient has more than 20: the pool finds
    nothing, and the empty formulation, which the linear form reads as
    meeting it, is not a formulation. Both refuse the Round."""
    app, opt = build(pair)
    app.add_property("Protein")
    for name, value in PROTEIN.items():
        app.set_property_value(name, "Protein", value)
    opt.set_property_values("Protein", PROTEIN)
    for o in (app, opt):
        o.add_constraint("Protein", min_val=25)
    app.set_pending_batch(None)
    with pytest.raises(ValueError):
        app.ask(2)
    with pytest.raises(ValueError, match="No formulation meets all the "
                                         "limits. The limit on Protein"):
        opt.ask(2)
    assert opt.pending() == []


@pytest.mark.parametrize("total", [False, True])
def test_parity_ingredient_baseline(pair, total):
    """Sorbate held at 0.8 in every formulation made, then searched at
    0.5..1.2: the past rows are read at 0.8 in both."""
    app, opt = build(pair, total=total)
    round_both(app, opt, 5)
    for o in (app, opt):
        o.add_ingredient("Sorbate", 0.5, 1.2, baseline=0.8)
    ask_both(app, opt, 3)


def assert_same_predictions(app, opt):
    app_pred, pkg_pred = app.predicted_utilities(), opt.predicted_utilities()
    if app_pred is None:
        assert pkg_pred is None
    else:
        assert len(pkg_pred) == len(app_pred)
        for (am, asd), (pm, psd) in zip(app_pred, pkg_pred):
            assert pm == pytest.approx(am, abs=1e-8)
            assert psd == pytest.approx(asd, abs=1e-8)
    for k in (1, 3, 10):
        assert opt.finalists(k) == app.finalists(k)


def test_parity_predicted_utilities_and_finalists(pair):
    app, opt = build(pair)
    round_both(app, opt, 3)
    assert_same_predictions(app, opt)          # 3 rows: no model, observed
    round_both(app, opt, 3)
    assert_same_predictions(app, opt)
    round_both(app, opt, 2)
    assert_same_predictions(app, opt)


# One lone formulation scores highest; six at one point score a little
# less and agree, so the model ranks one of the six first.
LUCKY = ([(55.0, 45.0, 9.0)]
         + [(30.0, 20.0, v) for v in (8.7, 8.8, 8.9, 8.8, 8.7, 8.8)]
         + [(10.0, 5.0, v) for v in (0.0, 8.9, 1.0, 8.0)])


@pytest.mark.parametrize("robust, bo_config", [
    (False, None), (True, None), (False, {"kernel": "rbf", "noise": "low"})])
def test_parity_finalists_prefer_corroborated(tmp_path, monkeypatch, robust,
                                              bo_config):
    monkeypatch.chdir(tmp_path)
    app = food_bo.FoodOptimizer("parity_finalists", robust=robust)
    app.set_bo_config(bo_config)
    opt = Optimizer(seed=SEED, robust=robust, bo_config=bo_config)
    for o in (app, opt):
        o.add_ingredient("A", 0, 60)
        o.add_ingredient("B", 0, 50)
        o.add_objective("Taste", 1)
    for a, b, taste in LUCKY:
        app.tell({"A": a, "B": b}, {"Taste": taste})
        opt.tell({"A": a, "B": b}, {"Taste": taste})
    assert_same_predictions(app, opt)
    if not robust and bo_config is None:
        assert opt.finalists(1)[0] in range(1, 7)


def test_parity_range_edit_refusals(pair):
    """Both refuse a negative ingredient min and a narrowing that newly
    strands a limit, and both allow an edit when the limit was already out
    of reach."""
    app, opt = build_ab(pair)
    for o in (app, opt):
        with pytest.raises(ValueError):
            o.add_ingredient("C", -1, 5)
        o.add_quantity_constraint(["A", "B"], min_val=70)
        with pytest.raises(ValueError):
            o.add_ingredient("A", 0, 15)        # reaches 65 < 70
        o.add_ingredient("A", 0, 30)            # reaches 80
        o.add_quantity_constraint(["A", "B"], min_val=90)   # already out
        o.add_ingredient("B", 0, 45)            # not this edit's doing
    assert [tuple(v["bounds"]) for v in app.variables] == [
        (v.low, v.high) for v in opt.variables]
