"""Measurements added once results exist, and rows recorded under a number
they already have."""

import pytest

from egbo import Optimizer
from test_parity_with_app import food_bo


def project(seed=7):
    opt = Optimizer(seed=seed)
    opt.add_ingredient("A", 0, 60)
    opt.add_ingredient("B", 0, 50)
    opt.add_objective("Taste", 3)
    return opt


def test_a_row_without_the_new_measurement_scores_as_in_the_app(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = food_bo.FoodOptimizer("late")
    app.add_ingredient("A", 0, 60)
    app.add_ingredient("B", 0, 50)
    app.add_objective("Taste", 3)
    opt = project()
    row = {"A": 10.0, "B": 20.0}
    app.tell(row, {"Taste": 8})
    opt.tell(row, {"Taste": 8})
    app.add_objective("Firmness", 2, goal="target", target=6)
    opt.add_objective("Firmness", 2, goal="target", target=6, after_results=True)
    other = {"A": 12.0, "B": 21.0}
    app.tell(other, {"Taste": 5, "Firmness": 6})
    opt.tell(other, {"Taste": 5, "Firmness": 6})
    weights = {o["name"]: o["weight"] for o in app.objectives}
    scale = 5 / sum(weights.values())
    assert opt.scores == pytest.approx([y * scale for y in app.Y_history])
    assert opt.scores == pytest.approx([5 * .8, 3 * .5 + 2])


def test_the_default_still_refuses_word_for_word():
    opt = project()
    opt.tell({"A": 1, "B": 2}, {"Taste": 5})
    with pytest.raises(ValueError) as err:
        opt.add_objective("Smell", 1)
    assert str(err.value) == ("Cannot add measurement 'Smell' after results "
                              "are recorded")
    opt.add_objective("Smell", 1, after_results=True)
    with pytest.raises(ValueError) as err:
        opt.tell({"A": 3, "B": 2}, {"Taste": 5})
    assert str(err.value) == "Missing result for 'Smell'"


def test_without_names_measurements_that_did_not_exist_yet():
    opt = project()
    opt.add_objective("Smell", 1)
    opt.tell({"A": 1, "B": 2}, {"Taste": 5}, without=["Smell"])
    assert opt.scores == pytest.approx([2.0])       # 5 of 10, on 3 + 1
    assert opt.history()[0]["results"] == {"Taste": 5}
    for results, without, said in (
            ({"Taste": 5}, ["Colour"], "Colour"),
            ({"Taste": 5, "Smell": 2}, ["Smell"], "Smell"),
            ({}, ["Taste", "Smell"], "at least one")):
        with pytest.raises(ValueError, match=said):
            opt.tell({"A": 3, "B": 2}, results, without=without)
    assert len(opt.history()) == 1


def test_a_project_with_a_late_measurement_reopens_the_same():
    opt = project()
    assert opt.to_dict()["format_version"] == 1
    for row in opt.ask(5):
        opt.tell(row, {"Taste": row["A"] / 6})
    opt.add_objective("Smell", 1, after_results=True)
    data = opt.to_dict()
    assert data["format_version"] == 2
    again = Optimizer.from_dict(data)
    assert again.scores == opt.scores
    assert again.ask(2) == opt.ask(2)


def test_rows_keep_their_numbers_in_any_order():
    opt = project()
    for number in (4, 2, 9):
        assert opt.tell({"A": number, "B": 1}, {"Taste": 5},
                        formulation=number) == number
    assert [h["formulation"] for h in opt.history()] == [4, 2, 9]
    assert opt.next_formulation_no == 10
    assert opt.tell({"A": 30, "B": 1}, {"Taste": 5}) == 10
    for taken in (2, 0, 1.5, True):
        with pytest.raises(ValueError, match="[Ff]ormulation"):
            opt.tell({"A": 5, "B": 1}, {"Taste": 5}, formulation=taken)
    assert len(opt.history()) == 4


def test_a_numbered_result_closes_that_open_row():
    opt = project()
    opt.ask(3)
    opt.tell({"A": 5, "B": 5}, {"Taste": 5}, formulation=2)
    assert [r["formulation"] for r in opt.pending()] == [1, 3]


def test_an_issued_formulation_is_not_suggested_again():
    first = project().ask(3)
    opt = project()
    opt.mark_issued(first, 1)       # the same place in the opening design
    again = opt.ask(3)
    assert opt.pending()[0]["formulation"] == 1
    assert not any(row in first for row in again)


def test_marking_issued_moves_the_next_number_only_forward():
    opt = project()
    opt.mark_issued([{"A": 1, "B": 2}], 8)
    assert opt.next_formulation_no == 8
    opt.mark_issued([], 3)
    assert opt.next_formulation_no == 8


def test_a_rebuilt_project_suggests_what_the_open_one_would():
    """How the Excel plugin works: everything is read back from the sheet."""
    live = project()
    rows = live.ask(6)
    for row in rows[:5]:
        live.tell(row, {"Taste": row["A"] / 6})
    rebuilt = project()
    for number, row in enumerate(rows[:5], 1):
        rebuilt.tell(row, {"Taste": row["A"] / 6}, formulation=number)
    rebuilt.mark_issued([rows[5]], 7)
    assert rebuilt.ask(3) == live.ask(3)


def test_a_measurement_some_formulations_only_have_cannot_be_removed():
    opt = Optimizer(seed=0)
    opt.add_ingredient("A", 0, 10)
    opt.add_objective("Old", 1)
    for recipe in opt.ask(3):
        opt.tell(recipe, {"Old": 7})
    opt.add_objective("New", 1, after_results=True)
    scores = list(opt.scores)
    with pytest.raises(ValueError, match="Cannot remove Old: 3 recorded "
                                         "formulations have no other result"):
        opt.remove_objective("Old")
    assert opt.scores == scores and len(opt.objectives) == 2
    opt.remove_objective("New")
    opt.remove_objective("Old")            # the last one may still go
    assert opt.objectives == []
