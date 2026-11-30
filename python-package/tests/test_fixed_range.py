"""A variable fixed after it varied remembers the range it varied over, and
its column is normalized on that range (food_bo.py _write_bounds)."""
import json

import pytest

from egbo import Optimizer
from egbo._space import search_bounds


def project():
    opt = Optimizer(seed=0)
    opt.add_ingredient("A", 0, 10)
    opt.add_ingredient("B", 2, 8)
    opt.add_objective("Taste", 1)
    return opt


def var(opt, name):
    return next(v for v in opt.variables if v.name == name)


def spans(opt):
    return search_bounds(opt.variables, opt.recipes, [])


def test_fixing_remembers_the_range_it_varied_over():
    opt = project()
    opt.fix("B", 5)
    assert var(opt, "B").search_range == [2.0, 8.0]
    assert spans(opt)[1] == (2.0, 8.0)


def test_moving_a_fixed_variable_keeps_the_memory():
    opt = project()
    opt.fix("B", 5)
    opt.fix("B", 6)
    assert var(opt, "B").search_range == [2.0, 8.0]


def test_the_frame_reaches_a_fixed_value_outside_the_memory():
    opt = project()
    opt.fix("B", 9)
    assert spans(opt)[1] == (2.0, 9.0)


def test_a_new_range_drops_the_memory():
    opt = project()
    opt.fix("B", 5)
    opt.set_range("B", 3, 7)
    assert var(opt, "B").search_range is None
    assert spans(opt)[1] == (3.0, 7.0)


def test_a_variable_added_fixed_has_no_memory():
    opt = project()
    opt.add_ingredient("Salt", 1, 1)
    assert var(opt, "Salt").search_range is None


def test_a_setting_remembers_too():
    opt = project()
    opt.add_process_parameter("Bake", 8, 14)
    opt.fix("Bake", 10)
    assert var(opt, "Bake").search_range == [8.0, 14.0]


def test_the_memory_survives_save_and_load(tmp_path):
    opt = project()
    opt.fix("B", 5)
    opt.save(tmp_path / "p.json")
    again = Optimizer.load(tmp_path / "p.json")
    assert var(again, "B").search_range == [2.0, 8.0]


def test_a_file_without_the_key_loads(tmp_path):
    opt = project()
    opt.fix("B", 5)
    opt.save(tmp_path / "p.json")
    data = json.loads((tmp_path / "p.json").read_text())
    for v in data["variables"]:
        v.pop("search_range")
    (tmp_path / "p.json").write_text(json.dumps(data))
    again = Optimizer.load(tmp_path / "p.json")
    assert var(again, "B").search_range is None


@pytest.mark.parametrize("memory", [[8, 2], [1, 1], ["a", 3], [1],
                                    "2-8", [0, float("inf")]])
def test_an_unusable_memory_is_dropped_on_load(tmp_path, memory):
    opt = project()
    opt.fix("B", 5)
    opt.save(tmp_path / "p.json")
    data = json.loads((tmp_path / "p.json").read_text())
    data["variables"][1]["search_range"] = memory
    (tmp_path / "p.json").write_text(json.dumps(data))
    again = Optimizer.load(tmp_path / "p.json")
    assert var(again, "B").search_range is None


def test_a_memory_on_a_varying_variable_is_dropped_on_load(tmp_path):
    opt = project()
    opt.save(tmp_path / "p.json")
    data = json.loads((tmp_path / "p.json").read_text())
    data["variables"][1]["search_range"] = [0, 10]
    (tmp_path / "p.json").write_text(json.dumps(data))
    again = Optimizer.load(tmp_path / "p.json")
    assert var(again, "B").search_range is None
