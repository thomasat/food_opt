"""project.py: the two sheets, through egbo, and back in amounts people can weigh."""
import json
import os
import pathlib
import sys

import pytest

os.environ["EGBO_ENGINE"] = "light"
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src/python"))
import project  # noqa: E402


def ing(name, low=None, high=None, calculation="", type="Ingredient", **properties):
    return dict(name=name, type=type, low=low, high=high, calculation=calculation, properties=properties)


def mea(name, goal="Higher is better", target=None, share=None, min=0, max=10, property=False):
    return dict(name=name, goal=goal, target=target, share=share, min=min, max=max, property=property)


def limit(on=None, low=None, high=None, property=None):
    return dict(text=property or " + ".join(on), on=on, property=property, low=low, high=high)


def setup(*ingredients, size=100, measurements=None, limits=()):
    return dict(size=size, ingredients=list(ingredients), limits=list(limits), parts=[],
                measurements=measurements or [mea("Crispness")])


COOKIE = [ing("Flour", 40, 60), ing("Butter", 20, 30), ing("Sugar", 10, 30)]


def row(number, amounts, scores, state="scored", **more):
    return dict(number=number, round=1, amounts=amounts, scores=scores, state=state, **more)


def past(n=6):
    out = []
    for i in range(n):
        flour, butter = 44 + 2.5 * i, 21 + (i * 3) % 9
        out.append(row(i + 1, {"Flour": flour, "Butter": butter, "Sugar": 100 - flour - butter},
                       {"Crispness": [3, 5, 8, 7, 4, 2, 6, 5][i % 8]}))
    return out


def run(do, setup, rows=(), **more):
    given = dict(do=do, setup=setup, rows=list(rows), seed=7, retired=[], ranges={}, count=4,
                 next=1 + max([r["number"] for r in rows], default=0))
    return json.loads(project.run(json.dumps({**given, **more})))


def refused(*args, **more):
    out = run(*args, **more)
    assert "problem" in out, out
    return out["problem"]["message"]


def grams(v, step):
    return abs(v / step - round(v / step)) < 1e-6


# ---- asking for the next Round

@pytest.mark.parametrize("rows", [[], past()])
def test_a_round_is_in_range_adds_up_and_can_be_weighed(rows):
    out = run("ask", setup(*COOKIE), rows)
    assert out["decimals"] == 1 and len(out["rows"]) == 4
    for r in out["rows"]:
        assert 40 <= r["Flour"] <= 60 and 20 <= r["Butter"] <= 30 and 10 <= r["Sugar"] <= 30
        assert sum(r.values()) == pytest.approx(100, abs=1e-9)
        assert all(grams(v, .1) for v in r.values())
    assert len({tuple(r.values()) for r in out["rows"]}) == 4


def test_two_decimals_when_a_range_is_narrower_than_a_gram():
    out = run("ask", setup(*COOKIE, ing("Salt", .2, .9)), [])
    assert out["decimals"] == 2
    assert all(grams(v, .01) for r in out["rows"] for v in r.values())
    assert run("ask", setup(*COOKIE, ing("Saffron", 0, .02)), [])["decimals"] == 3


def test_a_process_setting_gets_steps_that_suit_its_range():
    out = run("ask", setup(*COOKIE, ing("Mixing (s)", 45, 150, type="Process setting"),
                           ing("pH", 4, 4.6, type="Process setting")), [])
    for r in out["rows"]:
        assert grams(r["Mixing (s)"], 1) and grams(r["pH"], .01)
        assert sum(v for k, v in r.items() if k not in ("Mixing (s)", "pH")) == pytest.approx(100)


@pytest.mark.parametrize("rows", [[], past()])
def test_calculations_hold_in_the_amounts_shown(rows):
    s = setup(ing("Flour", 40, 60), ing("Butter", calculation="50% of Flour"), ing("Sugar", calculation="Fill to total"))
    for r in run("ask", s, rows)["rows"]:
        assert r["Butter"] == pytest.approx(r["Flour"] / 2, abs=.0501)
        assert sum(r.values()) == pytest.approx(100, abs=1e-9)


@pytest.mark.parametrize("rows", [[], past()])
def test_limits_hold_in_the_amounts_shown(rows):
    items = [ing("Flour", 40, 60, cost=1.2), ing("Butter", 20, 30, cost=9.0), ing("Sugar", 10, 30, cost=.8)]
    s = setup(*items, limits=[limit(["Flour", "Butter"], high=76), limit(property="cost", low=2.7, high=2.9)])
    for r in run("ask", s, rows)["rows"]:
        assert r["Flour"] + r["Butter"] <= 76 + 1e-9
        assert 2.7 - 1e-9 <= (1.2 * r["Flour"] + 9 * r["Butter"] + .8 * r["Sugar"]) / 100 <= 2.9 + 1e-9


def test_two_limits_on_the_same_thing_both_hold():
    s = setup(*COOKIE, limits=[limit(["Flour"], low=50), limit(["Flour"], high=52)])
    assert all(50 <= r["Flour"] <= 52 for r in run("ask", s, past())["rows"])
    s = setup(*COOKIE, limits=[limit(["Flour"], low=52), limit(["Flour"], high=50)])
    assert refused("check", s) == "Limit on Flour: At least 52 is above At most 50. Change one."


def test_exactly_is_the_same_number_twice():
    s = setup(*COOKIE, limits=[limit(["Flour", "Butter"], 75, 75)])
    assert all(r["Flour"] + r["Butter"] == pytest.approx(75) for r in run("ask", s, past())["rows"])


def test_a_total_can_be_a_range():
    s = setup(*COOKIE, size=None, limits=[limit(["Flour", "Butter", "Sugar"], 97.5, 98.5)])
    assert all(97.5 - 1e-9 <= sum(r.values()) <= 98.5 + 1e-9 for r in run("ask", s, past())["rows"])


def test_replaced_and_unscored_formulations_are_not_given_again():
    first = run("ask", setup(*COOKIE), [])["rows"]
    again = run("ask", setup(*COOKIE), [], retired=first, next=5)["rows"]
    held = run("ask", setup(*COOKIE), [row(i + 1, r, {}, "open") for i, r in enumerate(first)])["rows"]
    key = lambda r: tuple(r.values())
    assert not {key(r) for r in first} & {key(r) for r in again + held}


def test_what_is_learned_from():
    base = run("check", setup(*COOKIE), past())["scores"]
    assert len(base) == 6
    changed = past()
    changed[1]["state"] = "part scored"
    changed[2]["state"] = "not scored"
    assert [s[0] for s in run("check", setup(*COOKIE), changed)["scores"]] == [1, 4, 5, 6]


def test_fixing_an_ingredient_keeps_what_was_learned():
    items = [ing("Flour", 50, 50), *COOKIE[1:]]
    out = run("ask", setup(*items), past(), ranges={"Flour": [40, 60]})
    assert all(r["Flour"] == 50 for r in out["rows"])


def test_progress_ends_at_one():
    seen = []
    given = dict(do="ask", setup=setup(*COOKIE), rows=past(), seed=7, retired=[], ranges={}, count=4, next=7)
    project.run(json.dumps(given), seen.append)
    assert seen[-1] == 1 and seen == sorted(seen) and len(seen) > 5


# ---- checking

def test_a_blank_share_gets_what_the_others_leave():
    rows = [row(1, {"Flour": 50, "Butter": 25, "Sugar": 25}, {"Crispness": 5, "Sweetness": 6})]
    m = [mea("Crispness", share=60), mea("Sweetness", "Target", 6)]
    assert run("check", setup(*COOKIE, measurements=m), rows)["scores"][0][1] == pytest.approx(.6 * 50 + .4 * 100)


def test_scores_out_of_100_with_equal_shares_when_none_are_given():
    m = [mea("Crispness"), mea("Sweetness", "Target", 6)]
    rows = [row(1, {"Flour": 50, "Butter": 25, "Sugar": 25}, {"Crispness": 5, "Sweetness": 6}),
            row(2, {"Flour": 45, "Butter": 25, "Sugar": 30}, {"Crispness": 9, "Sweetness": 1})]
    assert run("check", setup(*COOKIE, measurements=m), rows)["scores"] == [[1, pytest.approx(75)], [2, pytest.approx(70)]]
    m[0]["share"], m[1]["share"] = 90, 10
    assert run("check", setup(*COOKIE, measurements=m), rows)["scores"][0][1] == pytest.approx(55)
    m[0]["share"], m[1]["share"] = 3, 1                    # shares need not add up to 100; the score is still out of 100
    assert run("check", setup(*COOKIE, measurements=m), rows)["scores"][0][1] == pytest.approx(62.5)


def test_a_measurement_added_later_does_not_drop_older_rows():
    m = [mea("Crispness"), mea("Smell")]
    rows = [row(1, {"Flour": 50, "Butter": 25, "Sugar": 25}, {"Crispness": 5, "Smell": None}, without=["Smell"])]
    assert run("check", setup(*COOKIE, measurements=m), rows)["scores"] == [[1, pytest.approx(50)]]


def test_a_property_is_scored_from_the_amounts():
    items = [ing("Flour", 40, 60, cost=1.0), ing("Butter", 20, 30, cost=9.0), ing("Sugar", 10, 30, cost=1.0)]
    m = [mea("cost", "Lower is better", min=2, max=4, property=True), mea("Crispness")]
    rows = [row(1, {"Flour": 50, "Butter": 25, "Sugar": 25}, {"Crispness": 5}),
            row(2, {"Flour": 50, "Butter": 50, "Sugar": 0}, {"Crispness": 5})]        # 5 $/kg: off the scale, so the end of it
    assert run("check", setup(*items, measurements=m), rows)["scores"] == [[1, pytest.approx(50)], [2, pytest.approx(25)]]
    assert run("reach", setup(*items, measurements=m), rows, property="cost") == {"low": pytest.approx(2.6), "high": pytest.approx(5)}
    only = run("ask", setup(*items, measurements=m[:1]), [dict(rows[0], scores={})])
    assert len(only["rows"]) == 4


def test_blank_calculated_amounts_are_worked_out_and_typed_ones_kept():
    s = setup(ing("Flour", 40, 60), ing("Butter", calculation="50% of Flour"), ing("Sugar", calculation="Fill to total"))
    rows = [row(1, {"Flour": 50, "Butter": None, "Sugar": None}, {"Crispness": 5}),
            row(2, {"Flour": 50, "Butter": 30, "Sugar": None}, {"Crispness": 5}, "open"),
            row(3, {"Flour": None, "Butter": None, "Sugar": None}, {}, "open")]
    assert run("check", s, rows)["filled"] == [[1, "Butter", 25], [1, "Sugar", 25], [2, "Sugar", 20]]


F, B, S = ing("Flour", 40, 60), ing("Butter", 20, 30), ing("Sugar", 10, 30)
calc = lambda text: [F, ing("Butter", calculation=text), S]
UNREADABLE = "is not a calculation Food Optimizer can read. Write it like 50% of Flour or 0.5 * Flour."


@pytest.mark.parametrize("items, size, limits, message, about", [
    (calc("2 * Buter"), 100, [], 'Butter: "Buter" is not an ingredient on Setup. Check the spelling, or write it like 50% of Flour.', ["calculation", "Butter"]),
    (calc("5 g"), 100, [], 'Butter: "g" is not an ingredient on Setup. Check the spelling, or write it like 50% of Flour.', ["calculation", "Butter"]),
    (calc("B7 * 2"), 100, [], "Butter: use ingredient names instead of cells such as B7, like 50% of Flour.", ["calculation", "Butter"]),
    (calc("fill"), 100, [], "Butter: write only Fill to total, with nothing else.", ["calculation", "Butter"]),
    (calc("Fill to 100"), 100, [], "Butter: write only Fill to total, with nothing else.", ["calculation", "Butter"]),
    (calc("rest + 2"), 100, [], "Butter: write only Fill to total, with nothing else.", ["calculation", "Butter"]),
    (calc("50 of Flour"), 100, [], f'Butter: "50 of Flour" {UNREADABLE}', ["calculation", "Butter"]),
    (calc("50% Flour"), 100, [], f'Butter: "50% Flour" {UNREADABLE}', ["calculation", "Butter"]),
    (calc("Flour * Sugar"), 100, [], 'Butter: "Flour * Sugar" multiplies two ingredients. Multiply one by a number, like 0.5 * Flour.', ["calculation", "Butter"]),
    (calc("Flour / Sugar"), 100, [], 'Butter: "Flour / Sugar" divides by an ingredient. Divide by a number, like Flour / 2.', ["calculation", "Butter"]),
    (calc("Flour / 0"), 100, [], 'Butter: "Flour / 0" divides by 0. Use another number.', ["calculation", "Butter"]),
    (calc("Flour - 70"), 100, [], "Butter: this calculation always gives less than 0 g. Change it.", ["calculation", "Butter"]),
    ([*calc("2 * Oven"), ing("Oven", 5, 9, type="Process setting")], 100, [], "Butter: a calculation cannot use Oven, a process setting. Use an ingredient.", ["calculation", "Butter"]),
    (calc("2 * Butter"), 100, [], "Butter is calculated from itself. Use another ingredient.", ["calculation", "Butter"]),
    ([F, ing("Butter", calculation="2 * Sugar"), ing("Sugar", calculation="50% of Butter")], 100, [], "Butter and Sugar are calculated from each other. Clear one calculation and enter Lowest and Highest.", ["calculation", "Butter"]),
    ([F, ing("Butter", calculation="Fill to total"), ing("Sugar", calculation="Fill to total")], 100, [], "Butter and Sugar are both Fill to total. Only one can be, so change the other.", ["calculation", "Butter"]),
    ([F, ing("Butter", calculation="Fill to total")], None, [], "Butter needs a Default batch size. Enter one.", ["size"]),
    ([ing("Flour", 10, 20), B], 100, [], "Default batch size is 100 g, but the ingredients add up to 30 to 50 g. Change it, or change Lowest and Highest.", ["size"]),
    ([ing("Flour", 50, 50), ing("Butter", 40, 40)], 100, [], "Default batch size is 100 g, but the ingredients add up to 90 g. Change it, or change Lowest and Highest.", ["size"]),
    ([ing("Flour", 110, 120), ing("Butter", calculation="Fill to total")], 100, [], "Default batch size is 100 g, but the ingredients other than Butter add up to at least 110 g. Raise it, or lower their Lowest amounts.", ["size"]),
    ([F, B, S], 100, [limit(["Flour", "Butter"], high=70), limit(["Sugar"], high=20)], "Default batch size is 100 g, but the limits allow only 70 to 90 g. Change it, or loosen a limit.", ["size"]),
    ([ing("Flour", 50, 50), ing("Butter", 50, 50)], 100, [], "Lowest and Highest are the same for everything, so there is nothing to vary. Widen at least one.", ["ingredient", "Flour"]),
    ([F, B, S], 100, [limit(["Flour"], high=30)], "The limit on Flour (at most 30) cannot be met: the least possible is 40. Raise the limit, or lower the Lowest amounts.", ["limit", "Flour"]),
    ([F, B, S], 100, [limit(["Flour"], low=70)], "The limit on Flour (at least 70) cannot be met: the most possible is 60. Lower the limit, or raise the Highest amounts.", ["limit", "Flour"]),
    ([F, B, S], 100, [limit(["Flour"], low=50), limit(["Flour"], high=45)], "Limit on Flour: At least 50 is above At most 45. Change one.", ["limit", "Flour"]),
])
def test_refusals_say_what_is_wrong_and_what_to_do(items, size, limits, message, about):
    assert run("check", setup(*items, size=size, limits=limits))["problem"] == {"message": message, "about": about}


def test_a_property_limit_with_fill_to_total_is_judged_at_the_batch_size():
    items = [ing("Flour", 10, 20, cost=6.0), ing("Water", calculation="Fill to total", cost=0.0)]
    assert "problem" not in run("check", setup(*items, limits=[limit(property="cost", high=1)]))
    assert refused("check", setup(*items, limits=[limit(property="cost", high=.5)])) == (
        "The limit on cost (at most 0.5) cannot be met: the least possible is 0.6. Raise the limit, or widen the ranges.")


def test_one_calculation_can_be_tried_before_it_is_used():
    s = setup(*COOKIE)
    assert run("calculation", s, name="Butter", text="50% of Flour") == {}
    assert refused("calculation", s, name="Butter", text="2 * Butter")== "Butter is calculated from itself. Use another ingredient."
    assert refused("calculation", s, name="Butter", text="Flour * Sugar").startswith('Butter: "Flour * Sugar" multiplies two')


def test_limits_that_cannot_all_hold_are_refused_when_asked():
    s = setup(*COOKIE, limits=[limit(["Flour", "Butter"], high=70), limit(["Sugar"], high=20)])
    assert refused("check", s, past()) .startswith("Default batch size is 100 g, but the limits allow only 70 to 90 g.")
    s = setup(*COOKIE, size=None, limits=[limit(["Flour", "Butter"], low=85), limit(["Butter", "Sugar"], low=55), limit(["Flour", "Sugar"], high=75)])
    assert run("ask", s, past())["problem"] == {"message": "No formulation can meet all the limits together. Loosen one, or widen a range.", "about": ["limit", "Flour + Butter"]}


def test_fill_to_total_can_be_chosen_before_the_batch_size_is_there():
    s = setup(*COOKIE, size=None)
    assert run("calculation", s, name="Sugar", text="Fill to total") == {}
    assert run("calculation", s, name="Sugar", text="10% of batch size") == {}


def test_a_range_on_fill_to_total_that_cannot_be_kept_says_so():
    s = setup(F, ing("Butter", 65, 70, calculation="Fill to total"))
    problem = run("check", s)["problem"]
    assert problem == {"message": "Butter has to be 65 to 70 g, but the other ingredients leave it at most 60 g. Change its Lowest and Highest, or the Default batch size.", "about": ["ingredient", "Butter"]}


@pytest.mark.parametrize("seed", range(6))
def test_many_projects_keep_every_limit_in_the_amounts_shown(seed):
    import random
    rnd = random.Random(seed)
    n = rnd.choice([4, 8, 12])
    middle = [rnd.uniform(2, 20) for _ in range(n)]
    k = 100 / sum(middle)
    items = [ing(f"I{i}", round(m * k * .5, 2), round(m * k * 1.6, 2), cost=round(rnd.uniform(1, 9), 2)) for i, m in enumerate(middle)]
    cost = sum(m * k * i["properties"]["cost"] for m, i in zip(middle, items)) / 100
    pair = (middle[0] + middle[1]) * k
    s = setup(*items, limits=[limit(["I0", "I1"], round(pair * .95, 1), round(pair * 1.05, 1)), limit(property="cost", high=round(cost, 2))])
    rows = []
    for _ in range(3):
        got = run("ask", s, rows)["rows"]
        for r in got:
            assert sum(r.values()) == pytest.approx(100, abs=1e-9)
            assert all(i["low"] - 1e-9 <= r[i["name"]] <= i["high"] + 1e-9 for i in items)
            assert round(pair * .95, 1) - 1e-9 <= r["I0"] + r["I1"] <= round(pair * 1.05, 1) + 1e-9
            assert sum(r[i["name"]] * i["properties"]["cost"] for i in items) / 100 <= round(cost, 2) + 1e-9
            rows.append(row(len(rows) + 1, r, {"Crispness": round(rnd.uniform(1, 9), 1)}))


def test_long_work_rests_so_desktop_excel_does_not_ask_about_it(monkeypatch):
    import types
    now, naps, seen = [0.0], [], []
    ffi = types.SimpleNamespace(can_run_sync=lambda: True, run_sync=lambda nap: (nap.close(), naps.append(now[0]), now.__setitem__(0, now[0] + project.REST)))
    monkeypatch.setitem(sys.modules, "pyodide", types.SimpleNamespace(ffi=ffi))
    monkeypatch.setitem(sys.modules, "pyodide.ffi", ffi)
    monkeypatch.setattr(project.time, "perf_counter", lambda: now[0])
    step = project.resting(seen.append)
    for i in range(300):
        now[0] += .1
        step(i)
    # Excel looks every 5 s for more than 90 % of a core
    windows = [sum(min(n + project.REST, t + 5) - max(n, t) for n in naps if t - project.REST < n < t + 5) for t in range(0, 28)]
    assert min(windows) >= .5 and len(seen) == 300
    assert len(naps) * project.REST <= .15 * 30


@pytest.mark.parametrize("scored", [4, 6])
def test_replacing_a_round_gives_other_formulations(scored):
    """The model has learned nothing new, so left alone it would pick the same ones again."""
    items = [ing("Flour", 40, 60, cost=1.2), ing("Butter", 20, 30, cost=9.0), ing("Sugar", calculation="Fill to total", cost=.8)]
    s = setup(*items, limits=[limit(property="cost", high=3)])
    rows, taken = past(scored), []
    for _ in range(3):
        n = 1 + scored + len(taken)
        got = run("ask", s, rows + [row(n - len(taken[-4:]) + i, r, {}, "open") for i, r in enumerate(taken[-4:])], retired=taken[:-4], next=n)["rows"]
        for r in got:
            assert all(abs(r["Flour"] - o["Flour"]) > .4 or abs(r["Butter"] - o["Butter"]) > .2 for o in taken), (r, taken)
        taken += got


@pytest.mark.parametrize("seed", range(1, 13))
def test_round_2_is_never_round_1_again(seed):
    # Few results: egbo is still in its opening design, and knows its own points only before they are rounded.
    names = {"Cream": (46, 61), "Water": (25, 42), "Lemon": (0, 3.2), "Salt": (0, 1.8), "Yeast": (0, 2.5), "Starch": (.9, 2.6), "Gum": (.15, .65)}
    given, rows = setup(*[ing(n, *r) for n, r in names.items()], size=None, limits=[limit(list(names), 97.69, 98.69)]), []
    for round_ in (1, 2, 3):
        number = len(rows) + 1
        got = run("ask", given, rows, seed=seed)["rows"]
        assert len(got) == 4
        for amounts in got:
            for r in rows[:4]:
                assert round_ == 3 or any(abs(amounts[n] - r["amounts"][n]) > .05 * (hi - lo) for n, (lo, hi) in names.items()), (round_, amounts)
        rows += [row(number + i, a, {"Crispness": 3 + (number + i) * 2 % 5}) for i, a in enumerate(got)]


@pytest.mark.parametrize("seed", [2, 3])
@pytest.mark.parametrize("which", ["cookie", "two"])
def test_a_later_round_never_repeats_a_scored_formulation(which, seed):
    # Close to the best, suggestions differ by less than can be weighed, so rounding makes them the same.
    given = setup(*COOKIE) if which == "cookie" else setup(ing("A", 0, 10), ing("B", 0, 5), size=None)
    rows = []
    for _ in range(8):
        got = run("ask", given, rows, seed=seed)["rows"]
        assert len(got) == 4
        for a in got:
            assert a not in [r["amounts"] for r in rows], (len(rows), a)
            far = sum(((a[i["name"]] - i["low"]) / (i["high"] - i["low"]) - .3 - .05 * seed) ** 2 for i in given["ingredients"])
            rows.append(row(len(rows) + 1, a, {"Crispness": round(20 * 2.718 ** (-2 * far)) / 2}))


def test_a_limit_out_of_reach_says_what_is_possible():
    tight = lambda *a: refused("check", setup(*COOKIE, limits=[limit(["Flour", "Sugar"], *a)]))
    assert tight(None, 40) == "The limit on Flour + Sugar (at most 40) cannot be met: the least possible is 50. Raise the limit, or lower the Lowest amounts."
    assert tight(200, None) == "The limit on Flour + Sugar (at least 200) cannot be met: the most possible is 90. Lower the limit, or raise the Highest amounts."


def test_a_suggestion_weighed_out_differently_does_not_come_back():
    first = run("ask", setup(*COOKIE))["rows"]
    rows = [row(i + 1, a, {"Crispness": 5 + i % 3}) for i, a in enumerate(first)]
    given, rows[2]["amounts"] = dict(rows[2]["amounts"]), {"Flour": 44, "Butter": 28, "Sugar": 28}
    for a in run("ask", setup(*COOKIE), rows, retired=[given])["rows"]:
        assert max(abs(a[n] - given[n]) for n in given) > .4, a


def test_messages_use_the_unit_of_the_sheet():
    s = dict(setup(*COOKIE, size=300), unit="%")
    assert refused("check", s).startswith("Default batch size is 300 %, but the ingredients add up to 70 to 120 %.")
    assert "300 g" in refused("check", setup(*COOKIE, size=300))


def test_enough_decimals_for_the_amounts_a_limit_needs():
    got = run("ask", setup(*COOKIE, limits=[limit(["Flour"], 50.02, 50.08)]))
    assert got["decimals"] == 2
    assert all(50.02 <= round(r["Flour"], got["decimals"]) <= 50.08 for r in got["rows"])
