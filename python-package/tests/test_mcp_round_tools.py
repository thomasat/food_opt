"""MCP round tools: suggest a batch, record results, look back."""
import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp.client import Client  # noqa: E402

from egbo._projects import load_project  # noqa: E402
from egbo.mcp_server import server  # noqa: E402


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("EGBO_PROJECTS_DIR", str(tmp_path))


def call(tool, **args):
    async def go():
        async with Client(server) as c:
            r = await c.call_tool(tool, args)
            return "\n".join(x.text for x in r.content), r.is_error
    return anyio.run(go)


def ok(tool, **args):
    text, err = call(tool, **args)
    assert not err, text
    return text


def setup():
    ok("new_project", name="Oat")
    ok("add_ingredient", project="Oat", name="Pea protein", lowest=2, highest=8)
    ok("add_ingredient", project="Oat", name="Coconut oil", lowest=0, highest=5)
    ok("add_measurement", project="Oat", name="Creaminess", weight=2)


def record_round(n, first_score=3):
    ok("suggest_batch", project="Oat", count=n)
    numbers = [row["formulation"] for row in load_project("Oat").pending()]
    rows = [{"formulation": no, "results": {"Creaminess": first_score + k}}
            for k, no in enumerate(numbers)]
    return ok("record_results", project="Oat", rows=rows)


def test_full_round_and_reload():
    setup()
    table = ok("suggest_batch", project="Oat", count=3)
    assert "| # | Pea protein | Coconut oil |" in table
    for no in (1, 2, 3):
        assert f"| {no} |" in table
    text = ok("record_results", project="Oat", rows=[
        {"formulation": 1, "results": {"Creaminess": 7}},
        {"formulation": 2, "results": {"Creaminess": 4}},
        {"formulation": 3, "results": {"Creaminess": 6}}])
    assert text.startswith("Recorded 3: #1 score 1.4")
    history = ok("show_history", project="Oat")
    assert "| # | Pea protein | Coconut oil | Creaminess | score |" in history
    assert sum(line.startswith("| ") and line[2].isdigit()
               for line in history.splitlines()) == 3
    assert ok("show_pending", project="Oat") == "No open formulations."
    assert len(load_project("Oat").history()) == 3


def test_show_pending_lists_open_rows():
    setup()
    ok("suggest_batch", project="Oat", count=2)
    pending = ok("show_pending", project="Oat")
    assert "| 1 |" in pending and "| 2 |" in pending


def test_empty_history():
    setup()
    assert ok("show_history", project="Oat") == "No results recorded yet."


def test_recorded_recipe_is_exact_not_rounded():
    setup()
    ok("suggest_batch", project="Oat", count=1)
    suggested = load_project("Oat").pending()[0]["recipe"]
    ok("record_results", project="Oat",
       rows=[{"formulation": 1, "results": {"Creaminess": 5}}])
    assert load_project("Oat").history()[0]["recipe"] == suggested


def test_bad_row_records_nothing():
    setup()
    ok("suggest_batch", project="Oat", count=2)
    text, err = call("record_results", project="Oat", rows=[
        {"formulation": 1, "results": {"Creaminess": 5}},
        {"formulation": 2, "results": {"Creaminess": 99}}])
    assert err
    assert "Row 2: Creaminess: 99 is outside its scale" in text
    assert load_project("Oat").history() == []
    assert len(load_project("Oat").pending()) == 2


def test_unknown_measurement_row_refused():
    setup()
    ok("suggest_batch", project="Oat", count=1)
    text, err = call("record_results", project="Oat", rows=[
        {"formulation": 1, "results": {"Creaminess": 5, "Sweet": 3}}])
    assert err and "Row 1: 'Sweet' is not a measurement" in text


def test_recorded_number_refused():
    setup()
    ok("suggest_batch", project="Oat", count=3)
    ok("record_results", project="Oat",
       rows=[{"formulation": 1, "results": {"Creaminess": 5}}])
    text, err = call("record_results", project="Oat",
                     rows=[{"formulation": 1, "results": {"Creaminess": 5}}])
    assert err and "Row 1: formulation 1 is already recorded" in text
    text, err = call("record_results", project="Oat",
                     rows=[{"formulation": 9, "results": {"Creaminess": 5}}])
    assert err and "Row 1: no open formulation 9; open: 2, 3" in text


def test_same_number_twice_in_one_call_refused():
    setup()
    ok("suggest_batch", project="Oat", count=2)
    text, err = call("record_results", project="Oat", rows=[
        {"formulation": 1, "results": {"Creaminess": 5}},
        {"formulation": 1, "results": {"Creaminess": 6}}])
    assert err and "Row 2:" in text
    assert load_project("Oat").history() == []


def test_own_formulation():
    setup()
    ok("suggest_batch", project="Oat", count=2)
    text = ok("record_results", project="Oat", rows=[
        {"recipe": {"Pea protein": 5, "Coconut oil": 1},
         "results": {"Creaminess": 6}}])
    assert text.startswith("Recorded 1: #3 score 1.2")
    assert len(load_project("Oat").pending()) == 2


def test_both_or_neither_refused():
    setup()
    ok("suggest_batch", project="Oat", count=1)
    text, err = call("record_results", project="Oat", rows=[
        {"formulation": 1, "recipe": {"Pea protein": 5, "Coconut oil": 1},
         "results": {"Creaminess": 6}}])
    assert err and "Row 1: give a formulation number or a recipe, not both" in text
    text, err = call("record_results", project="Oat",
                     rows=[{"results": {"Creaminess": 6}}])
    assert err and "Row 1: give a formulation number or a recipe" in text


def test_mid_project_add_then_suggest():
    setup()
    record_round(3)
    ok("add_ingredient", project="Oat", name="Sugar", lowest=0, highest=3)
    table = ok("suggest_batch", project="Oat", count=2)
    assert "| # | Pea protein | Coconut oil | Sugar |" in table


def test_best_so_far_headers():
    setup()
    record_round(3)
    best = ok("best_so_far", project="Oat")
    assert best.startswith("Best scores so far")
    assert best.splitlines()[4].startswith("| 3 |")   # highest score first
    record_round(2, first_score=6)
    assert ok("best_so_far", project="Oat").startswith("Predicted best")


def test_best_so_far_empty():
    setup()
    assert ok("best_so_far", project="Oat") == "No results recorded yet."


def test_record_is_marked_destructive():
    async def go():
        async with Client(server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    tools = anyio.run(go)
    assert tools["record_results"].annotations.destructive_hint is True
    for name in ("show_history", "show_pending", "best_so_far"):
        assert tools[name].annotations.read_only_hint is True


def test_repeated_recipes_recorded_under_the_number_asked():
    ok("new_project", name="Oven")
    ok("add_process_parameter", project="Oven", name="Temp", lowest=60,
       highest=70, step=10)
    ok("add_measurement", project="Oven", name="Crisp", weight=1)
    ok("suggest_batch", project="Oven", count=4)
    pending = load_project("Oven").pending()
    by_temp = {}
    for row in pending:
        by_temp.setdefault(row["recipe"]["Temp"], []).append(row["formulation"])
    first, second = next(nos for nos in by_temp.values() if len(nos) > 1)[:2]
    text = ok("record_results", project="Oven", rows=[
        {"formulation": second, "results": {"Crisp": 5}},
        {"formulation": first, "results": {"Crisp": 6}}])
    assert text.startswith(f"Recorded 2: #{second} score 0.5, #{first} score 0.6")
    assert load_project("Oven").formulation_ids == [second, first]


def test_suggest_batch_refuses_while_formulations_open():
    setup()
    ok("suggest_batch", project="Oat", count=2)
    text, err = call("suggest_batch", project="Oat", count=2)
    assert err and "Formulations 1, 2 are still open" in text
    assert [r["formulation"] for r in load_project("Oat").pending()] == [1, 2]
    table = ok("suggest_batch", project="Oat", count=2, replace_open=True)
    assert "| 3 |" in table and "Dropped 2 open formulations (1, 2)." in table


def test_dropped_number_says_it_was_replaced():
    setup()
    ok("suggest_batch", project="Oat", count=2)
    ok("add_ingredient", project="Oat", name="Sugar", lowest=0, highest=3)
    text, err = call("record_results", project="Oat",
                     rows=[{"formulation": 1, "results": {"Creaminess": 5}}])
    assert err and "formulation 1 was dropped" in text


def test_off_scale_message_does_not_suggest_changing_the_scale():
    setup()
    ok("suggest_batch", project="Oat", count=1)
    text, err = call("record_results", project="Oat",
                     rows=[{"formulation": 1, "results": {"Creaminess": 75}}])
    assert err and "Row 1: Creaminess: 75 is outside its scale 0 to 10" in text
    assert "add_objective" not in text
    assert "check this score with the user" in text


def test_small_amounts_keep_three_significant_digits():
    from egbo.mcp_server import _num
    assert [_num(x) for x in (0.004, 0.00123, 0.18560, 4.85064, 3, 0, 1234.567)] \
        == ["0.004", "0.00123", "0.186", "4.85", "3", "0", "1234.57"]
