"""MCP setup tools, called the way Claude calls them."""
import sys

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp.client import Client  # noqa: E402

from egbo import _projects, mcp_server  # noqa: E402
from egbo._projects import open_project  # noqa: E402
from egbo.mcp_server import server  # noqa: E402

SETUP_TOOLS = {"new_project", "list_projects", "add_ingredient",
               "add_process_parameter", "add_measurement", "fix_ingredient",
               "set_range", "set_total", "add_limit", "add_property_limit"}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("EGBO_PROJECTS_DIR", str(tmp_path))


def session(*calls):
    """Run the calls in one client session; return [(text, is_error)]."""
    async def go():
        out = []
        async with Client(server) as c:
            for tool, args in calls:
                r = await c.call_tool(tool, args)
                out.append(("\n".join(x.text for x in r.content), r.is_error))
        return out
    return anyio.run(go)


def call(tool, **args):
    return session((tool, args))[0]


def test_tools_listed_with_params():
    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools
    tools = {t.name: t for t in anyio.run(go)}
    assert SETUP_TOOLS <= set(tools)
    props = set(tools["add_ingredient"].input_schema["properties"])
    assert {"project", "name", "lowest", "highest", "keep_lowest",
            "baseline"} <= props


def test_server_instructions_forbid_invented_results():
    assert "never invent" in server.instructions


def test_setup_round_trip():
    results = session(
        ("new_project", {"name": "Oat"}),
        ("add_ingredient", {"project": "Oat", "name": "Pea protein",
                            "lowest": 2, "highest": 8}),
        ("add_measurement", {"project": "Oat", "name": "Creaminess",
                             "weight": 2}))
    assert not any(err for _, err in results)
    with open_project("Oat") as opt:
        assert [v.name for v in opt.variables] == ["Pea protein"]
        assert [o.name for o in opt.objectives] == ["Creaminess"]


def test_egbo_error_text_reaches_claude():
    call("new_project", name="Oat")
    text, err = call("add_measurement", project="Oat", name="Creaminess",
                     weight=0)
    assert err
    assert "weight 0 must be above 0" in text


def test_unknown_project_error():
    text, err = call("add_ingredient", project="Nope", name="Sugar",
                     lowest=0, highest=5)
    assert err
    assert "No project named 'Nope'" in text


def test_warning_becomes_note():
    call("new_project", name="Oat")
    with open_project("Oat") as opt:
        opt.add_ingredient("Pea protein", 2, 8)
        opt.add_objective("Creaminess", weight=1)
        opt.tell(opt.ask(1)[0], {"Creaminess": 5})
    text, err = call("add_ingredient", project="Oat", name="Sugar",
                     lowest=2, highest=6)
    assert not err
    assert "Note: Sugar: min 2 lowered to 0" in text


def test_parallel_calls_all_land():
    call("new_project", name="Oat")

    async def go():
        async with Client(server) as c:
            async with anyio.create_task_group() as tg:
                for name in ("A", "B", "C"):
                    tg.start_soon(c.call_tool, "add_ingredient",
                                  {"project": "Oat", "name": name,
                                   "lowest": 0, "highest": 5})
    anyio.run(go)
    with open_project("Oat") as opt:
        assert sorted(v.name for v in opt.variables) == ["A", "B", "C"]


def test_list_projects_counts():
    call("new_project", name="Oat")
    text, err = call("list_projects")
    assert not err
    assert "Oat — 0 recorded, 0 open" in text


def test_list_projects_when_none():
    text, _ = call("list_projects")
    assert "No projects yet" in text


def test_set_total_none_clears():
    session(("new_project", {"name": "Oat"}),
            ("add_ingredient", {"project": "Oat", "name": "A",
                                "lowest": 0, "highest": 100}),
            ("add_ingredient", {"project": "Oat", "name": "B",
                                "lowest": 0, "highest": 100}),
            ("set_total", {"project": "Oat", "total": 100}))
    with open_project("Oat") as opt:
        assert opt.formulation_total == 100
    _, err = call("set_total", project="Oat", total=None)
    assert not err
    with open_project("Oat") as opt:
        assert opt.formulation_total is None


def test_fix_ingredient_zero_removes():
    session(("new_project", {"name": "Oat"}),
            ("add_ingredient", {"project": "Oat", "name": "A",
                                "lowest": 0, "highest": 5}),
            ("fix_ingredient", {"project": "Oat", "name": "A", "value": 0}))
    with open_project("Oat") as opt:
        assert (opt.variables[0].low, opt.variables[0].high) == (0, 0)


def test_limits():
    results = session(
        ("new_project", {"name": "Oat"}),
        ("add_ingredient", {"project": "Oat", "name": "A",
                            "lowest": 0, "highest": 5}),
        ("add_ingredient", {"project": "Oat", "name": "B",
                            "lowest": 0, "highest": 5}),
        ("add_limit", {"project": "Oat", "ingredients": ["A", "B"],
                       "highest": 8}),
        ("add_property_limit", {"project": "Oat", "property": "Fat",
                                "values_per_100g": {"A": 10, "B": 50},
                                "highest": 30}))
    assert not any(err for _, err in results), results
    with open_project("Oat") as opt:
        assert len(opt.quantity_limits) == 1
        assert len(opt.property_limits) == 1


def test_process_parameter_and_range():
    results = session(
        ("new_project", {"name": "Oat"}),
        ("add_process_parameter", {"project": "Oat", "name": "Mix time",
                                   "lowest": 1, "highest": 10, "step": 1}),
        ("set_range", {"project": "Oat", "name": "Mix time",
                       "lowest": 2, "highest": 6}))
    assert not any(err for _, err in results), results
    with open_project("Oat") as opt:
        assert (opt.variables[0].low, opt.variables[0].high) == (2, 6)


def test_unwritable_folder_explained(tmp_path, monkeypatch):
    def refuse(name):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(_projects, "create_project", refuse)
    text, err = call("new_project", name="Oat")
    assert err
    assert f"Can't read or write {tmp_path}: Permission denied." in text


def test_access_hint_on_mac(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "Privacy & Security" in mcp_server._access_hint()


def test_access_hint_on_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    hint = mcp_server._access_hint()
    assert "Ransomware protection" in hint
    assert "Privacy & Security" not in hint


def test_instructions_name_the_real_folder(tmp_path):
    text = mcp_server._instructions()
    assert f"Projects are saved in {tmp_path}, " in text
    assert "~/Documents" not in text


def test_setup_drop_lists_numbers():
    call("new_project", name="Oat")
    with open_project("Oat") as opt:
        opt.add_ingredient("A", 0, 5)
        opt.add_objective("Taste", weight=1)
        opt.ask(2)
    text, _ = call("set_range", project="Oat", name="A", lowest=1, highest=5)
    assert "Dropped 2 open formulations (1, 2)." in text
