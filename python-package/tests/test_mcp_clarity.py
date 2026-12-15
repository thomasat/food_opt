"""What a person sees in Claude: the name, the words, the starting messages."""
import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp.client import Client  # noqa: E402

from egbo import mcp_server  # noqa: E402
from egbo.mcp_server import server  # noqa: E402


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("EGBO_PROJECTS_DIR", str(tmp_path))


def run(fn):
    async def go():
        async with Client(server) as c:
            return await fn(c)
    return anyio.run(go)


def test_claude_sees_food_optimizer():
    info = run(lambda c: _info(c))
    assert info.name == "Food Optimizer"


async def _info(c):
    return c.server_info


def test_instructions_use_the_apps_words():
    text = mcp_server._instructions()
    assert "round" in text
    assert "never a batch" in text
    assert "separate from the Food Optimizer app" in text


def test_instructions_explain_the_loop_to_newcomers():
    text = mcp_server._instructions()
    assert "no projects yet" in text
    assert "ask what they're making" in text


def test_suggest_round_replaces_suggest_batch():
    async def names(c):
        return {t.name for t in (await c.list_tools()).tools}
    tools = run(names)
    assert "suggest_round" in tools
    assert "suggest_batch" not in tools


def tool_text():
    async def tools(c):
        return {t.name: " ".join(t.description.split())
                for t in (await c.list_tools()).tools}
    return run(tools)


@pytest.mark.parametrize("tool,words", [
    # Claude Desktop's chat passes tool descriptions, not server instructions:
    # every rule that matters is in the description of the tool it governs.
    ("record_results", "never invent"),
    ("record_results", "get their yes first"),
    ("record_results", "ask the user; don't change the scale"),
    ("suggest_round", "never a batch"),
    ("suggest_round", "formulation 3"),
    ("list_projects", "explain in three short lines"),
    ("list_projects", "ask what they're making"),
    ("new_project", "separate from the Food Optimizer app"),
    ("add_ingredient", "ask before adding"),
    ("fix_ingredient", "fix it at 0"),
    ("set_range", "record their results first"),
])
def test_rules_are_in_tool_descriptions(tool, words):
    assert words in tool_text()[tool]


def test_no_starting_messages():
    """Claude Desktop's chat doesn't show MCP prompts; none are offered."""
    async def prompts(c):
        return (await c.list_prompts()).prompts
    assert run(prompts) == []


@pytest.mark.parametrize("tool", ["add_ingredient", "add_process_parameter",
                                  "add_measurement", "fix_ingredient",
                                  "set_range", "set_total", "add_limit",
                                  "add_property_limit"])
def test_changes_that_drop_open_formulations_say_so(tool):
    assert mcp_server.DROPS in tool_text()[tool]
