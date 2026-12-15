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


STARTERS = {"start_project": "Start a project",
            "record_scores": "Record tasting scores",
            "best": "What's best so far"}


def test_starting_messages_listed():
    async def prompts(c):
        return {p.name: p.title for p in (await c.list_prompts()).prompts}
    assert run(prompts) == STARTERS


@pytest.mark.parametrize("name,words", [
    ("start_project", "lowest and highest"),
    ("record_scores", "open formulations"),
    ("best", "best so far")])
def test_starting_message_text(name, words):
    async def text(c):
        r = await c.get_prompt(name)
        return r.messages[0].content.text
    assert words in run(text)
