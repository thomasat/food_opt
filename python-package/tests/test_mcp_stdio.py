"""The egbo-mcp command as Claude Desktop and Claude Code start it."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp.client import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402


def test_check_flag():
    done = subprocess.run([sys.executable, "-m", "egbo.mcp_server", "--check"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert "egbo is ready" in done.stdout


def test_full_round_over_stdio(tmp_path):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "egbo.mcp_server"],
        env={**os.environ, "EGBO_PROJECTS_DIR": str(tmp_path)})

    async def go():
        out = []
        async with Client(params) as c:
            async def call(tool, **args):
                r = await c.call_tool(tool, args)
                text = "\n".join(x.text for x in r.content)
                assert not r.is_error, text
                out.append(text)
            await call("new_project", name="Oat")
            await call("add_ingredient", project="Oat", name="Pea protein",
                       lowest=2, highest=8)
            await call("add_measurement", project="Oat", name="Creaminess",
                       weight=1)
            await call("suggest_batch", project="Oat", count=2)
            await call("record_results", project="Oat", rows=[
                {"formulation": 1, "results": {"Creaminess": 6}},
                {"formulation": 2, "results": {"Creaminess": 4}}])
            await call("show_history", project="Oat")
        return out
    out = anyio.run(go)
    assert out[4].startswith("Recorded 2:")
    assert "| 1 |" in out[5] and "| 2 |" in out[5]
    assert (tmp_path / "Oat.json").exists()
