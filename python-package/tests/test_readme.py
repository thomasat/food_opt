"""The README's example runs as written."""
import re

import pytest
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_example_runs(tmp_path, monkeypatch):
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)
    assert len(blocks) == 1
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(blocks[0], scope)
    assert len(scope["batch"]) == 3
    assert all(r["Coconut oil"] == 2 for r in scope["batch"])
    assert len(scope["opt"].history()) == 3


def uvx_lines(text):
    """Every command line or config line that starts the egbo server."""
    return [ln for ln in text.splitlines() if "egbo-mcp" in ln]


ROOT_README = README.parents[1] / "README.md"


@pytest.mark.parametrize("readme", [README, ROOT_README], ids=["egbo", "app"])
def test_claude_setup_lines_pin_python_and_match_setup(readme):
    """A fresh uv picks the newest Python, which PyTorch may not support yet.
    Every line uses the same download as egbo-mcp --setup writes."""
    from egbo._claude_setup import SOURCE
    lines = uvx_lines(readme.read_text())
    assert len(lines) >= 2
    for line in lines:
        assert "--python" in line, line
        assert SOURCE in line, line
