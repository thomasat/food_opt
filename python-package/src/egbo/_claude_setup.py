"""egbo-mcp --setup: add Food Optimizer to Claude Desktop's settings file, so
nobody has to edit it by hand."""
import json
import os
import shutil
import tempfile
from pathlib import Path

KEY = "food-optimizer"
SOURCE = ("egbo[mcp] @ https://github.com/thomasat/food_opt/archive/refs/"
          "heads/main.zip#subdirectory=python-package")
# PyTorch has no Windows-on-ARM build on PyPI; x64 Python runs everywhere.
PYTHON = {"win32": "cpython-3.13-windows-x86_64-none"}
FILE = "claude_desktop_config.json"
BACKUP = "claude_desktop_config.before-food-optimizer.json"
NO_CLAUDE = "Install Claude Desktop and open it once, then run this again."


class SetupError(Exception):
    """Setup can't continue. The message says what to do."""


def server_entry(platform: str, uvx: str, source: str = SOURCE) -> dict:
    """The settings Claude Desktop uses to start Food Optimizer."""
    return {"command": uvx,
            "args": ["--python", PYTHON.get(platform, "3.13"),
                     "--from", source, "egbo-mcp"]}


def config_path(platform: str, home: Path, env) -> Path:
    """Claude Desktop's settings file. On Windows its folder depends on how
    Claude was installed: use the newest settings file found."""
    if platform == "darwin":
        folder = home / "Library" / "Application Support" / "Claude"
        if not folder.is_dir():
            raise SetupError(NO_CLAUDE)
        return folder / FILE
    if platform == "win32":
        local = Path(env.get("LOCALAPPDATA", home / "AppData" / "Local"))
        roaming = Path(env.get("APPDATA", home / "AppData" / "Roaming"))
        found = [*local.glob(f"Claude-Data/*/{FILE}"),
                 *local.glob(f"Packages/Claude_*/LocalCache/Roaming/Claude/{FILE}"),
                 roaming / "Claude" / FILE]
        found = [p for p in found if p.is_file()]
        if not found:
            raise SetupError(NO_CLAUDE)
        return max(found, key=lambda p: p.stat().st_mtime)
    raise SetupError("Claude Desktop runs on Mac and Windows. For Claude Code, "
                     "see the egbo README.")


def find_uvx(home: Path, platform: str) -> str:
    found = shutil.which("uvx")
    if found:
        return found
    local = home / ".local" / "bin" / ("uvx.exe" if platform == "win32"
                                       else "uvx")
    if local.is_file():
        return str(local)
    raise SetupError("Can't find uvx. Install uv first (step 1).")


def connect(path: Path, entry: dict) -> None:
    """Add Food Optimizer to the settings file, keeping everything else.
    Replaces older egbo entries; backs up the original once."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig") if path.exists() else "{}"
    try:
        data = json.loads(text) if text.strip() else {}
    except ValueError:
        data = None
    servers = data.setdefault("mcpServers", {}) if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise SetupError(f"Claude's settings file isn't valid: {path}. Open "
                         "Claude, choose Settings > Developer > Edit Config "
                         "and fix it, then run this again.")
    for key in [k for k, v in servers.items()
                if k != KEY and isinstance(v, dict)
                and "egbo-mcp" in v.get("args", [])]:
        del servers[key]
    servers[KEY] = entry
    backup = path.with_name(BACKUP)
    if path.exists() and not backup.exists():
        shutil.copyfile(path, backup)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".food-optimizer-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        os.replace(temp, path)
    except BaseException:
        if os.path.exists(temp):
            os.remove(temp)
        raise
