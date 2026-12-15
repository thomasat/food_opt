"""Projects for the MCP server: one egbo file per project, in one folder."""
import contextlib
import os
import unicodedata
from pathlib import Path

from egbo.optimizer import Optimizer

MAX_NAME = 80


class ProjectError(ValueError):
    """A project name refused, missing or taken. The message is shown to users."""


def projects_dir() -> Path:
    """EGBO_PROJECTS_DIR, else ~/Documents/EGBO. Created on the first save."""
    folder = os.environ.get("EGBO_PROJECTS_DIR")
    return Path(folder) if folder else Path.home() / "Documents" / "EGBO"


def _key(name: str) -> str:
    """How the Mac file system compares names: case and accent form ignored."""
    return unicodedata.normalize("NFC", name).casefold()


def _clean(name) -> str:
    name = unicodedata.normalize("NFC", str(name).strip())
    if not name:
        raise ProjectError("A project needs a name")
    if len(name) > MAX_NAME:
        raise ProjectError(f"Project names are at most {MAX_NAME} characters")
    if any(c in name for c in "/\\:") or any(ord(c) < 32 for c in name):
        raise ProjectError(f"{name!r}: a project name can't contain / \\ : "
                           "or control characters")
    if name.startswith("."):
        raise ProjectError(f"{name!r}: a project name can't start with a dot")
    return name


def _files() -> dict[str, Path]:
    folder = projects_dir()
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in folder.glob("*.json")
            if not p.name.startswith(".")}


def _find(name: str) -> Path | None:
    key = _key(name)
    for stem, path in _files().items():
        if _key(stem) == key:
            return path
    return None


def list_projects() -> list[str]:
    """Project names, sorted ignoring case."""
    return sorted(_files(), key=str.casefold)


def create_project(name) -> str:
    """Save a new, empty project. Returns its cleaned name."""
    name = _clean(name)
    existing = _find(name)
    if existing is not None:
        raise ProjectError(f"A project named '{existing.stem}' already exists")
    folder = projects_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    if path.exists():  # another spelling the file system treats as the same
        raise ProjectError(f"A project named '{name}' already exists")
    Optimizer().save(path)
    return name


def _path(name) -> Path:
    name = _clean(name)
    path = _find(name)
    if path is None:
        known = list_projects()
        listed = ("projects: " + ", ".join(known)) if known else "no projects yet"
        raise ProjectError(f"No project named '{name}'; {listed}")
    return path


def load_project(name) -> Optimizer:
    """Read a project without saving it back."""
    return Optimizer.load(_path(name))


@contextlib.contextmanager
def open_project(name):
    """Yield the project's Optimizer; save it only if the block succeeds."""
    path = _path(name)
    opt = Optimizer.load(path)
    yield opt
    opt.save(path)
