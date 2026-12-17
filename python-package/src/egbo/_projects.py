"""Projects for the MCP server: one egbo file per project, in one folder."""
import contextlib
import os
import sys
import unicodedata
from pathlib import Path

from egbo.optimizer import Optimizer

MAX_NAME = 80
FORBIDDEN = '<>:"/\\|?*'
RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10))}


class ProjectError(ValueError):
    """A project name refused, missing or taken. The message is shown to users."""


def projects_dir() -> Path:
    """EGBO_PROJECTS_DIR, else Documents/EGBO. Created on the first save."""
    folder = os.environ.get("EGBO_PROJECTS_DIR")
    return Path(folder) if folder else _documents() / "EGBO"


def _documents() -> Path:
    """The Documents folder. On Windows, wherever Windows keeps it (OneDrive
    often moves it on company laptops)."""
    if sys.platform == "win32":
        try:
            return _windows_documents()
        except OSError:
            pass
    return Path.home() / "Documents"


def _windows_documents() -> Path:
    import ctypes
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

    documents = GUID(0xFDD39AD0, 0x238F, 0x46AF, (ctypes.c_ubyte * 8)(
        0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7))
    found = ctypes.c_wchar_p()
    result = ctypes.windll.shell32.SHGetKnownFolderPath(
        ctypes.byref(documents), 0, None, ctypes.byref(found))
    try:
        if result != 0 or not found.value:
            raise OSError(f"Windows has no Documents folder ({result})")
        return Path(found.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(found)


def _key(name: str) -> str:
    """How Mac and Windows compare file names: case and accent form ignored."""
    return unicodedata.normalize("NFC", name).casefold()


def _clean(name) -> str:
    name = unicodedata.normalize("NFC", str(name).strip())
    if not name:
        raise ProjectError("A project needs a name")
    if len(name) > MAX_NAME:
        raise ProjectError(f"Project names are at most {MAX_NAME} characters")
    if any(c in name for c in FORBIDDEN) or any(ord(c) < 32 for c in name):
        raise ProjectError(f"{name!r}: a project name can't contain "
                           f"{' '.join(FORBIDDEN)} or control characters")
    if name.startswith("."):
        raise ProjectError(f"{name!r}: a project name can't start with a dot")
    if name.endswith("."):
        raise ProjectError(f"{name!r}: a project name can't end with a dot")
    if name.split(".")[0].strip().upper() in RESERVED:
        raise ProjectError(f"{name!r}: that name is reserved by Windows")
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
