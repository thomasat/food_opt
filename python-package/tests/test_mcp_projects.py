"""The MCP server's project folder: one egbo file per project, by name."""
import sys
from pathlib import Path

import pytest

from egbo import _projects

from egbo._projects import (ProjectError, create_project, list_projects,
                            open_project, projects_dir)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("EGBO_PROJECTS_DIR", str(tmp_path / "projects"))
    return tmp_path / "projects"


def test_default_folder_is_documents_egbo(monkeypatch, tmp_path):
    monkeypatch.delenv("EGBO_PROJECTS_DIR", raising=False)
    monkeypatch.setattr(_projects, "_documents", lambda: tmp_path / "Docs")
    assert projects_dir() == tmp_path / "Docs" / "EGBO"


@pytest.mark.skipif(sys.platform == "win32", reason="Mac and Linux")
def test_documents_is_home_documents(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert _projects._documents() == tmp_path / "Documents"


def test_windows_documents_from_windows(monkeypatch, tmp_path):
    """OneDrive often moves Documents on company laptops: ask Windows."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_projects, "_windows_documents",
                        lambda: tmp_path / "OneDrive - Acme" / "Documents")
    assert _projects._documents() == tmp_path / "OneDrive - Acme" / "Documents"


def test_windows_documents_falls_back_to_home(monkeypatch, tmp_path):
    def fail():
        raise OSError("no known folder")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_projects, "_windows_documents", fail)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert _projects._documents() == tmp_path / "Documents"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_documents_is_a_real_folder():
    assert _projects._windows_documents().is_dir()


@pytest.mark.parametrize("bad", list('<>:"/\\|?*'))
def test_windows_forbidden_characters_refused(folder, bad):
    with pytest.raises(ProjectError, match="can't contain"):
        create_project(f"Oat{bad}2")


@pytest.mark.parametrize("bad", ["CON", "nul", "Aux", "PRN", "com1", "LPT9",
                                 "con.test", "NUL .x"])
def test_reserved_windows_names_refused(folder, bad):
    with pytest.raises(ProjectError, match="reserved"):
        create_project(bad)


@pytest.mark.parametrize("good", ["Console", "Conserve", "COM10", "Nutty"])
def test_names_like_reserved_ones_accepted(folder, good):
    assert create_project(good) == good


def test_trailing_dot_refused(folder):
    with pytest.raises(ProjectError, match="end with a dot"):
        create_project("Oat yogurt.")


def test_create_then_list(folder):
    assert create_project(" Oat yogurt ") == "Oat yogurt"
    assert list_projects() == ["Oat yogurt"]


def test_list_is_empty_before_any_project(folder):
    assert list_projects() == []


def test_open_saves_on_success(folder):
    create_project("p")
    with open_project("p") as opt:
        opt.add_ingredient("Sugar", 0, 5)
    with open_project("p") as opt:
        assert [v.name for v in opt.variables] == ["Sugar"]


def test_open_does_not_save_on_error(folder):
    create_project("p")
    with pytest.raises(RuntimeError):
        with open_project("p") as opt:
            opt.add_ingredient("Sugar", 0, 5)
            raise RuntimeError
    with open_project("p") as opt:
        assert opt.variables == []


def test_case_insensitive_lookup(folder):
    create_project("Oat")
    with open_project("oat") as opt:
        opt.add_ingredient("Sugar", 0, 5)
    assert list_projects() == ["Oat"]


def test_duplicate_refused_any_case(folder):
    create_project("Oat")
    with pytest.raises(ProjectError, match="already exists"):
        create_project("OAT")


@pytest.mark.parametrize("bad", ["", "  ", "a/b", "a\\b", "a:b", ".hidden",
                                 "x" * 81, "tab\there"])
def test_bad_names_refused(folder, bad):
    with pytest.raises(ProjectError):
        create_project(bad)
    assert list_projects() == []


def test_missing_project_lists_known(folder):
    create_project("Oat")
    with pytest.raises(ProjectError,
                       match="No project named 'Rice'; projects: Oat"):
        with open_project("Rice"):
            pass


def test_missing_project_when_none_exist(folder):
    with pytest.raises(ProjectError, match="No project named 'Rice'; no projects yet"):
        with open_project("Rice"):
            pass


def test_folder_created_on_first_write(folder):
    assert not folder.exists()
    create_project("p")
    assert (folder / "p.json").exists()


def test_load_project_reads_without_saving(folder):
    from egbo._projects import load_project
    create_project("p")
    before = (folder / "p.json").stat().st_mtime_ns
    opt = load_project("P")
    opt.add_ingredient("Sugar", 0, 5)
    assert (folder / "p.json").stat().st_mtime_ns == before
    assert load_project("p").variables == []


def test_unicode_forms_of_one_name_are_one_project(folder):
    import unicodedata
    composed = unicodedata.normalize("NFC", "Café")
    decomposed = unicodedata.normalize("NFD", "Café")
    create_project(composed)
    with open_project(composed) as opt:
        opt.add_ingredient("Sugar", 0, 5)
    with pytest.raises(ProjectError, match="already exists"):
        create_project(decomposed)
    with open_project(decomposed) as opt:
        assert [v.name for v in opt.variables] == ["Sugar"]
