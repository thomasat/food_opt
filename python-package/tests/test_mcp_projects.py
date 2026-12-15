"""The MCP server's project folder: one egbo file per project, by name."""
import pytest

from egbo._projects import (ProjectError, create_project, list_projects,
                            open_project, projects_dir)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("EGBO_PROJECTS_DIR", str(tmp_path / "projects"))
    return tmp_path / "projects"


def test_default_folder_is_documents_egbo(monkeypatch, tmp_path):
    monkeypatch.delenv("EGBO_PROJECTS_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert projects_dir() == tmp_path / "Documents" / "EGBO"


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
