"""Switching language, the Python side (spec 2026-11-30-spanish-desktop §3,
§4, §18): the sidebar link the desktop shells intercept, the tab the app
reopens on after the relaunch, and the busy file that tells a shell a Round
is being generated.

The shells set FOODOPT_LANGUAGE (always), FOODOPT_OPEN_TAB (only on the
relaunch after a switch) and FOODOPT_BUSY_FILE. The web app sets none.
"""
import os

import pytest
from streamlit.testing.v1 import AppTest

import sample_projects as sp
import storage as storage_backend
import ui_helpers
import wording
from food_bo import FoodOptimizer
from tests.spanish_run import run_in_spanish

APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app.py")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("FOODOPT_LANGUAGE", "FOODOPT_OPEN_TAB", "FOODOPT_BUSY_FILE"):
        monkeypatch.delenv(name, raising=False)


def _sidebar_texts(at):
    out = []
    for kind in ("markdown", "caption", "button", "expander", "subheader"):
        for el in at.sidebar.get(kind):
            out.append(str(getattr(el, "value", None) or getattr(el, "label", "")))
    return out


# ------------------------------------------------------------------ #
#  The link
# ------------------------------------------------------------------ #

def test_no_link_on_web():
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    texts = _sidebar_texts(at)
    assert not any("Español" in t or "English" in t for t in texts), texts
    assert not any("foodopt_language" in t for t in texts), texts


def test_link_english_mode(monkeypatch):
    monkeypatch.setenv("FOODOPT_LANGUAGE", "en")
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    first = at.sidebar.markdown[0].value
    assert first == "[Español](?foodopt_language=es&foodopt_tab=0)", first


def test_link_carries_tab(monkeypatch):
    monkeypatch.setenv("FOODOPT_LANGUAGE", "en")
    sp.ensure(storage_backend.LocalStorage())
    at = AppTest.from_file(APP_PATH, default_timeout=600)
    at.session_state["_loaded_project"] = sp.ROUND6
    at.run()
    at.session_state["main_tab"] = wording.TAB_RESULTS
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert "foodopt_tab=2" in at.sidebar.markdown[0].value, at.sidebar.markdown[0].value


def test_link_follows_a_tab_move_made_this_run(monkeypatch):
    """A move asked for on the previous run (go_to_tab) lands after the
    sidebar is drawn: the link still names the tab the reader is on."""
    monkeypatch.setenv("FOODOPT_LANGUAGE", "en")
    sp.ensure(storage_backend.LocalStorage())
    at = AppTest.from_file(APP_PATH, default_timeout=600)
    at.session_state["_loaded_project"] = sp.ROUND6
    at.run()
    at.session_state["_pending_tab"] = wording.TAB_INSIGHTS
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert "foodopt_tab=3" in at.sidebar.markdown[0].value, at.sidebar.markdown[0].value


def test_language_link_values_are_each_languages_own_name():
    assert wording.LANGUAGE_LINK_TO_SPANISH == "Español"
    assert wording.LANGUAGE_LINK_TO_ENGLISH == "English"


def test_link_in_spanish_reads_english():
    got = run_in_spanish(r'''
import json, os, tempfile
from pathlib import Path
from streamlit.testing.v1 import AppTest
app = str(Path("app.py").resolve())
os.chdir(tempfile.mkdtemp())
at = AppTest.from_file(app, default_timeout=300)
at.run()
print(json.dumps({"exceptions": [str(e.value) for e in at.exception],
                  "first": at.sidebar.markdown[0].value}))
''')
    assert got["exceptions"] == []
    assert got["first"] == "[English](?foodopt_language=en&foodopt_tab=0)"


# ------------------------------------------------------------------ #
#  The tab after a relaunch
# ------------------------------------------------------------------ #

def test_open_tab_on_relaunch(monkeypatch):
    monkeypatch.setenv("FOODOPT_LANGUAGE", "en")
    monkeypatch.setenv("FOODOPT_OPEN_TAB", "2")
    storage = storage_backend.LocalStorage()
    sp.ensure(storage)
    storage.remember_opened(sp.ROUND6)
    at = AppTest.from_file(APP_PATH, default_timeout=600)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["_loaded_project"] == sp.ROUND6
    assert at.session_state["main_tab"] == wording.TAB_RESULTS
    assert "foodopt_tab=2" in at.sidebar.markdown[0].value


def test_open_tab_is_dropped_when_the_project_does_not_load(monkeypatch, tmp_path):
    """The reopened project is damaged: the page stops on its error, and
    the relaunch's tab must not wait for the next project opened."""
    monkeypatch.setenv("FOODOPT_LANGUAGE", "en")
    monkeypatch.setenv("FOODOPT_OPEN_TAB", "2")
    storage = storage_backend.LocalStorage()
    sp.ensure(storage)
    (tmp_path / "Broken.pkl").write_text("not a project", encoding="utf-8")
    storage.remember_opened("Broken")
    at = AppTest.from_file(APP_PATH, default_timeout=600)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["_loaded_project"] == "Broken"
    assert at.session_state.optimizer.load_error
    assert "_relaunch_tab" not in at.session_state
    # The next project opened follows the landing rule.
    at.session_state["_loaded_project"] = sp.ROUND6
    at.session_state["_land_on_open"] = True
    del at.session_state["optimizer"]
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    opt = FoodOptimizer(sp.ROUND6, storage=storage)
    assert at.session_state["main_tab"] == ui_helpers.landing_tab(opt)
    assert at.session_state["main_tab"] != wording.TAB_RESULTS


def test_without_open_tab_the_landing_rule_stands(monkeypatch):
    storage = storage_backend.LocalStorage()
    sp.ensure(storage)
    storage.remember_opened(sp.ROUND6)
    at = AppTest.from_file(APP_PATH, default_timeout=600)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    opt = FoodOptimizer(sp.ROUND6, storage=storage)
    assert at.session_state["main_tab"] == ui_helpers.landing_tab(opt)
    assert at.session_state["main_tab"] != wording.TAB_RESULTS


@pytest.mark.parametrize("value", ["", "4", "-1", "two"])
def test_an_unusable_open_tab_is_ignored(value, monkeypatch):
    monkeypatch.setenv("FOODOPT_OPEN_TAB", value)
    assert ui_helpers.relaunch_tab() is None


def test_open_tab_names_each_tab(monkeypatch):
    tabs = [wording.TAB_SETUP, wording.TAB_BATCH, wording.TAB_RESULTS, wording.TAB_INSIGHTS]
    for n, label in enumerate(tabs):
        monkeypatch.setenv("FOODOPT_OPEN_TAB", str(n))
        assert ui_helpers.relaunch_tab() == label


# ------------------------------------------------------------------ #
#  The busy file
# ------------------------------------------------------------------ #

@pytest.fixture
def burger():
    opt = FoodOptimizer("burger")
    opt.set_amount_unit("g")
    opt.add_ingredient("Pea protein", 0, 25)
    opt.add_ingredient("Methylcellulose", 0, 3)
    opt.add_objective("Juiciness", 1.0, goal="target", target=7,
                      min_val=0, max_val=10, unit="/10")
    return opt


def _generate_with(ask, tmp_path, monkeypatch):
    busy = tmp_path / "state" / "generating"
    busy.parent.mkdir()
    monkeypatch.setenv("FOODOPT_LANGUAGE", "en")
    monkeypatch.setenv("FOODOPT_BUSY_FILE", str(busy))
    seen = []

    def spy(self, *a, **k):
        seen.append(busy.exists())
        return ask(self, *a, **k)

    monkeypatch.setattr(FoodOptimizer, "ask", spy)
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.session_state["_loaded_project"] = "burger"
    at.session_state["main_tab"] = wording.TAB_BATCH
    at.run()
    assert not busy.exists()
    next(b for b in at.button if b.key == "generate").click()
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return busy, seen, at


def test_busy_marker_spans_generate(burger, tmp_path, monkeypatch):
    real_ask = FoodOptimizer.ask
    busy, seen, at = _generate_with(real_ask, tmp_path, monkeypatch)
    assert seen == [True]
    assert not busy.exists()
    assert FoodOptimizer("burger").pending_batch


def test_busy_marker_is_removed_when_generate_raises(burger, tmp_path, monkeypatch):
    def broken(self, *a, **k):
        raise RuntimeError("solver blew up")

    busy, seen, at = _generate_with(broken, tmp_path, monkeypatch)
    assert seen == [True]
    assert not busy.exists()
    assert at.error   # the failure is still said


def test_busy_marker_without_the_variable_writes_nothing(tmp_path):
    with ui_helpers.busy_marker():
        pass
    assert list(tmp_path.iterdir()) == []


def test_busy_marker_never_raises_for_a_missing_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("FOODOPT_BUSY_FILE", str(tmp_path / "gone" / "generating"))
    ran = []
    with ui_helpers.busy_marker():
        ran.append(True)
    assert ran == [True]
    assert not (tmp_path / "gone").exists()


def test_busy_marker_removes_the_file_when_the_body_raises(tmp_path, monkeypatch):
    busy = tmp_path / "generating"
    monkeypatch.setenv("FOODOPT_BUSY_FILE", str(busy))
    with pytest.raises(KeyError):
        with ui_helpers.busy_marker():
            assert busy.exists()
            raise KeyError("x")
    assert not busy.exists()
