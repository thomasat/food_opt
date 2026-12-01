"""desktop/shared/messages.json holds every string the desktop shells and
the launcher show. These tests tie it to the Mac sources in both directions:
each Mac text is the Swift or launcher.sh literal it names, and every Mac
screen literal is in messages.json or on a Mac-only list below."""
import re

import pytest

from tests.mac_sources import (
    is_machinery, launcher_sh_literals, normalize, strip_placeholders,
    swift_literals, swift_scope, swift_screen_literals)
from tests.shared_texts import LANGUAGES, REPO, entries, messages_doc, text_for, texts
from tests.test_food_bo import _launcher_lines

KINDS = {"title", "body", "line", "label", "button", "menu"}

# Swift screen literals with no counterpart in messages.json. Every one a
# person reads is in messages.json (as a Mac-only entry where Windows has no
# counterpart), so it has Spanish.
MAC_ONLY_SWIFT = {
    # Machinery that reads like words: paths, keys and names.
    "/Applications/Food Optimizer.app",
    "CFBundleShortVersionString",
    "FoodOptimizer",
    "FoodOptimizerMain",
    "Glass",
    "Library/Application Support/FoodOptimizer",
    # The language machinery: defaults keys and environment variables.
    "AppleLanguages",
    "FoodOptimizerSetAppleLanguages",
    "FOODOPT_BUSY_FILE",
    "FOODOPT_LANGUAGE",
    "HOME",
    # The launcher-line prefixes the window recognises setup by; the shared
    # page mirrors them in status.js SETUP_STEP_PREFIXES.
    "Downloading Python",
    "Creating environment",
    "Updating components",
    "Installing components",
    "Finishing setup",
}

# launcher.sh lines that are logged, never shown.
MAC_ONLY_LAUNCHER = {"setup failed - most likely no internet connection"}

_ID = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)+$")
_SHARED = re.compile(r"^(pages|shell|mac-only|launcher:[A-Z_]+)$")


def test_every_entry_is_well_formed():
    ids = [e["id"] for e in entries()]
    assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1]
    for e in entries():
        assert _ID.match(e["id"]), e["id"]
        assert e["kind"] in KINDS, e
        assert "mac" in e["text"] and set(e["text"]) <= {"mac", "windows", "es"}, e
        es = e["text"].get("es")
        assert isinstance(es, dict) and "mac" in es and set(es) <= {"mac", "windows"}, e
        assert (e["mac"] is None) == (e["text"]["mac"] is None), e
        assert _SHARED.match(e["shared"]), e


def _located():
    return [e for e in entries() if e["mac"]]


@pytest.mark.parametrize("entry", _located(), ids=lambda e: e["id"])
def test_mac_text_is_the_literal_it_names(entry):
    source, anchor = entry["mac"].split(":", 1)
    want = normalize(entry["text"]["mac"])
    if source == "FoodOptimizerApp.swift":
        found = {normalize(s) for s in swift_literals(swift_scope(anchor))}
    else:
        assert source == "launcher.sh", entry["mac"]
        found = {normalize(s) for s in launcher_sh_literals(anchor)}
        if _is_an_instance(entry["text"]["mac"], found):
            return
    assert want in found, (entry["id"], sorted(found))


def _is_an_instance(template: str, literals) -> bool:
    """True when every literal is the template with each {name} filled in:
    the launcher writes the step phrase out ("step 2 of 3"), and the window
    shows it through the template."""
    if not _PLACEHOLDER.search(template) or not literals:
        return False
    pattern = re.sub(r"\\\{[a-z_]+\\\}", r"\\S+", re.escape(template))
    return all(re.fullmatch(pattern, lit) for lit in literals)


def _stripped_mac_texts():
    return {strip_placeholders(e["text"]["mac"]) for e in entries() if e["text"]["mac"]}


def test_every_swift_screen_literal_is_in_messages():
    assert swift_screen_literals() - MAC_ONLY_SWIFT - _stripped_mac_texts() == set()


def test_every_launcher_screen_line_is_in_messages():
    missing = set(_launcher_lines(REPO)) - MAC_ONLY_LAUNCHER - _stripped_mac_texts()
    assert missing == set()


def test_mac_only_allowlists_hold_only_real_literals():
    assert MAC_ONLY_SWIFT <= swift_screen_literals(), MAC_ONLY_SWIFT - swift_screen_literals()
    assert MAC_ONLY_LAUNCHER <= set(_launcher_lines(REPO))


def test_machinery_rules():
    """The literal filter keeps words and drops code."""
    assert is_machinery("pageZoom") and is_machinery("foodopt://retry")
    assert is_machinery("display:none") and is_machinery("q")
    assert not is_machinery("File") and not is_machinery("Try again")
    assert messages_doc()["_comment"]


# ---------- the Windows side ----------

def test_every_entry_names_its_windows_text():
    for e in entries():
        assert text_for(e, "windows") is None or isinstance(text_for(e, "windows"), str), e["id"]


def test_windows_text_is_written_only_when_it_differs():
    for e in entries():
        for text in (e["text"], e["text"].get("es") or {}):
            if "windows" in text:
                assert text["windows"] != text["mac"], e["id"]


def test_an_absent_windows_text_is_the_mac_text():
    assert text_for({"text": {"mac": "A"}}, "windows") == "A"
    assert text_for({"text": {"mac": "A", "windows": None}}, "windows") is None
    assert text_for({"text": {"mac": "A", "windows": "B"}}, "windows") == "B"
    assert text_for({"text": {"mac": "A", "windows": "B"}}, "mac") == "A"


def test_mac_only_entries_have_no_windows_text():
    by_id = {e["id"]: e for e in entries()}
    mac_only = ["steps.title.updating", "steps.download", "steps.note.first_run",
                "steps.note.upgrade", "menu.file.close_window"]
    mac_only += [i for i in by_id if i.startswith(("error.needs_internet.", "error.no_space.",
                                                   "menu.edit", "menu.window"))]
    mac_only += [i for i in by_id if i.startswith("launcher.status.")
                 and i not in ("launcher.status.load", "launcher.status.starting")]
    assert len(mac_only) > 20
    for i in mac_only:
        assert text_for(by_id[i], "windows") is None, i


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def test_new_windows_strings_follow_the_copy_rules():
    for e in entries():
        win, mac = text_for(e, "windows"), e["text"]["mac"]
        if not isinstance(win, str) or win == mac:
            continue
        words = len(win.split())
        if e["kind"] in ("label", "button", "menu"):
            assert words <= 5, e["id"]
        elif e["kind"] == "title":
            assert words <= 8, e["id"]
        else:
            for sentence in _SENTENCE.split(win):
                assert len(sentence.split()) <= 10, (e["id"], sentence)


_MAC_TERMS = re.compile(r"Finder|this Mac|⌘|Cmd|Applications|~/|\bMac\b|\bdmg\b|\bNumbers\b")
_WINDOWS_TERMS = ("this PC", "File Explorer", "Ctrl", "Windows", "WebView2", "Reinstall")


_MAC_TERMS_ES = re.compile(r"Aplicaciones|este Mac")
_WINDOWS_TERMS_ES = ("este PC", "Explorador de archivos")


def test_no_mac_terms_in_windows_texts():
    for lang in LANGUAGES:
        for i, t in texts("windows", lang).items():
            assert not _MAC_TERMS.search(t), (lang, i, t)
            assert not _MAC_TERMS_ES.search(t), (lang, i, t)


def test_no_windows_terms_in_mac_texts():
    for lang in LANGUAGES:
        for i, t in texts("mac", lang).items():
            assert not any(term in t for term in _WINDOWS_TERMS + _WINDOWS_TERMS_ES), (lang, i, t)


def test_mac_menu_keys_match_swift():
    from tests.mac_sources import swift_menu_items
    pairs = set(swift_menu_items())
    for e in messages_doc()["menus"]:
        for key in e["keys"]["mac"]:
            assert (e["text"]["mac"], key) in pairs, (e["id"], key)


def _windows_menu_ids():
    layout = messages_doc()["menu_layout"]["windows"]
    return [i for b in layout for i in [b["menu"], *b["items"]] if i != "-"]


def test_every_menu_id_is_used_by_the_windows_shell():
    cs = sorted((REPO / "desktop" / "windows" / "FoodOptimizer").glob("**/*.cs"))
    if not cs:
        pytest.skip("phase 4 adds the C# shell")
    from tests.shared_texts import read_lf
    source = "\n".join(read_lf(p) for p in cs)
    for i in _windows_menu_ids():
        assert i in source, i


# ---------- Spanish ----------

_PLACEHOLDER = re.compile(r"\{[a-z_]+\}")


@pytest.mark.parametrize("os_name", ["mac", "windows"])
def test_every_message_has_spanish(os_name):
    """Spanish is shown exactly where English is, on each OS, with the same
    {placeholders}."""
    for e in entries():
        en, es = text_for(e, os_name), text_for(e, os_name, "es")
        assert (en is None) == (es is None), (os_name, e["id"], en, es)
        if en is not None:
            assert sorted(_PLACEHOLDER.findall(es)) == sorted(_PLACEHOLDER.findall(en)), (
                os_name, e["id"], en, es)


# Messages whose Spanish reads exactly as the English (spec §15's softer
# check), one reason each; any other is a missed translation.
SAME_IN_SPANISH = {
    "steps.elapsed": "\"{seconds} s\": the SI symbol for seconds, in both languages.",
    "footer.name": "The app name stays \"Food Optimizer\".",
    "window.title": "The app name stays \"Food Optimizer\".",
    "dialog.title": "The app name stays \"Food Optimizer\".",
    "about.body": "The app name and its version number.",
    "menu.view.language": "\"Language / Idioma\" names itself in both languages.",
    "menu.view.language.en": "Each language is named in its own words.",
    "menu.view.language.es": "Each language is named in its own words.",
}


def test_spanish_message_differs_from_english():
    """Every message reads differently in Spanish on each OS it is shown on,
    unless SAME_IN_SPANISH says why it may not; and every entry there is
    still the same somewhere, or it would hide the next missed one."""
    same = {(os_name, e["id"]) for e in entries() for os_name in ("mac", "windows")
            if text_for(e, os_name) is not None
            and text_for(e, os_name) == text_for(e, os_name, "es")}
    assert sorted(i for i in same if i[1] not in SAME_IN_SPANISH) == []
    assert sorted(set(SAME_IN_SPANISH) - {i for _, i in same}) == []


def test_spanish_texts_are_utf8_not_escapes():
    """The file keeps accents as UTF-8 characters, as the C# loader and the
    tests read it, never as \\u escapes."""
    from tests.shared_texts import MESSAGES
    raw = MESSAGES.read_bytes()
    assert b"\\u00" not in raw
    assert "Edición".encode("utf-8") in raw


LANGUAGE_MENU = {
    "menu.view.language": "Language / Idioma",
    "menu.view.language.en": "English",
    "menu.view.language.es": "Español",
}


def test_language_menu_entries():
    """The language menu reads the same in both languages, on both OSes."""
    by_id = {e["id"]: e for e in messages_doc()["menus"]}
    for i, want in LANGUAGE_MENU.items():
        e = by_id[i]
        assert e["kind"] == "menu" and e["shared"] == "shell", i
        assert e["keys"] == {"mac": [], "windows": []}, i
        for lang in LANGUAGES:
            assert text_for(e, "windows", lang) == want, (i, lang)
            assert text_for(e, "mac", lang) == want, (i, lang)
        assert e["mac"] == "FoodOptimizerApp.swift:func buildMenus", i
    view = next(b for b in messages_doc()["menu_layout"]["windows"] if b["menu"] == "menu.view")
    assert view["items"] == ["menu.view.bigger", "menu.view.smaller", "menu.view.actual",
                             "-", "menu.view.language"]


SPANISH_MENUS = {
    "mac": {
        "menu.app.about": "Acerca de Food Optimizer",
        "menu.app.quit": "Salir de Food Optimizer",
        "menu.file": "Archivo",
        "menu.file.open_projects": "Abrir la carpeta de proyectos",
        "menu.edit": "Edición",
        "menu.edit.undo": "Deshacer",
        "menu.edit.redo": "Rehacer",
        "menu.edit.cut": "Cortar",
        "menu.edit.copy": "Copiar",
        "menu.edit.paste": "Pegar",
        "menu.edit.select_all": "Seleccionar todo",
        "menu.view": "Visualización",
        "menu.view.bigger": "Texto más grande",
        "menu.view.smaller": "Texto más pequeño",
        "menu.view.actual": "Tamaño real",
        "menu.window": "Ventana",
        "menu.window.minimize": "Minimizar",
        "menu.help": "Ayuda",
        "menu.help.get_help": "Obtener ayuda",
        "menu.help.show_log": "Mostrar el archivo de registro",
    },
    "windows": {
        "menu.app.about": "Acerca de Food Optimizer",
        "menu.app.quit": "Salir",
        "menu.file": "Archivo",
        "menu.file.open_projects": "Abrir la carpeta de proyectos",
        "menu.view": "Ver",
        "menu.view.bigger": "Texto más grande",
        "menu.view.smaller": "Texto más pequeño",
        "menu.view.actual": "Tamaño real",
        "menu.help": "Ayuda",
        "menu.help.start_here": "Empieza aquí",
        "menu.help.get_help": "Obtener ayuda",
        "menu.help.show_log": "Mostrar el archivo de registro",
    },
}


@pytest.mark.parametrize("os_name", ["mac", "windows"])
def test_spanish_menu_names_follow_the_os(os_name):
    es = texts(os_name, "es")
    for i, want in SPANISH_MENUS[os_name].items():
        assert es[i] == want, (os_name, i)


# The Mac-only dialogs that used to be on MAC_ONLY_SWIFT: messages now, so
# they have Spanish; Windows has no counterpart.
MAC_ONLY_DIALOGS = {
    "move.title": "title", "move.body": "body", "move.copy": "button",
    "move.not_now": "button", "move.failed.title": "title", "move.failed.body": "body",
    "alert.ok": "button", "alert.cancel": "button",
}


def test_mac_only_dialogs_are_messages():
    by_id = {e["id"]: e for e in entries()}
    for i, kind in MAC_ONLY_DIALOGS.items():
        e = by_id[i]
        assert e["kind"] == kind and e["shared"] == "shell", i
        assert e["mac"].startswith("FoodOptimizerApp.swift:"), i
        assert text_for(e, "windows") is None and text_for(e, "windows", "es") is None, i
        assert text_for(e, "mac", "es"), i
    assert texts("mac", "es")["alert.ok"] == "Aceptar"
    assert texts("mac", "es")["alert.cancel"] == "Cancelar"


def test_launcher_lines_have_their_own_spanish():
    """The launcher writes English on every language (protocol and log;
    test_food_bo pins it to these English texts); the page and the Mac shell
    show the Spanish text of the line it matches."""
    for e in entries():
        if e["id"].startswith("launcher.status."):
            es = text_for(e, "mac", "es")
            assert es and es != e["text"]["mac"], e["id"]


def test_the_step_phrase_has_its_own_spanish():
    """The launcher writes "step 2 of 3" into its English lines; in Spanish
    the window shows it as "paso 2 de 3"."""
    e = {x["id"]: x for x in entries()}["launcher.status.step"]
    assert e["text"]["mac"] == "step {n} of {total}"
    assert text_for(e, "mac", "es") == "paso {n} de {total}"
    assert text_for(e, "windows") is None and text_for(e, "windows", "es") is None
    assert e["mac"] == "launcher.sh:STEP_ENV"
    for name in ("STEP_ENV", "STEP_SYNC"):
        literals = launcher_sh_literals(name)
        assert literals and _is_an_instance(e["text"]["mac"], literals), (name, literals)


# Wording settled in review (Spain Spanish, one word for one thing).
SPANISH_POLISH = {
    "error.could_not_start.body": "Haz clic en Reintentar. Si el problema continúa, escribe a "
        "sohum.patnaik@fsi.org y adjunta el archivo que abre Ayuda › Mostrar el archivo de "
        "registro.",
    "stalled.step_fallback": "Todavía en curso",
    "error.could_not_start.another_copy":
        "Parecía que otra copia de la app se estaba iniciando, pero no llegó a terminar.",
    "help.get_help.body": "Escribe a sohum.patnaik@fsi.org. Describe el problema y lo que "
        "esperabas. Si adjuntas el archivo de registro, nos ayudas: lo encontrarás en "
        "Ayuda › Mostrar el archivo de registro.",
    "move.title": "¿Copiar Food Optimizer a Aplicaciones?",
    "move.copy": "Copiar a Aplicaciones",
}


def test_spanish_polish():
    es = texts("mac", "es")
    for i, want in SPANISH_POLISH.items():
        assert es[i] == want, i
    assert es["stalled.body"].startswith("Las descargas están tardando un poco: ")
    assert "a Aplicaciones" in es["move.body"] and "en Aplicaciones" not in es["move.body"]
    for os_name in ("mac", "windows"):
        for i, t in texts(os_name, "es").items():
            assert "Pide a informática" not in t, (os_name, i)
    assert texts("windows", "es")["webview2.missing.body"].startswith(
        "Pide al departamento de informática ")
