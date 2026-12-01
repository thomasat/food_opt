"""One Start Here source (desktop/shared/start_here.src.md) renders the Mac
file byte for byte as it is today and the Windows file beside it."""
import hashlib
import importlib.util
import re

import pytest

import wording
from tests.shared_texts import REPO, flowed, read_lf

SRC = REPO / "desktop" / "shared" / "start_here.src.md"
MAC = REPO / "desktop" / "start_here.txt"
WIN = REPO / "desktop" / "windows" / "start_here.txt"
# 2026-11-24: plain-language pass (M1 chip, home folder, Go to Folder,
# named options, property limits, percentages, calculations).
# 2026-11-26: "Start Round 7" then Generate; Show Log File shows launcher.log.
MAC_SHA256 = "4cc66ee9e0e1c4aab4e4bdccd3a4828240c67a99b24d0637efa40a7d8440f2e7"


def _module():
    spec = importlib.util.spec_from_file_location(
        "start_here", REPO / "desktop" / "shared" / "start_here.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mac_render_is_todays_start_here_byte_for_byte():
    out = _module().render(read_lf(SRC), "mac").encode("utf-8")
    assert out == read_lf(MAC).encode("utf-8")
    assert hashlib.sha256(out).hexdigest() == MAC_SHA256


def test_windows_render_is_committed():
    assert _module().render(read_lf(SRC), "windows") == read_lf(WIN)


def test_directives():
    render = _module().render
    src = ("<!-- a comment -->\nboth\n<!-- mac -->\nmac only\n<!-- end -->\n"
           "<!-- windows -->\nwin only\n<!-- end -->\nboth again\n")
    assert render(src, "mac") == "both\nmac only\nboth again\n"
    assert render(src, "windows") == "both\nwin only\nboth again\n"
    for bad in ("<!-- linux -->\nx\n<!-- end -->\n",
                "<!-- mac -->\n<!-- windows -->\nx\n<!-- end -->\n<!-- end -->\n",
                "<!-- mac -->\nx\n",
                "x\n<!-- end -->\n"):
        with pytest.raises(ValueError):
            render(bad, "mac")


def test_check_mode_reports_a_stale_render(tmp_path, monkeypatch):
    mod = _module()
    assert mod.main(["--check"]) == 0
    mac = tmp_path / "mac.txt"
    win = tmp_path / "win.txt"
    mac.write_text(read_lf(MAC), encoding="utf-8", newline="\n")
    win.write_text(read_lf(WIN).replace("INSTALL", "INSTAL", 1), encoding="utf-8", newline="\n")
    monkeypatch.setattr(mod, "OUTPUTS", {"mac": str(mac), "windows": str(win)})
    assert mod.main(["--check"]) == 1


def test_windows_start_here_says_what_the_spec_requires():
    text = flowed(read_lf(WIN))
    for needed in ("Projects are on this PC, not in OneDrive.",
                   f"Use “{wording.SAVE_A_COPY}” to back up.",
                   "Type Food Optimizer in Start.",
                   "Close the window to quit.",
                   "Run the new installer. Your projects are kept.",
                   "First opening takes longer. Keep the app's window open.",
                   "Quick access",
                   "Enable Editing",
                   "Download the Round workbook (Excel).",
                   # The three download warnings (tests/test_release_texts.py),
                   # lettered under INSTALL step 1.
                   "1. Open the Food Optimizer installer you downloaded. "
                   "Windows warns about new apps it doesn't know yet. This is expected. "
                   "To continue: "
                   "a. In Edge's download list: point at the file, click \u2026, then Keep. "
                   "b. In the box that opens: click the arrow beside Delete, then Keep anyway. "
                   "c. On the blue \"Windows protected your PC\" screen: click More info, "
                   "then Run anyway. "
                   "2. Click Install.",
                   wording.SUPPORT_EMAIL,
                   "paste %LOCALAPPDATA%\\FoodOptimizer into File Explorer's address bar "
                   "and attach launcher.log."):
        assert needed in text, needed
    assert "Setup time depends on your connection and computer." not in text
    for banned in ("Finder", "Applications", "⌘", "~/", r"\bMac\b", r"\bNumbers\b", "Apple"):
        assert not re.search(banned, text), banned


def test_no_render_ships_an_html_comment():
    """PENDING markers are comments in the source; a marker on a text line
    would leak into the render users read."""
    assert "<!--" not in read_lf(WIN)
    assert "<!--" not in read_lf(MAC)


def test_no_line_runs_past_80_characters():
    """Start Here opens in TextEdit and Notepad, which wrap a long line
    wherever the window ends; two lines ran to 102 and 121 characters."""
    for path in (MAC, WIN):
        long = [(n, len(line)) for n, line in enumerate(read_lf(path).splitlines(), 1)
                if len(line) > 80]
        assert long == [], (path.name, long)


# ---------- Spanish (Windows only; the Mac keeps its English Start Here) ----------

SRC_ES = REPO / "desktop" / "shared" / "start_here_es.src.md"
WIN_ES = REPO / "desktop" / "windows" / "start_here_es.txt"
# 2026-11-30: first Spanish Start Here (spec decided 11). The SmartScreen
# and Edge words are to be checked on a Spanish Windows (Task 17).
# Review fix 1: "Ningún otro sitio guarda una copia", "El número de lote".
# Task 17a: five quoted names brought in step with the app's Spanish
# (test_start_here_es_names_match_the_app).
WIN_ES_SHA256 = "5f653829ee9a3f961b7937b8113af580f9015794a4c37b3763322ae5f245e0db"
SMARTSCREEN_ES = ("Windows puede indicar «Editor desconocido». Haz clic en Más información "
                  "y luego en Ejecutar de todas formas.")


def test_start_here_es_rendered_and_pinned():
    out = _module().render(read_lf(SRC_ES), "windows")
    assert out == read_lf(WIN_ES)
    assert hashlib.sha256(out.encode("utf-8")).hexdigest() == WIN_ES_SHA256


def test_spanish_is_rendered_for_windows_only():
    """Spec non-goal: the Mac disk image keeps only the English Start Here."""
    outputs = _module().OUTPUTS
    assert outputs[("windows", "es")] == "desktop/windows/start_here_es.txt"
    assert not [k for k in outputs if isinstance(k, tuple) and k[0] == "mac"]
    assert outputs["mac"] == "desktop/start_here.txt"
    assert outputs["windows"] == "desktop/windows/start_here.txt"


def test_check_mode_reports_a_stale_spanish_render(tmp_path, monkeypatch):
    mod = _module()
    es = tmp_path / "es.txt"
    es.write_text(read_lf(WIN_ES), encoding="utf-8", newline="\n")
    monkeypatch.setattr(mod, "OUTPUTS", {("windows", "es"): str(es)})
    assert mod.main(["--check"]) == 0
    es.write_text(read_lf(WIN_ES).replace("INSTALACIÓN", "INSTALACION", 1),
                  encoding="utf-8", newline="\n")
    assert mod.main(["--check"]) == 1
    assert mod.main(["--write"]) == 0
    assert read_lf(es) == read_lf(WIN_ES)


def _headings(text):
    return [line for line in text.splitlines()
            if line == line.upper() and re.search(r"[A-ZÁÉÍÓÚÑ]{4}", line)]


def test_spanish_start_here_has_the_english_sections():
    english = _headings(read_lf(WIN))
    spanish = _headings(read_lf(WIN_ES))
    assert english == ["FOOD OPTIMIZER — START HERE", "INSTALL", "TRY THE SAMPLES",
                       "BURGER EXAMPLE", "YOUR FIRST ROUND", "SETTING UP YOUR OWN PROJECT",
                       "YOUR FILES AND HELP", "REVIEWING RESULTS", "EDITING CALCULATIONS"]
    assert spanish == ["FOOD OPTIMIZER — EMPIEZA AQUÍ", "INSTALACIÓN", "PRUEBA LOS EJEMPLOS",
                       "EJEMPLO DE LA HAMBURGUESA", "TU PRIMERA RONDA",
                       "CONFIGURAR TU PROPIO PROYECTO", "TUS ARCHIVOS Y AYUDA",
                       "REVISAR LOS RESULTADOS", "EDITAR CÁLCULOS"]


def test_spanish_start_here_says_what_the_spec_requires():
    text = flowed(read_lf(WIN_ES))
    for needed in ("Los proyectos están en este PC, no en OneDrive. "
                   "Ningún otro sitio guarda una copia.",
                   # Lot, not batch: "lote" alone reads as the batch size.
                   "El número de lote se indica por ingrediente",
                   "Escribe Food Optimizer en Inicio.",
                   "Cierra la ventana para salir.",
                   "Ejecuta el nuevo instalador. Tus proyectos se conservan.",
                   "La primera apertura tarda más. Mantén abierta la ventana de la aplicación.",
                   "Acceso rápido",
                   "Habilitar edición",
                   "Descarga el libro de la ronda (Excel).",
                   # The three download warnings, lettered under step 1 as
                   # in English; c. ends with the SmartScreen line.
                   "1. Abre el instalador de Food Optimizer que has descargado. "
                   "Windows avisa de las aplicaciones nuevas que aún no conoce. Es normal. "
                   "Para continuar: "
                   "a. En la lista de descargas de Edge: señala el archivo, haz clic en … "
                   "y luego en Conservar. "
                   "b. En el cuadro que se abre: haz clic en la flecha junto a Eliminar y "
                   "luego en Conservar de todos modos. "
                   "c. En la pantalla azul «Windows protegió su PC»: " + SMARTSCREEN_ES
                   + " 2. Haz clic en Instalar.",
                   wording.SUPPORT_EMAIL,
                   "pega %LOCALAPPDATA%\\FoodOptimizer en la barra de direcciones del "
                   "Explorador de archivos y adjunta launcher.log.",
                   # Streamlit's own button stays English (spec non-goal).
                   "«Browse files»",
                   # Sample projects keep their English names (spec non-goal).
                   "«Yogurt pilot - Round 6 to score»", "«Yogurt pilot - all 10 Rounds»",
                   "«Example setup - plant-based burger»", "«Round 6 results (pilot).xlsx»",
                   # Glossary terms.
                   "1 · Configurar", "2 · Preparar una ronda", "3 · Resultados", "4 · Revisión",
                   "«Generar formulaciones»", "Gestionar proyecto", "Copias guardadas",
                   "«Guardar una copia de este proyecto»", "Completar hasta el total",
                   "Archivo → Abrir la carpeta de proyectos", "Ver → Texto más grande",
                   "Ayuda → Mostrar el archivo de registro"):
        assert needed in text, needed


def test_spanish_start_here_is_spain_spanish_with_no_english_left():
    text = flowed(read_lf(WIN_ES))
    for kept in ("Food Optimizer", "Browse files", "Yogurt pilot - Round 6 to score",
                 "Yogurt pilot - all 10 Rounds", "Example setup - plant-based burger",
                 "Round 6 results (pilot).xlsx", "FoodOptimizer", "launcher.log", "OneDrive"):
        text = text.replace(kept, "")
    for english in (r"\bthe\b", r"\band\b", r"\b[Cc]lick\b", r"\b[Oo]pen\b", r"\byour\b",
                    r"\b[Rr]ounds?\b", r"\bformulations?\b", r"\bSave\b", r"\bStart\b"):
        assert not re.search(english, text), english
    # "Nada más" + verb reads as "just" or "as soon as" in Spain.
    for banned in (r"\bNada más\b", r"\busted\b", r"\bcomputadora\b", r"\bordenador\b", r"\bcliquea",
                   "Finder", "Applications", "⌘", "~/", r"\bMac\b", "Apple", '"'):
        assert not re.search(banned, text), banned


def test_spanish_start_here_shape():
    """Notepad wraps a long line wherever the window ends; a comment would
    leak into the text users read."""
    text = read_lf(WIN_ES)
    assert "<!--" not in text
    long = [(n, len(line)) for n, line in enumerate(text.splitlines(), 1) if len(line) > 80]
    assert long == []
    assert text.endswith("\n") and not text.endswith("\n\n")


# What the Spanish Start Here quotes in «» that is not the app's own words:
# Windows' and Streamlit's, and the samples' names (English, spec non-goal).
NOT_APP_NAMES_ES = {"Windows protegió su PC", "Editor desconocido", "Browse files",
                    "Yogurt pilot - Round 6 to score", "Yogurt pilot - all 10 Rounds",
                    "Example setup - plant-based burger", "Round 6 results (pilot).xlsx"}
# App names the Spanish Start Here uses without «».
UNQUOTED_APP_NAMES_ES = ("Gestionar proyecto", "Copias guardadas", "Guardar cambios",
                         "Mediciones y objetivos", "¿Y ahora qué?", "Resumen de la ronda",
                         "Números de lote de los ingredientes", "Cálculo", "Mínimo",
                         "Máximo", "Guardar los resultados subidos")

_APP_NAMES_ES = r'''
import json, wording, wording_es
seen = []
def walk(v):
    if isinstance(v, str):
        seen.append(v.replace("**", "").strip())
    elif isinstance(v, (list, tuple)):
        for x in v: walk(x)
    elif isinstance(v, dict):
        for x in v.values(): walk(x)
for name in wording_es.__all__:
    walk(getattr(wording, name))
seen.append(wording.start_round_label(7))   # Start Here's "Start Round 7"
print(json.dumps({"names": seen, "lot": wording.LOT_ENTRY_HEADING,
                  "tabs": [wording.TAB_SETUP, wording.TAB_BATCH,
                           wording.TAB_RESULTS, wording.TAB_INSIGHTS]}))
'''


def test_start_here_es_names_match_the_app():
    """Every name of the app's the Spanish Start Here gives (quoted names,
    tab names, menu paths) is the app's current Spanish text, so a reader
    finds what Start Here tells them to click."""
    from tests.shared_texts import messages_doc, texts
    from tests.spanish_run import run_in_spanish
    app = run_in_spanish(_APP_NAMES_ES)
    menus = texts("windows", "es")
    names = set(app["names"]) | set(menus.values())
    text = flowed(read_lf(WIN_ES))
    # «Quoted» names.
    quoted = set(re.findall(r"«([^»]+)»", text))
    assert len(quoted) > 20
    assert sorted(quoted - names - NOT_APP_NAMES_ES) == []
    assert sorted(NOT_APP_NAMES_ES - quoted) == []
    # Names used without quotes.
    assert [n for n in UNQUOTED_APP_NAMES_ES if n not in text or n not in names] == []
    # Tab names: each "N · " starts one of the four tabs.
    tabs = app["tabs"]
    starts = [m.start() for m in re.finditer(r"\d · ", text)]
    assert len(starts) > 4
    assert [text[i:i + 40] for i in starts if not any(text.startswith(t, i) for t in tabs)] == []
    assert tabs[1].split(" · ")[1] + " → " + app["lot"] in text
    # Menu paths: "Menu → Item", each item on that menu in the Windows shell.
    paths = 0
    for block in messages_doc()["menu_layout"]["windows"]:
        menu = menus[block["menu"]]
        items = [menus[i] for i in block["items"] if i != "-"]
        for m in re.finditer(re.escape(menu) + " → ", text):
            paths += 1
            assert any(text.startswith(item, m.end()) for item in items), text[m.start():m.end() + 40]
    assert paths >= 3
