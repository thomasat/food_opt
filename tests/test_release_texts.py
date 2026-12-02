"""The texts sent at a release (phase 6, revised 2026-10-25): the release
page (desktop/release_notes/<version>.md), the Windows download email
(desktop/windows/download_email.md) and the root README's Windows section.

Owner, 2026-10-25: the main thing sent is a download link. The page holds
the two download links, three "what is new" lines, one update line and
about five lines for IT teams; the email is the link, the three download
warnings (2026-11-24) and where to ask; the README's Windows section is
the link and one requirements line. Every claim left is read here from the
code or the test that backs it."""
import ast
import json
import pathlib
import re

from tests.shared_texts import flowed, read_lf
from tests.test_release_guards import PENDING, URL_BASE, release_assets

REPO = pathlib.Path(__file__).resolve().parent.parent
WINDOWS = REPO / "desktop" / "windows"
VERSION = (REPO / "desktop" / "VERSION").read_text(encoding="utf-8").strip()
NOTES = REPO / "desktop" / "release_notes" / f"{VERSION}.md"
EMAIL = WINDOWS / "download_email.md"
README = REPO / "README.md"
WIN_README = WINDOWS / "README.md"
CONTACT = "sohum.patnaik@fsi.org"
COMMENT = re.compile(r"<!--.*?-->", re.S)


def _visible(text):
    """What a reader sees: HTML comments (the PENDING markers) taken out."""
    return COMMENT.sub("", text)


def _lines(text):
    return [line.strip() for line in _visible(text).splitlines() if line.strip()]


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s]


def _section(text, heading):
    start = text.index(heading)
    end = text.find("\n## ", start + 1)
    return text[start:] if end < 0 else text[start:end]


# The three warnings an unsigned 0.9.0 download shows, in order: Edge's
# downloads panel, Edge's next box, SmartScreen. Every sent text carries
# these words. Recorded on WIN11-VM (Edge, Windows 11, unsigned installer)
# 2026-11-24; owner-approved. "…" is Edge's own More actions button.
WARNINGS_INTRO = "Windows warns about new apps it doesn't know yet. This is expected. To continue:"
WARNINGS = ("In Edge's download list: point at the file, click \u2026, then Keep.",
            "In the box that opens: click the arrow beside Delete, then Keep anyway.",
            'On the blue "Windows protected your PC" screen: click More info, then Run anyway.')
# The release page's markdown of the same steps, as on the draft release.
NOTES_WARNINGS = ("1. **In Edge's download list:** point at the file, click **\u2026**, then **Keep**.",
                  "2. **In the box that opens:** click the **arrow beside Delete**, then **Keep anyway**.",
                  '3. **On the blue "Windows protected your PC" screen:** click **More info**, '
                  "then **Run anyway**.")
# Until the build is signed, no sent text may promise a publisher.
SENT_TEXTS = (NOTES, EMAIL, README, WINDOWS / "start_here.txt",
              REPO / "desktop" / "shared" / "start_here.src.md",
              WINDOWS / "start_here_es.txt",
              REPO / "desktop" / "shared" / "start_here_es.src.md")
# The Spanish Start Here's counterparts of the same promises. It may say
# that Windows can show «Editor desconocido» (SmartScreen's own words).
NO_PUBLISHER_ES = (r"\b[Cc]omprueba (que )?el editor\b", r"\b[Vv]erifica (que )?el editor\b",
                   r"\bEditor:", r"\b[Ff]irmad[oa]\b")
REQUIREMENTS = "Needs 64-bit Windows 10 (22H2) or Windows 11 and 2 GB free."


def _numbered(labels):
    return [f"{label}. {step}" for label, step in zip(labels, WARNINGS)]


def _install_step_one():
    """The lines under Start Here's INSTALL step 1, up to step 2."""
    lines = read_lf(WINDOWS / "start_here.txt").splitlines()
    first = lines.index("1. Open the Food Optimizer installer you downloaded.") + 1
    last = next(i for i in range(first, len(lines)) if lines[i].startswith("2. "))
    return lines[first:last]


def _start_here_warnings():
    """Start Here's intro and its three steps, labels a./b./c. taken off;
    lines wrapped at 80 columns are joined."""
    text = " ".join(line.strip() for line in _install_step_one())
    m = re.fullmatch(r"(.*?) a\. (.*?) b\. (.*?) c\. (.*)", text)
    assert m, text
    return m.group(1), m.groups()[1:]


def _requirements():
    """The Windows README's copy-paste requirements line (its disk figure
    is size_gate.json's: tests/test_windows_docs.py)."""
    text = WIN_README.read_text(encoding="utf-8")
    block = text[text.index("## System requirements (copy-paste"):]
    return next(line for line in block.splitlines()[1:] if line.strip())


def _l2_constant(name):
    tree = ast.parse((WINDOWS / "tests" / "l2_support.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"no literal {name} in l2_support.py")


def _defines(ref):
    path, _, name = ref.partition("::")
    tree = ast.parse((REPO / path).read_text(encoding="utf-8"))
    return any(isinstance(n, ast.FunctionDef) and n.name == name for n in ast.walk(tree))


def _url(role):
    return f"{URL_BASE}/v{VERSION}/{release_assets(VERSION)[role]}"


# ---------- the release page ----------

# Under the Mac link (owner, 2026-10-25; reworded on the draft release
# 2026-11-24): how to install, then who can. The Mac launcher refuses
# anything else (arm64, macOS 13+; desktop/README.md's requirements block
# and Mac Start Here say the same).
MAC_NEEDS = ("Open it, then drag Food Optimizer into Applications. Needs a Mac with an "
             "M1 chip or newer and macOS 13 or later. The first opening needs internet.")


# Under the three warnings (owner, 0.9.0 page; kept for 0.10.0): the
# screenshot of the three steps, already uploaded to GitHub.
NOTES_SCREENSHOT = (
    '<a href="https://github.com/user-attachments/assets/2bd038b1-1154-4105-ae08-293d81a4dc8c">'
    '<img width="720" alt="Step 1: in Edge\'s download list, the … button and Keep. Step 2: the '
    'arrow beside Delete and Keep anyway. Step 3: Run anyway on the blue Windows protected your '
    'PC screen." src="https://github.com/user-attachments/assets/2bd038b1-1154-4105-ae08-293d81a4dc8c" /></a>')
SCREENSHOT_URL = "https://github.com/user-attachments/assets/2bd038b1-1154-4105-ae08-293d81a4dc8c"

# 0.10.0 (owner, 2026-12-01): what is new is Spanish, plus how to switch.
NEW_IN_0_10 = ["Food Optimizer is now in Spanish (Spain) as well as English, on Mac and Windows.",
               'In Spanish, numbers use a decimal comma. "1,5" and "1.5" are both accepted.']


def test_mac_requirement_line_is_what_the_mac_app_enforces():
    readme = flowed((REPO / "desktop" / "README.md").read_text(encoding="utf-8"))
    assert "Apple silicon" in readme and "macOS 13" in readme
    launcher = (REPO / "desktop" / "launcher.sh").read_text(encoding="utf-8")
    assert '"arm64"' in launcher and "-lt 13" in launcher
    mac_start_here = flowed(read_lf(REPO / "desktop" / "start_here.txt"))
    assert "Drag Food Optimizer into Applications." in mac_start_here
    assert "M1 chip or newer, macOS 13 Ventura or newer," in mac_start_here
    assert "internet for first-time setup" in mac_start_here

def test_start_here_warnings_are_the_owners_steps():
    """Under INSTALL step 1, indented to match it, lettered so they do not
    read as steps 1-3 again; step 2 follows."""
    assert _start_here_warnings() == (WARNINGS_INTRO, WARNINGS)
    lines = _install_step_one()
    labelled = [i for i, line in enumerate(lines) if re.match(r"   [abc]\. ", line)]
    assert [lines[i][3:5] for i in labelled] == ["a.", "b.", "c."], lines
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip())
        # The intro and the labels at step 1's text; a wrapped step under its own text.
        assert indent == (3 if i < labelled[0] or i in labelled else 6), line


def test_notes_warnings_are_the_same_steps_in_markdown():
    assert tuple(line[3:].replace("*", "") for line in NOTES_WARNINGS) == WARNINGS
    assert [line[:3] for line in NOTES_WARNINGS] == ["1. ", "2. ", "3. "]


def test_notes_are_the_owners_five_parts():
    """Two download links with the Windows warnings and their screenshot,
    what is new, the update line, how to switch to Spanish, the IT lines:
    nothing else (no sizes, no checksums, no Assets paragraph)."""
    text = _visible(NOTES.read_text(encoding="utf-8"))
    assert re.findall(r"^## (.+)$", text, re.M) == [f"What is new in {VERSION}",
                                                    "Switching to Spanish", "For IT teams"]
    head = text[:text.index("## What is new")]
    assert _lines(head) == [f"**[Download for Mac]({_url('dmg')})**", MAC_NEEDS,
                            f"**[Download for Windows]({_url('exe')})**",
                            WARNINGS_INTRO, *NOTES_WARNINGS, NOTES_SCREENSHOT]
    for gone in ("{{", "MB", "Assets", "Checksums", "SHA-256", "Source code", "IT sheet", "SBOM"):
        assert gone not in text, gone


def test_notes_say_what_changed_in_short_lines():
    section = _section(_visible(NOTES.read_text(encoding="utf-8")), "## What is new in")
    bullets = [line[2:] for line in section.splitlines() if line.startswith("- ")]
    assert 1 <= len(bullets) <= 4, bullets
    for bullet in bullets:
        for sentence in _sentences(bullet):
            assert len(sentence.split()) <= 15, sentence


def test_notes_have_one_update_line_for_both():
    section = _section(_visible(NOTES.read_text(encoding="utf-8")), "## What is new in")
    after = [line for line in section.splitlines() if line.strip() and not line.startswith(("- ", "## "))]
    assert after == ["**Updating?** Close Food Optimizer, then install the new version. Your projects are kept."]


def _it_lines():
    section = _section(NOTES.read_text(encoding="utf-8"), "## For IT teams")
    return [line[2:] for line in section.splitlines() if line.startswith("- ")]


def test_notes_have_six_it_lines():
    """Five, plus the unsigned line while Windows ships unsigned."""
    lines = _it_lines()
    assert len(lines) == 6, lines


# 0.9.0 ships unsigned (owner, 2026-11-16): IT allow-lists by hash, as the
# Windows README's "Allow-listing" says. Goes when signing comes.
IT_UNSIGNED = "Unsigned: allow-list it by file hash, not by publisher."


def test_it_unsigned_line_matches_the_readme():
    assert _it_lines()[4] == IT_UNSIGNED
    assert NOTES_WARNINGS[2] in NOTES.read_text(encoding="utf-8")
    text = " ".join(WIN_README.read_text(encoding="utf-8").split())
    allow = text[text.index("### Allow-listing"):text.index("## Test")]
    assert "allow it by hash or path, not by publisher" in allow


def test_notes_bullets_name_spanish_and_the_decimal_comma():
    section = _section(_visible(NOTES.read_text(encoding="utf-8")), "## What is new in")
    bullets = [line[2:] for line in section.splitlines() if line.startswith("- ")]
    assert bullets == NEW_IN_0_10


def test_notes_switching_names_the_apps_own_words():
    """The sidebar link and the menu item, as the app names them (English
    menus: the reader switching to Spanish is still in English)."""
    import wording
    data = json.loads((REPO / "desktop" / "shared" / "messages.json").read_text(encoding="utf-8"))
    messages = {m["id"]: m for m in data["messages"] + data["menus"]}
    section = _section(_visible(NOTES.read_text(encoding="utf-8")), "## Switching to Spanish")
    view = messages["menu.view"]["text"]["mac"]
    item = messages["menu.view.language"]["text"]["mac"]
    assert f"**{wording.LANGUAGE_LINK_TO_SPANISH}**" in section
    assert section.count(f"{view} › **{item}**") == 2
    for sentence in _sentences(re.sub(r"^#+ .*$", "", section, flags=re.M)):
        assert len(sentence.split()) <= 15, sentence


def test_it_exit_line_names_the_documented_codes():
    line = _it_lines()[1]
    assert line == "Exit 1: the app is open; retry. Exit 9: security software blocked a file."
    codes = _l2_constant("EXIT_CODES")
    assert 1 == codes["app_running"] and 9 == codes["prewarm_failed"]
    readme = WIN_README.read_text(encoding="utf-8")
    assert re.search(r"^\| `1` \|", readme, re.M) and re.search(r"^\| `9` \|", readme, re.M)


def test_it_install_line_is_the_documented_all_users_command():
    """The command is the Windows README's all-users one (whose switches are
    the Level 2 harness's SILENT plus /ALLUSERS), for this version's file."""
    line = _it_lines()[0]
    readme = WIN_README.read_text(encoding="utf-8")
    documented = re.search(r'^("FoodOptimizer-<ver>-Windows\.exe" [^\n]*/ALLUSERS)', readme, re.M).group(1)
    command = documented.replace("<ver>", VERSION)
    assert line.startswith("Silent install for all users (as SYSTEM or admin): ")
    assert line.endswith(f"`{command}`"), line
    assert command.endswith(" ".join(_l2_constant("SILENT")) + " /ALLUSERS")


def test_an_unsigned_release_promises_no_publisher():
    """0.9.0 ships unsigned (owner, 2026-11-16): SmartScreen shows "Unknown
    publisher", so no sent text names one or asks the reader to check it.
    The IT publisher line comes back with signing."""
    for path in SENT_TEXTS:
        text = path.read_text(encoding="utf-8")
        assert "Check the publisher" not in text, path
        assert "Publisher:" not in text, path
        assert "signed build" not in text, path
        for promise in NO_PUBLISHER_ES:
            assert not re.search(promise, text), (path, promise)
    assert "«Editor desconocido»" in read_lf(WINDOWS / "start_here_es.txt")


def test_it_sends_nothing_line_points_to_the_zero_traffic_test():
    """"Sends nothing" is Level 2's zero-traffic test: Food Optimizer's
    processes connect only to loopback during a full session; the release
    ritual runs Level 2 (tests/test_windows_docs.py::test_windows_release_half)."""
    assert _it_lines()[2] == ("Runs only on this PC and sends nothing. "
                              "FoodOptimizer.exe and its Python connect only to 127.0.0.1.")
    assert _defines("desktop/windows/tests/test_l2_40_traffic.py::test_our_processes_connect_only_to_loopback")
    assert _defines("desktop/windows/tests/test_l2_40_traffic.py::test_the_capture_sees_our_python")
    assert "test_our_processes_connect_only_to_loopback" in WIN_README.read_text(encoding="utf-8")


def test_it_requirements_line_is_the_readmes():
    assert _it_lines()[3] == REQUIREMENTS
    assert _it_lines()[3] + " Works offline." == _requirements()


def test_it_contact_is_get_helps_address():
    assert _it_lines()[5] == f"Contact: {CONTACT}"
    assert CONTACT in (REPO / "desktop" / "shared" / "messages.json").read_text(encoding="utf-8")


def test_notes_links_are_the_two_downloads():
    text = NOTES.read_text(encoding="utf-8").replace(NOTES_SCREENSHOT, "")
    urls = re.findall(r"https://\S+?(?=[)\s])", text)
    assert urls == [_url("dmg"), _url("exe")]
    assert NOTES_SCREENSHOT.count(SCREENSHOT_URL) == 2


# W1 recorded Edge's words (2026-11-16): no sent text waits on anything.
def test_notes_pending_markers():
    assert not PENDING.search(NOTES.read_text(encoding="utf-8"))


def test_start_here_pending_markers():
    src = REPO / "desktop" / "shared" / "start_here.src.md"
    assert not PENDING.search(src.read_text(encoding="utf-8"))


def test_notes_sentences_are_short():
    """Copy rules for the food-scientist parts: short sentences. The IT
    lines may be technical (the command is one long token)."""
    text = _visible(NOTES.read_text(encoding="utf-8"))
    text = text[:text.index("## For IT teams")].replace(NOTES_SCREENSHOT, "")
    text = re.sub(r"\*\*\[[^\]]+\]\([^)]+\)\*\*", "", text)
    for sentence in _sentences(re.sub(r"^#+ .*$|^- ", "", text, flags=re.M)):
        assert len(sentence.split()) <= 15, sentence


# ---------- the download email ----------

def test_email_is_six_lines():
    """The direct .exe link, the three warnings (Start Here's steps) under
    their intro line, and where to ask: no size, install steps, subject or
    attachment lines."""
    lines = _lines(EMAIL.read_text(encoding="utf-8"))
    assert _start_here_warnings() == (WARNINGS_INTRO, WARNINGS)
    assert lines == [f"Food Optimizer for Windows: {_url('exe')}", WARNINGS_INTRO,
                     *_numbered("123"), f"Questions: {CONTACT}"]


def test_email_links_straight_to_the_exe():
    urls = re.findall(r"https?://\S+", EMAIL.read_text(encoding="utf-8"))
    assert urls == [_url("exe")]


def test_email_lines_follow_the_copy_rules():
    first, *_, last = _lines(EMAIL.read_text(encoding="utf-8"))
    for line in (first.split(": https://")[0], last):
        assert len(line.split()) <= 10, line


def test_email_pending_markers():
    """W1 recorded Edge's real download-warning words (2026-11-16)."""
    assert not PENDING.search(EMAIL.read_text(encoding="utf-8"))


# ---------- the root README ----------

def test_readme_windows_section_is_the_link_and_requirements():
    section = _section(README.read_text(encoding="utf-8"), "## Install on Windows")
    assert _lines(section) == ["## Install on Windows",
                               f"[**Download FoodOptimizer-{VERSION}-Windows.exe**]({_url('exe')})",
                               _requirements()]
    assert "PENDING(" not in section


def test_readme_holds_no_pending_marker():
    assert "PENDING(" not in README.read_text(encoding="utf-8")


# ---------- README and walkthrough wording ----------

def test_readme_names_the_real_restart_label():
    text = README.read_text(encoding="utf-8")
    assert "Start this example over" in text
    assert "sample over" not in text


def test_readme_numbers_tip_is_in_the_mac_section():
    text = README.read_text(encoding="utf-8")
    tip = "In Numbers, select the sheet tabs if workbook links do not open."
    assert text.count(tip) == 1
    mac = text[:text.index("## Install on Windows")]
    assert tip in mac


def test_walkthrough_has_no_numbered_step_references():
    text = (REPO / "desktop" / "shared" / "manual_walkthrough.md").read_text(encoding="utf-8")
    assert not re.search(r"step \d", text), re.findall(r".{20}step \d.{10}", text)
    assert 'in "A project of your own"' in text
