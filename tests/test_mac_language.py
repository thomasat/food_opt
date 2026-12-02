"""The Mac shell's language, read from its sources: where the choice comes
from, that every screen literal goes through t() (so Spanish comes from the
bundled messages.json), the language menu, the switch request and the
relaunch, and what the bundle carries for it."""
import plistlib
import re

from tests.mac_sources import (
    SWIFT, normalize, swift_menu_items, swift_scope, swift_screen_literals, swift_t_calls)
from tests.shared_texts import REPO, entries, read_lf, text_for
from tests.test_messages import MAC_ONLY_SWIFT


def _swift():
    return read_lf(SWIFT)


def _wire_lines():
    """The launcher's English lines (and their prefixes) the window matches
    a status line against: protocol, never shown as they are in Spanish."""
    return {e["text"]["mac"] for e in entries() if e["id"].startswith("launcher.status.")}


def test_swift_reads_language_file_and_system():
    saved = swift_scope("var savedLanguage: String?")
    assert 'supportDir.appendingPathComponent("language")' in saved
    assert "trimmingCharacters" in saved and '["en", "es"]' in saved
    scope = swift_scope("var language: String")
    assert "systemLanguages" in scope
    assert 'hasPrefix("es")' in scope
    # The file wins, then a per-app language the user chose in System
    # Settings, then the system language; English is the default (R13).
    assert (scope.index("savedLanguage") < scope.index("userAppLanguages")
            < scope.index("systemLanguages"))
    assert scope.rstrip().endswith('return "en"')


def test_the_system_language_is_read_from_the_global_domain():
    """Never Locale.preferredLanguages: it reads back this app's own
    AppleLanguages, which a Spanish run sets to es-ES, so a system changed
    back to English would still start the app in Spanish."""
    scope = swift_scope("var systemLanguages: [String]")
    assert "lazy var systemLanguages" in scope
    assert ('CFPreferencesCopyValue("AppleLanguages" as CFString, kCFPreferencesAnyApplication,'
            in scope)
    assert "kCFPreferencesCurrentUser, kCFPreferencesAnyHost" in scope
    # A -AppleLanguages launch argument still chooses (testing).
    assert "volatileDomain(forName: UserDefaults.argumentDomain)" in scope
    code = [line for line in _swift().split("\n") if not line.strip().startswith("//")]
    assert not [line for line in code if "Locale.preferredLanguages" in line]


def test_only_spanish_overrides_the_apps_macos_language():
    """Spanish sets this app's AppleLanguages to es-ES, with a key saying the
    app wrote it; English removes both and never sets en-US, so an English
    user's web view follows the system exactly as before."""
    scope = swift_scope("func setSpanishOverride(")
    assert 'UserDefaults.standard.set(["es-ES"], forKey: "AppleLanguages")' in scope
    assert "UserDefaults.standard.set(true, forKey: ourOverrideKey)" in scope
    assert 'UserDefaults.standard.removeObject(forKey: "AppleLanguages")' in scope
    assert "UserDefaults.standard.removeObject(forKey: ourOverrideKey)" in scope
    assert 'let ourOverrideKey = "FoodOptimizerSetAppleLanguages"' in _swift()
    assert "en-US" not in _swift()
    assert "setSpanishOverride(lang == \"es\")" in swift_scope("func switchLanguage(to")


def test_user_set_per_app_spanish_is_kept():
    """R13: a per-app language the user chose in System Settings (the same
    app-domain AppleLanguages key, without our key) is theirs: it chooses
    the run's language when no language file exists, and nothing here ever
    removes or replaces it — es-MX stays es-MX."""
    ours = swift_scope("var overrideIsOurs: Bool")
    assert "ourOverrideKey] as? Bool == true" in ours
    assert 'appLanguagesOverride == ["es-ES"]' in ours
    user = swift_scope("var userAppLanguages: [String]?")
    assert "!overrideIsOurs" in user
    language = swift_scope("var language: String")
    assert 'if let user = userAppLanguages' in language
    assert 'user.first?.lowercased().hasPrefix("es") == true ? "es" : "en"' in language
    # The one writer refuses while the key is the user's...
    write = swift_scope("func setSpanishOverride(")
    assert "guard userAppLanguages == nil else { return }" in write
    assert write.index("guard userAppLanguages == nil") < write.index("forKey: \"AppleLanguages\")")
    # ...and the start-up step leaves it alone.
    run = swift_scope("func applyRunLanguage()")
    assert "if userAppLanguages != nil { return }" in run


def test_our_own_override_is_removed_when_the_run_is_english():
    scope = swift_scope("func applyRunLanguage()")
    assert "savedLanguage" not in scope
    assert 'language == "en", overrideIsOurs' in scope
    assert "setSpanishOverride(false)" in scope
    # A Spanish run writes ours unless it is already there.
    assert 'language == "es", !overrideIsOurs' in scope
    assert "setSpanishOverride(true)" in scope
    # Our key left without our value (the user changed the setting) goes.
    assert "removeObject(forKey: ourOverrideKey)" in scope


def test_the_runs_language_sets_the_override_before_the_webview():
    """Spec §8: Spanish runs with the es-ES web view whether the choice came
    from the language file or from the system (a Mexican or US Spanish
    system writes "1.5"; the app's own text writes "1,5")."""
    # Only this app's own preference is read, never the argument domain.
    assert "persistentDomain(forName:" in swift_scope("var appDomain")
    assert "appDomain?[\"AppleLanguages\"]" in swift_scope("var appLanguagesOverride")
    launch = swift_scope("func applicationDidFinishLaunching")
    assert launch.index("applyRunLanguage()") < launch.index("WKWebView(")
    assert "applySavedLanguage" not in _swift()


def test_swift_screen_literals_go_through_t():
    """Every literal a person reads is t("<id>", "<English>"), the launcher's
    own English wire lines the window matches, or machinery."""
    in_t = {lit.strip() for _, lit in swift_t_calls()}
    left = swift_screen_literals() - in_t - MAC_ONLY_SWIFT - _wire_lines()
    assert left == set(), sorted(left)


def test_swift_t_ids_name_their_message():
    """t()'s id is the message whose Mac English text is its literal, so the
    Spanish it shows is the Spanish of that text."""
    by_id = {e["id"]: e for e in entries()}
    calls = swift_t_calls()
    assert len(calls) > 50
    for i, lit in calls:
        assert i in by_id, i
        assert normalize(text_for(by_id[i], "mac")) == normalize(lit), (i, lit)
        assert text_for(by_id[i], "mac", "es"), i


def test_t_reads_spanish_from_the_bundled_messages():
    scope = swift_scope("func t(_ id: String, _ english: String) -> String")
    assert 'language == "en"' in scope or 'language != "es"' in scope
    loader = _swift()
    assert 'Bundle.main.url(forResource: "messages", withExtension: "json")' in loader


def test_messages_json_in_bundle():
    golden = read_lf(REPO / "desktop" / "mac_bundle_files.txt").splitlines()
    assert "Resources/messages.json" in golden
    build = read_lf(REPO / "desktop" / "build_dmg.sh")
    assert 'cp "$DESKTOP_DIR/shared/messages.json" "$APP_DIR/Contents/Resources/messages.json"' \
        in build


def test_info_plist_localizations():
    with open(REPO / "desktop" / "Info.plist", "rb") as f:
        plist = plistlib.load(f)
    assert plist["CFBundleLocalizations"] == ["en", "es"]


def test_launcher_gets_the_language_and_the_busy_file():
    scope = swift_scope("func startLauncher()")
    assert "p.environment = launcherEnvironment()" in scope
    env = swift_scope("func launcherEnvironment()")
    assert 'env["FOODOPT_LANGUAGE"] = language' in env
    assert 'env["FOODOPT_BUSY_FILE"] = supportPath("busy")' in env
    # FOODOPT_OPEN_TAB arrives in this process's own environment (open --env)
    # and is inherited, so the environment starts from ours.
    assert "ProcessInfo.processInfo.environment" in env


def test_switch_requests_are_caught_in_both_webview_paths():
    nav = swift_scope("decidePolicyFor navigationAction: WKNavigationAction")
    assert "languageRequest(" in nav
    # Before the external-open path, and never loaded.
    assert nav.index("languageRequest(") < nav.index("NSWorkspace.shared.open")
    new_window = swift_scope("createWebViewWith configuration")
    assert "languageRequest(" in new_window
    assert new_window.index("languageRequest(") < new_window.index("NSWorkspace.shared.open")


def test_a_switch_request_is_a_loopback_url_with_a_language():
    scope = swift_scope("func languageRequest(")
    assert '"127.0.0.1"' in scope and '"localhost"' in scope
    # Plain http on the app's own server port only (ruling R10).
    assert 'url.scheme?.lowercased() == "http"' in scope and "https" not in scope
    assert "let port = readServerPort(), url.port.map(String.init) == port" in scope
    assert '"foodopt_language"' in scope and '"foodopt_tab"' in scope
    assert '["en", "es"]' in scope
    assert '["0", "1", "2", "3"]' in scope


def test_switching_writes_the_choice_and_relaunches():
    scope = swift_scope("func switchLanguage(to")
    assert "guard !isBusy" in scope
    order = ['appendingPathComponent("language")', "setSpanishOverride(",
             '"FOODOPT_OPEN_TAB=', "relaunch(Bundle.main.bundlePath, env: env)"]
    at = [scope.index(s) for s in order]
    assert at == sorted(at), order
    # The relaunch the copy to Applications already used: a detached helper
    # that waits for this process, then opens the app with the variables.
    relaunch = swift_scope("func relaunch(")
    for part in ("/bin/kill -0", "/usr/bin/open", '["--env", $0]', "NSApp.terminate(nil)"):
        assert part in relaunch, part
    assert "relaunch(dest)" in swift_scope("func offerMoveToApplications()")


def test_the_menu_switch_carries_the_tab():
    scope = swift_scope("@objc func chooseLanguage(")
    assert "evaluateJavaScript(currentTabScript)" in scope
    assert "foodopt_tab=" in swift_scope("let currentTabScript")


def test_a_busy_file_left_by_a_crash_never_blocks_switching():
    """Removed at every start, before launcher.sh runs (no round can be
    generating then), and ignored when the pid written in it is gone."""
    start = swift_scope("func startLauncher()")
    removal = 'FileManager.default.removeItem(atPath: supportPath("busy"))'
    assert removal in start
    assert start.index(removal) < start.index("try p.run()")
    busy = swift_scope("var isBusy: Bool")
    assert "kill(pid, 0) == 0" in busy


def test_the_busy_marker_blocks_the_switch_and_greys_the_menu():
    assert 'supportPath("busy")' in swift_scope("var isBusy: Bool")
    validate = swift_scope("func validateMenuItem(")
    assert "#selector(chooseLanguage" in validate and "isBusy" in validate


def test_language_menu_sits_at_the_bottom_of_view():
    menus = swift_scope("func buildMenus()")
    view = menus[menus.index('t("menu.view", "View")'):menus.index('t("menu.window", "Window")')]
    assert view.index("viewMenu.addItem(.separator())") < view.index(
        't("menu.view.language", "Language / Idioma")')
    for i, title in (("menu.view.language.en", "English"), ("menu.view.language.es", "Español")):
        assert f't("{i}", "{title}")' in view
    assert "#selector(chooseLanguage" in view
    assert ".state = " in view
    assert ("Language / Idioma", "") in swift_menu_items()


def test_launcher_lines_are_shown_in_the_language():
    """The launcher's English lines are matched and shown as their message
    in the language; the step phrase and grouped numbers too."""
    read = swift_scope("func readStatusFile()")
    assert "shownLauncherLine(text)" in read
    shown = swift_scope("func shownLauncherLine(")
    assert '"launcher.status.step"' in shown
    assert 'language == "en"' in shown
