"""egbo-mcp --setup: add Food Optimizer to Claude Desktop's settings file."""
import json

import pytest

from egbo import _claude_setup as setup


def entry():
    return setup.server_entry("darwin", "/Users/me/.local/bin/uvx")


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_entry_on_mac():
    e = setup.server_entry("darwin", "/Users/me/.local/bin/uvx")
    assert e == {"command": "/Users/me/.local/bin/uvx",
                 "args": ["--python", "3.13", "--from", setup.SOURCE,
                          "egbo-mcp"]}


def test_entry_on_windows_uses_x64_python():
    e = setup.server_entry("win32", r"C:\Users\me\.local\bin\uvx.exe")
    assert e["args"][:2] == ["--python", "cpython-3.13-windows-x86_64-none"]


def test_source_is_the_zip_so_no_git_needed():
    assert setup.SOURCE.startswith("egbo[mcp] @ https://github.com/")
    assert ".zip#subdirectory=python-package" in setup.SOURCE


def test_connect_keeps_claudes_own_settings(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    write(cfg, {"preferences": {"a": 1},
                "mcpServers": {"other": {"command": "x"}}})
    setup.connect(cfg, entry())
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["preferences"] == {"a": 1}
    assert data["mcpServers"]["other"] == {"command": "x"}
    assert data["mcpServers"]["food-optimizer"] == entry()


def test_connect_creates_mcp_servers(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    write(cfg, {"preferences": {}})
    setup.connect(cfg, entry())
    assert "food-optimizer" in json.loads(cfg.read_text())["mcpServers"]


def test_connect_creates_a_missing_file(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    setup.connect(cfg, entry())
    assert json.loads(cfg.read_text())["mcpServers"]["food-optimizer"]


def test_connect_replaces_an_older_egbo_entry(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    write(cfg, {"mcpServers": {
        "egbo": {"command": "uvx", "args": ["--from", "x", "egbo-mcp"]},
        "egbo-notes": {"command": "notes"}}})
    setup.connect(cfg, entry())
    servers = json.loads(cfg.read_text())["mcpServers"]
    assert set(servers) == {"food-optimizer", "egbo-notes"}


def test_connect_backs_up_the_original(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    original = '{"preferences": {"a": 1}}'
    cfg.write_text(original, encoding="utf-8")
    setup.connect(cfg, entry())
    backup = tmp_path / "claude_desktop_config.before-food-optimizer.json"
    assert backup.read_text(encoding="utf-8") == original


def test_connect_refuses_a_broken_file(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    cfg.write_text("{not json", encoding="utf-8")
    with pytest.raises(setup.SetupError, match="isn't valid"):
        setup.connect(cfg, entry())
    assert cfg.read_text(encoding="utf-8") == "{not json"


def test_mac_config_path(tmp_path):
    (tmp_path / "Library" / "Application Support" / "Claude").mkdir(parents=True)
    path = setup.config_path("darwin", home=tmp_path, env={})
    assert path == (tmp_path / "Library" / "Application Support" / "Claude"
                    / "claude_desktop_config.json")


def test_windows_config_path_prefers_the_newest_file(tmp_path):
    local, roaming = tmp_path / "Local", tmp_path / "Roaming"
    old = roaming / "Claude" / "claude_desktop_config.json"
    new = local / "Claude-Data" / "Claude_abc" / "claude_desktop_config.json"
    for p, t in [(old, 1000), (new, 2000)]:
        p.parent.mkdir(parents=True)
        p.write_text("{}")
        import os
        os.utime(p, (t, t))
    env = {"LOCALAPPDATA": str(local), "APPDATA": str(roaming)}
    assert setup.config_path("win32", home=tmp_path, env=env) == new


def test_windows_config_path_store_package(tmp_path):
    local = tmp_path / "Local"
    p = (local / "Packages" / "Claude_abc" / "LocalCache" / "Roaming"
         / "Claude" / "claude_desktop_config.json")
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    env = {"LOCALAPPDATA": str(local), "APPDATA": str(tmp_path / "R")}
    assert setup.config_path("win32", home=tmp_path, env=env) == p


def test_no_claude_desktop_found(tmp_path):
    env = {"LOCALAPPDATA": str(tmp_path / "L"), "APPDATA": str(tmp_path / "R")}
    with pytest.raises(setup.SetupError, match="Install Claude Desktop"):
        setup.config_path("win32", home=tmp_path, env=env)
    with pytest.raises(setup.SetupError, match="Install Claude Desktop"):
        setup.config_path("darwin", home=tmp_path, env={})


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    """Run `egbo-mcp --setup` against a settings file in tmp_path."""
    pytest.importorskip("mcp")
    from egbo import mcp_server
    cfg = tmp_path / "claude_desktop_config.json"
    write(cfg, {"preferences": {}})
    monkeypatch.setattr(mcp_server, "_check", lambda: print("egbo is ready"))
    monkeypatch.setattr(setup, "config_path", lambda *a, **k: cfg)
    monkeypatch.setattr(setup, "find_uvx", lambda *a: "/u/uvx")
    monkeypatch.setattr("sys.platform", "darwin")
    return mcp_server, cfg


def test_setup_command_connects_claude(setup_run, capsys):
    mcp_server, cfg = setup_run
    mcp_server.main(["--setup"])
    servers = json.loads(cfg.read_text())["mcpServers"]
    assert servers["food-optimizer"]["command"] == "/u/uvx"
    out = capsys.readouterr().out
    assert "egbo is ready" in out
    assert "Added Food Optimizer to Claude Desktop" in out
    assert "Quit Claude" in out


def test_setup_command_source_option(setup_run):
    mcp_server, cfg = setup_run
    mcp_server.main(["--setup", "--source", "egbo[mcp] @ file:///x"])
    args = json.loads(cfg.read_text())["mcpServers"]["food-optimizer"]["args"]
    assert "egbo[mcp] @ file:///x" in args


def test_setup_command_explains_and_exits_1(setup_run, monkeypatch, capsys):
    mcp_server, _ = setup_run

    def missing(*a, **k):
        raise setup.SetupError(setup.NO_CLAUDE)
    monkeypatch.setattr(setup, "config_path", missing)
    with pytest.raises(SystemExit) as e:
        mcp_server.main(["--setup"])
    assert e.value.code == 1
    assert "Install Claude Desktop" in capsys.readouterr().err


def test_connect_reads_a_file_saved_with_a_bom(tmp_path):
    """Notepad and PowerShell can save UTF-8 with a byte-order mark."""
    cfg = tmp_path / "claude_desktop_config.json"
    cfg.write_text('{"preferences": {"a": 1}}', encoding="utf-8-sig")
    setup.connect(cfg, entry())
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["preferences"] == {"a": 1}
    assert "food-optimizer" in data["mcpServers"]


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_setup_messages_print_on_an_old_windows_console(
        setup_run, monkeypatch, capsys, platform):
    """PowerShell output that is piped or redirected is cp1252, not UTF-8."""
    mcp_server, _ = setup_run
    monkeypatch.setattr("sys.platform", platform)
    mcp_server.main(["--setup"])
    capsys.readouterr().out.encode("cp1252")


def test_broken_file_message_prints_on_an_old_windows_console(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    cfg.write_text("{not json", encoding="utf-8")
    with pytest.raises(setup.SetupError) as e:
        setup.connect(cfg, entry())
    str(e.value).encode("cp1252")


@pytest.mark.parametrize("platform,words", [
    ("win32", "Quit Claude (Menu > File > Exit)"),
    ("darwin", "Quit Claude (Claude > Quit Claude)")])
def test_setup_says_how_to_quit_claude(setup_run, monkeypatch, capsys,
                                       platform, words):
    mcp_server, _ = setup_run
    monkeypatch.setattr("sys.platform", platform)
    mcp_server.main(["--setup"])
    assert words in capsys.readouterr().out


def test_setup_hides_python_warnings(setup_run, monkeypatch):
    """PyTorch's deprecation notices look like errors to someone who just
    pasted one command."""
    import warnings
    mcp_server, cfg = setup_run
    monkeypatch.setattr(mcp_server, "_check", lambda: warnings.warn(
        "torch.jit.script is deprecated", FutureWarning))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        mcp_server.main(["--setup"])
    assert seen == []
    assert "food-optimizer" in json.loads(cfg.read_text())["mcpServers"]
