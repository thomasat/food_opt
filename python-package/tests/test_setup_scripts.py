"""One pasted command sets up Food Optimizer in Claude Desktop.

The download page gives one command per computer. Each fetches a small
script from GitHub that installs uv if needed, then runs egbo-mcp --setup
with the same Python and download as the rest of the package."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from egbo._claude_setup import PYTHON, SOURCE

PACKAGE = Path(__file__).resolve().parents[1]
MAC = PACKAGE / "setup" / "mac.sh"
WINDOWS = PACKAGE / "setup" / "windows.ps1"
ROOT_README = PACKAGE.parent / "README.md"
RAW = "https://raw.githubusercontent.com/thomasat/food_opt/main/"


def test_scripts_use_the_same_python_and_download():
    mac, win = MAC.read_text(), WINDOWS.read_text()
    assert SOURCE in mac and "--python 3.13 " in mac
    assert SOURCE in win and f"--python {PYTHON['win32']} " in win
    for text in (mac, win):
        assert "egbo-mcp --setup" in text
        assert text.isascii(), "PowerShell 5 misreads non-ASCII text"


def test_download_page_gives_one_command_per_computer():
    text = ROOT_README.read_text()
    urls = re.findall(re.escape(RAW) + r"(\S+?)[\s\"]", text)
    assert sorted(urls) == ["python-package/setup/mac.sh",
                            "python-package/setup/windows.ps1"]
    for path in urls:
        assert (PACKAGE.parent / path).is_file()


def fake_bin(tmp_path, name, body):
    path = tmp_path / "bin" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


NO_CLAUDE = "Install Claude Desktop and open it once"


def run_mac(tmp_path, arm64="1", system="Darwin", claude=True):
    if claude:  # Claude Desktop makes this folder when it first opens
        (tmp_path / "home/Library/Application Support/Claude").mkdir(
            parents=True)
    fake_bin(tmp_path, "uname", f'echo {system}\n')
    fake_bin(tmp_path, "sysctl", f'echo {arm64}\n')
    env = {"HOME": str(tmp_path / "home"),
           "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"}
    return subprocess.run(["/bin/sh", str(MAC)], env=env, text=True,
                          capture_output=True)


mac_only = pytest.mark.skipif(sys.platform == "win32", reason="sh script")


@mac_only
def test_mac_runs_setup_with_installed_uvx(tmp_path):
    """PyTorch's deprecation notices would read as errors: setup hides them."""
    args = tmp_path / "args"
    fake_bin(tmp_path, "uvx",
             f'printf "%s\\n" "$PYTHONWARNINGS" "$@" > {args}\n')
    result = run_mac(tmp_path)
    assert result.returncode == 0, result.stderr
    assert args.read_text().splitlines() == [
        "ignore", "--python", "3.13", "--from", SOURCE, "egbo-mcp", "--setup"]


@mac_only
def test_mac_installs_uv_when_missing(tmp_path):
    """uv's installer puts uvx in ~/.local/bin; the script uses it there."""
    args = tmp_path / "args"
    fake_uvx = fake_bin(tmp_path, "real-uvx",
                        f'printf "%s\\n" "$@" > {args}\n')
    fake_bin(tmp_path, "curl",
             'echo \'mkdir -p "$HOME/.local/bin"; '
             f'cp {fake_uvx} "$HOME/.local/bin/uvx"\'\n')
    result = run_mac(tmp_path)
    assert result.returncode == 0, result.stderr
    assert args.read_text().splitlines()[-1] == "--setup"


@mac_only
def test_mac_says_when_uv_did_not_install(tmp_path):
    fake_bin(tmp_path, "curl", "exit 6\n")
    result = run_mac(tmp_path)
    assert result.returncode == 1
    assert "internet connection" in result.stderr


@mac_only
@pytest.mark.parametrize("arm64,system", [("0", "Darwin"), ("", "Linux")])
def test_mac_refuses_intel_and_other_systems(tmp_path, arm64, system):
    """PyTorch has no wheels for Intel Macs: say so before a 1.5 GB download."""
    fake_bin(tmp_path, "uvx", "exit 0\n")
    result = run_mac(tmp_path, arm64, system)
    assert result.returncode == 1
    assert "M1 or newer" in result.stderr


@mac_only
def test_mac_asks_for_claude_before_downloading(tmp_path):
    """The download takes minutes: check for Claude Desktop first."""
    args = tmp_path / "args"
    fake_bin(tmp_path, "uvx", f'echo ran > {args}\n')
    result = run_mac(tmp_path, claude=False)
    assert result.returncode == 1
    assert NO_CLAUDE in result.stderr
    assert not args.exists()


windows_only = pytest.mark.skipif(sys.platform != "win32",
                                  reason="PowerShell script")


def run_windows(tmp_path, claude=True):
    args = tmp_path / "args.txt"
    (tmp_path / "uvx.cmd").write_text(
        f"@echo %PYTHONWARNINGS% %* > \"{args}\"\r\n")
    local, roaming = tmp_path / "local", tmp_path / "roaming"
    roaming.mkdir()
    (local / "Claude-Data" / "claude_x").mkdir(parents=True)
    if claude:  # Claude Desktop writes this file when it first opens
        (local / "Claude-Data" / "claude_x" /
         "claude_desktop_config.json").write_text("{}")
    env = dict(os.environ, PATH=f"{tmp_path};{os.environ['PATH']}",
               LOCALAPPDATA=str(local), APPDATA=str(roaming))
    env.pop("EGBO_SOURCE", None)
    result = subprocess.run(
        [shutil.which("powershell"), "-NoProfile", "-ExecutionPolicy",
         "Bypass", "-Command",
         f"Get-Content -Raw '{WINDOWS}' | Invoke-Expression"],
        env=env, text=True, capture_output=True)
    return result, args


@windows_only
def test_windows_asks_for_claude_before_downloading(tmp_path):
    result, args = run_windows(tmp_path, claude=False)
    assert NO_CLAUDE in result.stdout
    assert not args.exists()


@windows_only
def test_windows_runs_setup_with_installed_uvx(tmp_path):
    result, args = run_windows(tmp_path)
    assert result.returncode == 0, result.stderr
    line = args.read_text()
    assert line.startswith("ignore ")
    assert f"--python {PYTHON['win32']} --from" in line
    assert "egbo-mcp --setup" in line
