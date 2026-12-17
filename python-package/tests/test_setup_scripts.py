"""The download page's setup commands for Claude Desktop.

Mac: one command fetches a small script that installs uv if needed, then
runs egbo-mcp --setup. Windows: uv comes from winget, then the uvx line runs
egbo-mcp --setup directly. Microsoft Defender flags PowerShell commands that
download a script and run it (irm ... | iex), so Windows has none."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from egbo._claude_setup import PYTHON, SOURCE

PACKAGE = Path(__file__).resolve().parents[1]
MAC = PACKAGE / "setup" / "mac.sh"
ROOT_README = PACKAGE.parent / "README.md"
RAW = "https://raw.githubusercontent.com/thomasat/food_opt/main/"


def test_mac_script_uses_the_same_python_and_download():
    mac = MAC.read_text()
    assert SOURCE in mac and "--python 3.13 " in mac
    assert "egbo-mcp --setup" in mac


def test_download_page_mac_command_fetches_the_script():
    urls = re.findall(re.escape(RAW) + r"(\S+?)[\s\"]", ROOT_README.read_text())
    assert urls == ["python-package/setup/mac.sh"]
    assert (PACKAGE.parent / urls[0]).is_file()


WINGET = ("winget install --id astral-sh.uv -e --accept-source-agreements "
          "--accept-package-agreements")


@pytest.mark.parametrize("readme", [ROOT_README, PACKAGE / "README.md"],
                         ids=["app", "egbo"])
def test_windows_setup_runs_no_downloaded_script(readme):
    text = readme.read_text()
    assert WINGET in text
    setup = [ln.strip() for ln in text.splitlines()
             if ln.strip().startswith("uvx --python")]
    assert setup == [f'uvx --python {PYTHON["win32"]} --from "{SOURCE}" '
                     "egbo-mcp --setup"]
    assert "| iex" not in text and "ExecutionPolicy" not in text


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

