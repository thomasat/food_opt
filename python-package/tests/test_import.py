import egbo


def test_version():
    assert egbo.__version__ == "0.1.0"


def test_import_hides_torch_jit_deprecation():
    """GPyTorch's libraries call torch.jit.script at import; PyTorch's notice
    about it reads as an error to someone running setup."""
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, "-W", "error::FutureWarning", "-c", "import egbo"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]
