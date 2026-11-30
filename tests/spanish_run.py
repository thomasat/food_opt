"""Run code in a fresh Python with the app in Spanish.

The language is fixed once per run, before anything imports `wording`, so a
Spanish check cannot share the test process (which stays English): it runs
in its own interpreter with FOODOPT_LANGUAGE=es.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run_in_spanish(code: str) -> dict:
    """Run `code` with FOODOPT_LANGUAGE=es and the repo on sys.path. The code
    must `print(json.dumps(result))` as its last line; returns that dict."""
    env = dict(os.environ, FOODOPT_LANGUAGE="es", PYTHONIOENCODING="utf-8")
    env.pop("FOODOPT_RECORD_WORDING_CALLS", None)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p)
    # The code goes on stdin, not "-c": Windows caps a command line at
    # 32,767 characters, and the recorded wording calls alone are longer.
    done = subprocess.run([sys.executable, "-"], input=code, cwd=REPO, env=env,
                          capture_output=True, encoding="utf-8", errors="replace",
                          timeout=600)
    if done.returncode != 0:
        raise AssertionError(f"Spanish run failed ({done.returncode}):\n{done.stderr}")
    lines = done.stdout.strip().splitlines()
    if not lines:
        raise AssertionError(f"Spanish run printed nothing:\n{done.stderr}")
    return json.loads(lines[-1])
