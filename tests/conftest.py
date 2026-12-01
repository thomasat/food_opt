"""Test-wide fixtures: the pilot projects."""
import importlib.util
import os
import shutil

import pytest


R5 = "Yogurt pilot - Round 5"

# FOODOPT_RECORD_WORDING_CALLS=1: record the arguments every wording function
# gets during this run into tests/fixtures/wording_calls.json (spanish_calls).
RECORD_WORDING_CALLS = os.environ.get("FOODOPT_RECORD_WORDING_CALLS") == "1"
if RECORD_WORDING_CALLS:
    from tests import spanish_calls
    spanish_calls.start_recording()


def pytest_sessionfinish(session, exitstatus):
    if RECORD_WORDING_CALLS:
        spanish_calls.write_recording()


@pytest.fixture(scope="session")
def pilot_dir(tmp_path_factory):
    """The shipped yogurt samples as the .pkl projects the app opens; Round 5
    is built from the same builder."""
    import sample_projects as sp
    d = tmp_path_factory.mktemp("pilot")
    for n in (sp.ROUND6, sp.ALL10):
        shutil.copy(sp.SAMPLE_DIR / f"{n}.json", d / f"{n}.pkl")
    spec = importlib.util.spec_from_file_location("yogurt_build", sp.SAMPLE_DIR / "build.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    b.build(R5, scored=5, out_dir=str(d))
    return d
