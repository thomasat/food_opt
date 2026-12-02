"""The engine's numbers do not depend on the language (spec §16): the golden
cases, run with the app in Spanish, score and suggest exactly what their
recorded fixtures hold.

The cases are those of tests/test_complete_results_golden.py (scores, cold
and warm Generate under each acquisition, robust mode, an open Round with
one of the user's own formulations) and tests/test_ask_unchanged.py
(formulations scored without a measurement added later, one imported
without a value, one still waiting for results). They run in one Spanish
interpreter (tests.spanish_run) and are compared here with tests.golden.same:
bit-identical on the Mac, within 0.1 % on Windows. About 6 seconds."""
import pytest

from tests import test_ask_unchanged, test_complete_results_golden
from tests.golden import same
from tests.spanish_run import run_in_spanish

_GOLDEN_IN_SPANISH = r'''
import json, os, tempfile
import wording
from tests import test_ask_unchanged as ask, test_complete_results_golden as complete

here = os.getcwd()
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)   # the projects are written here
    out = {"language": wording.LANGUAGE,
           "complete": {kind: complete._run_case(kind) for kind in complete.KINDS},
           "ask": {case: ask.run(make()) for case, make in ask.CASES.items()}}
    os.chdir(here)
print(json.dumps(out, default=float))
'''


@pytest.fixture(scope="module")
def spanish():
    return run_in_spanish(_GOLDEN_IN_SPANISH)


def test_the_golden_run_is_in_spanish(spanish):
    assert spanish["language"] == "es"


@pytest.mark.parametrize("kind", test_complete_results_golden.KINDS)
def test_complete_results_golden_in_spanish(spanish, kind):
    same(spanish["complete"][kind], test_complete_results_golden._golden()[kind])


@pytest.mark.parametrize("case", sorted(test_ask_unchanged.CASES))
def test_ask_unchanged_in_spanish(spanish, case):
    same(spanish["ask"][case], test_ask_unchanged.fixture()[case])


def test_every_golden_case_ran(spanish):
    assert sorted(spanish["complete"]) == sorted(test_complete_results_golden.KINDS)
    assert sorted(spanish["ask"]) == sorted(test_ask_unchanged.CASES)
