"""egbo in a Python that has no PyTorch (a browser, inside Excel)."""

import os
import subprocess
import sys

NO_TORCH = """
import sys
class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "botorch", "gpytorch",
                                  "linear_operator"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, Refuse())
"""

ROUND = """
from egbo import Optimizer, _engine
opt = Optimizer(seed=3)
opt.add_ingredient("A", 0, 60)
opt.add_ingredient("B", 0, 50)
opt.add_ingredient("C", 0, 40)
opt.add_objective("Taste", 1)
opt.set_calculation("C", "Fill to total")
opt.set_formulation_total(100)
opt.add_quantity_constraint(["A", "B"], min_val=70)
rows = opt.ask(4)
assert len(rows) == 4
for row in rows:
    assert abs(sum(row.values()) - 100) < 1e-6 and row["A"] + row["B"] > 69.9
    opt.tell(row, {"Taste": 5})
again = Optimizer.from_dict(opt.to_dict())
assert again.ask(1) == opt.ask(1)
print(_engine.NAME, "torch" in sys.modules)
"""


def run(code, **env):
    result = subprocess.run([sys.executable, "-c", code], text=True,
                            capture_output=True, env={**os.environ, **env})
    assert result.returncode == 0, result.stderr[-1500:]
    return result.stdout.split()


def test_sets_up_and_opens_without_pytorch():
    assert run(NO_TORCH + ROUND) == ["light", "False"]


def test_the_light_version_on_request():
    assert run("import sys\n" + ROUND, EGBO_ENGINE="light") == ["light", "False"]


def test_pytorch_whenever_it_is_installed():
    assert run("import sys\n" + ROUND, EGBO_ENGINE="") == ["torch", "True"]


def test_an_engine_that_does_not_exist_is_refused():
    result = subprocess.run([sys.executable, "-c", "import egbo"], text=True,
                            capture_output=True,
                            env={**os.environ, "EGBO_ENGINE": "fast"})
    assert result.returncode != 0
    assert "EGBO_ENGINE" in result.stderr


def test_a_damaged_pytorch_is_an_error_not_the_light_version():
    code = NO_TORCH.replace('name=name)', 'name="torch._C")') + "import egbo"
    result = subprocess.run([sys.executable, "-c", code], text=True,
                            capture_output=True,
                            env={**os.environ, "EGBO_ENGINE": ""})
    assert result.returncode != 0 and "ModuleNotFoundError" in result.stderr
