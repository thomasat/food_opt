"""The mathematics behind a suggestion: PyTorch's when it is installed, the
NumPy/SciPy version when it is not (a browser). Both offer the same names and
take and return NumPy arrays; a constraint is (columns, coefficients, bound)
over the [0, 1] search frame.

`EGBO_ENGINE=light` or `torch` chooses one."""
from __future__ import annotations

import os

_ASKED = os.environ.get("EGBO_ENGINE", "").strip().lower()
if _ASKED not in ("", "torch", "light"):
    raise ValueError(f"EGBO_ENGINE is {_ASKED!r}; use 'torch' or 'light'")

if _ASKED != "light":
    try:
        from egbo import _engine_torch as _chosen
    except ModuleNotFoundError as exc:
        # A part of one missing, such as torch._C, is a damaged install.
        if _ASKED == "torch" or exc.name not in ("torch", "botorch", "gpytorch"):
            raise
        from egbo import _model_light as _chosen
else:
    from egbo import _model_light as _chosen

NAME = _chosen.NAME              # "torch" or "light"
ERRORS = _chosen.ERRORS          # what `suggest` raises when it finds nothing
INFEASIBLE = _chosen.INFEASIBLE  # what `inside` raises when nothing is inside
suggest = _chosen.suggest
predict = _chosen.predict
sobol = _chosen.sobol
inside = _chosen.inside
