"""Save and load: the Optimizer's state as plain JSON."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from dataclasses import asdict

from egbo._limits import PropertyLimit, QuantityLimit
from egbo._score import Objective
from egbo._space import Variable, remembered_range

FORMAT = "egbo"
FORMAT_VERSION = 2      # the newest this egbo reads; see _version
_KEYS = ("sobol_seed", "robust", "bo_config", "n_init", "variables",
         "objectives", "quantity_limits", "property_limits", "properties",
         "formulation_total", "next_formulation_no", "recipes", "results",
         "scores", "formulation_ids", "open_rows", "retired")


def _version(opt) -> int:
    """2 only for a project that uses what egbo 0.1.0 cannot read."""
    late = any(obj.name not in row for obj in opt.objectives
               for row in opt.results)
    return 2 if late or any(v.calculation for v in opt.variables) else 1


def _variable(var) -> dict:
    out = asdict(var)
    if out["calculation"] is None:
        del out["calculation"]
    return out


def to_dict(opt) -> dict:
    return {
        "format": FORMAT,
        "format_version": _version(opt),
        "sobol_seed": int(opt.sobol_seed),
        "robust": bool(opt.robust),
        "bo_config": copy.deepcopy(opt.bo_config),
        "n_init": int(opt.n_init),
        "variables": [_variable(v) for v in opt.variables],
        "objectives": [asdict(o) for o in opt.objectives],
        "quantity_limits": [asdict(q) for q in opt.quantity_limits],
        "property_limits": [asdict(p) for p in opt.property_limits],
        "properties": copy.deepcopy(opt.properties),
        "formulation_total": opt.formulation_total,
        "next_formulation_no": int(opt.next_formulation_no),
        "recipes": copy.deepcopy(opt.recipes),
        "results": copy.deepcopy(opt.results),
        "scores": list(opt.scores),
        "formulation_ids": list(opt.formulation_ids),
        "open_rows": copy.deepcopy(opt.open_rows),
        "retired": copy.deepcopy(opt.retired),
    }


def from_dict(cls, d: dict):
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ValueError("This is not an egbo file")
    version = d.get("format_version")
    if (not isinstance(version, int) or isinstance(version, bool)
            or version < 1 or version > FORMAT_VERSION):
        raise ValueError(f"This egbo file is version {version!r}; this egbo "
                         f"reads versions 1 to {FORMAT_VERSION}")
    for key in _KEYS:
        if key not in d:
            raise ValueError(f"egbo file is missing '{key}'")
    opt = cls(seed=d["sobol_seed"], robust=d["robust"],
              bo_config=copy.deepcopy(d["bo_config"]), n_init=d["n_init"])
    opt.variables = [Variable(**v) for v in d["variables"]]
    for var in opt.variables:
        # As food_bo.py's load: a remembered range is kept only on a fixed
        # variable, and only while it is a usable range.
        if var.search_range is not None and (
                not var.fixed or remembered_range(var) is None):
            var.search_range = None
        elif var.search_range is not None:
            var.search_range = list(remembered_range(var))
    opt.objectives = [Objective(**o) for o in d["objectives"]]
    opt.quantity_limits = [QuantityLimit(**q) for q in d["quantity_limits"]]
    opt.property_limits = [PropertyLimit(**p) for p in d["property_limits"]]
    opt.properties = copy.deepcopy(d["properties"])
    opt.formulation_total = d["formulation_total"]
    opt.next_formulation_no = int(d["next_formulation_no"])
    opt.recipes = copy.deepcopy(d["recipes"])
    opt.results = copy.deepcopy(d["results"])
    opt.scores = [float(s) for s in d["scores"]]
    opt.formulation_ids = [int(i) for i in d["formulation_ids"]]
    opt.open_rows = copy.deepcopy(d["open_rows"])
    opt.retired = copy.deepcopy(d["retired"])
    return opt


def _replace(temp, path, tries: int = 10) -> None:
    """os.replace, retried while another program briefly holds the file (on
    Windows, antivirus or OneDrive)."""
    for attempt in range(tries):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.1)


def save(opt, path) -> None:
    """Write beside the target, then replace it: a failed save leaves the
    old file whole."""
    path = os.fspath(path)
    fd, temp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                                prefix=".egbo-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(to_dict(opt), fh, indent=2, allow_nan=False)
        _replace(temp, path)
    except BaseException:
        if os.path.exists(temp):
            os.remove(temp)
        raise


def load(cls, path):
    with open(path, encoding="utf-8") as fh:
        return from_dict(cls, json.load(fh))
