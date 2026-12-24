"""Search space: a port of food_bo.py _encode / _decode / _search_bounds /
_get_bounds / _get_fixed_features / _settings_on_their_step (continuous
variables only)."""
from __future__ import annotations

import math
from dataclasses import dataclass

_FIXED_SPAN_FLOOR = 1e-9


@dataclass
class Variable:
    name: str
    low: float
    high: float
    kind: str = "ingredient"     # "ingredient" | "setting"
    step: float | None = None    # settings only
    # Value in rows recorded before the variable existed: 0 for an ingredient,
    # the baseline for a setting (None when no baseline was given).
    absent: float | None = None
    # The range a fixed variable was searched over before it was fixed
    # (food_bo.py _write_bounds): its column stays normalized on that range.
    search_range: list[float] | None = None
    # How an ingredient's amount is worked out from the others (_formulas.py),
    # as typed; None when it is searched. A calculated one has no column.
    calculation: str | None = None

    def __post_init__(self):
        # An ingredient missing from a recipe is at 0 (food_bo.py 7768).
        if self.kind == "ingredient" and self.absent is None:
            self.absent = 0.0

    @property
    def fixed(self) -> bool:
        return float(self.low) == float(self.high)


def write_bounds(var: Variable, low: float, high: float) -> None:
    """food_bo.py _write_bounds: set a variable's range, remembering the range
    it was searched over when this fixes it. Moving a fixed variable to
    another value keeps the memory; giving it a range again drops it."""
    low, high = float(low), float(high)
    if low == high:
        if float(var.low) < float(var.high):
            var.search_range = [float(var.low), float(var.high)]
    else:
        var.search_range = None
    var.low, var.high = low, high


def remembered_range(var: Variable) -> tuple[float, float] | None:
    """food_bo.py _remembered_range: the (low, high) a fixed variable was
    searched over, or None when it never varied or the value is unusable."""
    memory = var.search_range
    if not isinstance(memory, (list, tuple)) or len(memory) != 2:
        return None
    try:
        low, high = float(memory[0]), float(memory[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        return None
    return low, high


def encode(variables: list[Variable], recipe: dict) -> list[float]:
    return [float(recipe.get(v.name, 0.0 if v.absent is None else v.absent))
            for v in variables]


def decode(variables: list[Variable], vector) -> dict[str, float]:
    return {v.name: float(vector[i]) for i, v in enumerate(variables)}


def search_bounds(variables: list[Variable], recipes: list[dict],
                  model_rows: list[list[float]]) -> list[tuple[float, float]]:
    spans = []
    for col, var in enumerate(variables):
        lo, hi = float(var.low), float(var.high)
        if var.absent is not None and any(var.name not in r for r in recipes):
            lo, hi = min(lo, float(var.absent)), max(hi, float(var.absent))
        # A variable fixed after it varied is learned on the range it varied
        # over, widened to reach its fixed value, as in the app and web app.
        remembered = remembered_range(var) if var.fixed else None
        if remembered is not None:
            lo, hi = min(lo, remembered[0]), max(hi, remembered[1])
        if hi <= lo:
            seen = [float(row[col]) for row in model_rows if col < len(row)]
            lo, hi = min([lo] + seen), max([hi] + seen)
            if hi - lo <= _FIXED_SPAN_FLOOR * max(1.0, abs(lo)):
                hi = lo + 1.0
        spans.append((lo, hi))
    return spans


def bounds_tensor(spans):
    """The spans as a PyTorch tensor."""
    import torch
    return torch.tensor([[lo for lo, _ in spans], [hi for _, hi in spans]],
                        dtype=torch.double)


def fixed_features(variables: list[Variable], spans) -> dict[int, float]:
    fixed = {}
    for col, var in enumerate(variables):
        if var.fixed:
            lo, hi = spans[col]
            span = hi - lo
            z = 0.0 if span <= 0 else (float(var.low) - lo) / span
            fixed[col] = float(min(max(z, 0.0), 1.0))
    return fixed


def active_names(variables: list[Variable]) -> list[str]:
    return [v.name for v in variables if not v.fixed and not v.calculation]


def snap_settings(variables: list[Variable], recipe: dict) -> dict:
    out = dict(recipe)
    for var in variables:
        if var.kind != "setting":
            continue
        step = var.step
        value = out.get(var.name)
        if not step or value is None:
            continue
        snapped = round(float(value) / float(step)) * float(step)
        out[var.name] = min(max(snapped, float(var.low)), float(var.high))
    return out


def amount(var: Variable, recipe: dict) -> float:
    """`var` in `recipe`; a recipe made before it existed holds its absent
    value (an ingredient's baseline, or 0)."""
    return float(recipe.get(var.name, 0.0 if var.absent is None else var.absent))


def ingredient_total(variables: list[Variable], recipe: dict) -> float:
    return sum(amount(v, recipe) for v in variables if v.kind == "ingredient")
