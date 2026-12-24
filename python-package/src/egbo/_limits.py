"""Limits and the formulation total: a port of food_bo.py
_get_botorch_constraints / _form_over_columns / _property_coeff /
_check_constraints / limit_slack / _project_onto_total / _share_to_total /
_snapped_if_it_still_fits / off_total / at_model_total (no pre-mixes).

`calc` is the project's _formulas.Calculated, None when no ingredient is
calculated: every limit is written through it over the searched variables."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from egbo._formulas import Form, searched
from egbo._space import Variable, amount, ingredient_total

FORMULATION_TOTAL_TOLERANCE = 0.005
MODEL_TOTAL_MARGIN = 0.01


@dataclass
class QuantityLimit:
    ingredients: list[str]
    min_val: float | None = None
    max_val: float | None = None
    source: str | None = None        # "formulation_total" for the total's band


@dataclass
class PropertyLimit:
    metric: str
    min_val: float | None = None
    max_val: float | None = None


Properties = dict[str, dict[str, float]]   # ingredient -> {metric: value per 100 g}


def limit_slack(value) -> float:
    return 1e-6 * (1.0 + abs(float(value)))


def _amount(value) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _has_value(properties, name, metric) -> bool:
    props = properties.get(name, {}) or {}
    wanted = str(metric).strip().lower()
    return any(str(key).strip().lower() == wanted for key in props)


def _property_value(properties, name, metric) -> float:
    props = properties.get(name, {}) or {}
    if metric in props:
        return float(props[metric])
    lowered = str(metric).strip().lower()
    for key, value in props.items():
        if str(key).strip().lower() == lowered:
            return float(value)
    return 0.0


def missing_property_values(variables: list[Variable], properties: Properties,
                            metric: str) -> list[str]:
    names, seen = [], set()
    for v in variables:
        if v.kind != "ingredient":
            continue
        if v.name not in seen and not _has_value(properties, v.name, metric):
            seen.add(v.name)
            names.append(v.name)
    return names


def _property_coeff(variables, properties, metric, limit):
    limit = float(limit)
    names = {v.name for v in variables if v.kind == "ingredient"}
    return lambda name: ((_property_value(properties, name, metric) - limit)
                         if name in names else 0.0)


def _through(calc, terms):
    return (terms, 0.0) if calc is None else calc.through(terms)


def _form_over_columns(variables, terms, frame=None, offset=0.0):
    """(columns, coefficients, offset) in the [0, 1] frame; a fixed variable
    moves the offset rather than riding in the form.

    `frame` is the search span per column (search_bounds). A variable the
    frame widened (added mid-run with its min kept above 0) is decoded over
    the widened span, so its coefficients are written over it too: over its
    own range, "D >= 8" on D in 4..10 widened to 0..10 would mean D >= 6.67."""
    by_name = {v.name: (col, v) for col, v in enumerate(variables)}
    indices, coeffs = [], []
    for name, coeff in terms.items():
        if coeff == 0:
            continue
        if name not in by_name:
            continue
        col, var = by_name[name]
        v_min, v_max = float(var.low), float(var.high)
        if v_max != v_min:
            f_min, f_max = (v_min, v_max) if frame is None else frame[col]
            indices.append(col)
            coeffs.append(coeff * (f_max - f_min))
            offset += coeff * f_min
        else:
            offset += coeff * v_min
    return indices, coeffs, offset


def widened(variables, frame) -> list[tuple[int, Variable]]:
    """(column, variable) of each searched variable whose frame is wider
    than its own range."""
    return [(col, v) for col, v in enumerate(variables)
            if not v.fixed
            and tuple(map(float, frame[col])) != (float(v.low), float(v.high))]


def _form_reach(variables, terms, calc=None):
    by_name = {v.name: v for v in variables}
    terms, constant = _through(calc, terms)
    lo = hi = constant
    for name, coeff in terms.items():
        if coeff == 0 or name not in by_name:
            continue
        a, b = coeff * float(by_name[name].low), coeff * float(by_name[name].high)
        lo += min(a, b)
        hi += max(a, b)
    return lo, hi


def _property_terms(variables, coeff_of):
    terms = {}
    for v in variables:
        coeff = coeff_of(v.name)
        if coeff == 0:
            continue
        terms[v.name] = terms.get(v.name, 0.0) + coeff
    return terms


def _achievable_property(variables, properties, metric, calc=None):
    values = [_property_value(properties, v.name, metric) for v in variables
              if v.kind == "ingredient"]
    if not values:
        return 0.0, 0.0
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return low, high

    def span(value):
        return _form_reach(variables, _property_terms(
            variables, _property_coeff(variables, properties, metric, value)),
            calc)

    if span(high)[0] >= 0:
        lowest = high
    else:
        under, over = high, low
        for _ in range(60):
            mid = (under + over) / 2.0
            if span(mid)[0] < 0:
                under = mid
            else:
                over = mid
        lowest = under
    if span(low)[1] <= 0:
        highest = low
    else:
        over, under = low, high
        for _ in range(60):
            mid = (over + under) / 2.0
            if span(mid)[1] > 0:
                over = mid
            else:
                under = mid
        highest = over
    return lowest, highest


def _property_limit_refusal(variables, properties, pl, calc=None):
    if missing_property_values(variables, properties, pl.metric):
        return None
    lo, hi = _achievable_property(variables, properties, pl.metric, calc)
    if pl.min_val is not None and hi < pl.min_val:
        return (f"The limit on {pl.metric} (at least {pl.min_val:g} per "
                f"100 g) cannot be met: the amounts allowed only reach "
                f"{hi:.4g} per 100 g at most")
    if pl.max_val is not None and lo > pl.max_val:
        return (f"The limit on {pl.metric} (at most {pl.max_val:g} per "
                f"100 g) cannot be met: the amounts allowed never get below "
                f"{lo:.4g} per 100 g")
    return None


def _quantity_limit_refusal(variables, ql, pinned="fixed amounts", calc=None):
    names = set(ql.ingredients)
    lo, hi = _form_reach(variables, {n: 1.0 for n in names}, calc)
    broken = ((ql.min_val is not None and hi < ql.min_val)
              or (ql.max_val is not None and lo > ql.max_val))
    if ql.source == "formulation_total":
        return ("The fixed amounts break the formulation total"
                if broken else None)
    label = " + ".join(ql.ingredients)
    if ql.min_val is not None and hi < ql.min_val:
        return (f"The limit on {label} (at least {ql.min_val:g}) cannot be "
                f"met: the amounts allowed only reach {hi:.4g} at most")
    if ql.max_val is not None and lo > ql.max_val:
        return (f"The limit on {label} (at most {ql.max_val:g}) cannot be "
                f"met: the {pinned} add up to {lo:.4g}")
    return None


def fill_reach(variables, calc):
    """(lowest, highest) the other ingredients leave for Fill to total."""
    low, high = _form_reach(variables, {calc.fill: 1.0}, calc)
    return max(low, 0.0), max(high, 0.0)


def fill_range_refusal(variables, calc):
    """Why Fill to total can never be inside its own range, or None."""
    if calc is None or calc.fill is None:
        return None
    low, high = calc.held[calc.fill]
    reach = fill_reach(variables, calc)
    if reach[1] < low - limit_slack(low):
        side = f"at most {reach[1]:.4g}"
    elif reach[0] > high + limit_slack(high):
        side = f"at least {reach[0]:.4g}"
    else:
        return None
    return (f"{calc.fill} fills to the total and has to be {low:g} to "
            f"{high:g}, but the other ingredients leave it {side}")


def _calculated_constraints(variables, calc, frame):
    """Each calculated ingredient at or above nothing, and Fill to total
    inside its own range. An end the ranges can never pass is left out; a
    range that is one amount is an equality (linear_equalities)."""
    out = []
    columns = searched(variables)
    for name in calc.forms:
        low, high = calc.held[name]
        terms, constant = calc.through({name: 1.0})
        indices, coeffs, offset = _form_over_columns(columns, terms, frame,
                                                     constant)
        if not indices:
            if offset < 0:
                raise ValueError(f"{name}: its calculation comes out below 0")
            refusal = fill_range_refusal(variables, calc)
            if name == calc.fill and refusal:
                raise ValueError(refusal)
            continue
        if name == calc.fill and calc.pinned() is not None:
            continue
        reach = _form_reach(variables, {name: 1.0}, calc)
        if reach[0] >= low:
            low = 0.0
        if high is not None and reach[1] <= high:
            high = None
        t_idx = np.array(indices, dtype=np.int64)
        t_coeffs = np.array(coeffs, dtype=float)
        out.append((t_idx, t_coeffs, low - offset))
        if high is not None:
            out.append((t_idx, -t_coeffs, offset - high))
    return out


def linear_equalities(variables, calc, frame=None):
    """The equality of a Fill to total held at one amount, else []."""
    at = None if calc is None else calc.pinned()
    if at is None:
        return []
    terms, constant = calc.through({calc.fill: 1.0})
    indices, coeffs, offset = _form_over_columns(searched(variables), terms,
                                                 frame, constant)
    if not indices:
        return []
    return [(np.array(indices, dtype=np.int64),
             np.array(coeffs, dtype=float), at - offset)]


def linear_constraints(variables, quantity_limits, property_limits, properties,
                       frame=None, calc=None):
    """Inequality constraints over the [0, 1] search frame, as (columns,
    coefficients, bound): the weighted sum is at least the bound. `frame`
    is search_bounds' span per column; None is each variable's own range."""
    out = []
    known = {v.name for v in variables}
    columns = searched(variables)

    for pl in property_limits:
        for bound, sense in (("min_val", 1.0), ("max_val", -1.0)):
            limit = getattr(pl, bound)
            if limit is None:
                continue
            terms = _property_terms(
                variables, _property_coeff(variables, properties, pl.metric,
                                           limit))
            terms, constant = _through(calc, terms)
            indices, coeffs, offset = _form_over_columns(columns, terms, frame,
                                                         constant)
            if not indices:
                message = _property_limit_refusal(variables, properties, pl,
                                                  calc)
                if message:
                    raise ValueError(message)
                continue
            out.append((np.array(indices, dtype=np.int64),
                        np.array([sense * c for c in coeffs],
                                     dtype=float),
                        -sense * offset))

    for ql in quantity_limits:
        terms = {}
        for name in ql.ingredients:
            if name in known:
                terms[name] = terms.get(name, 0.0) + 1.0
        terms, constant = _through(calc, terms)
        indices, coeffs, offset = _form_over_columns(columns, terms, frame,
                                                     constant)
        if not indices:
            message = _quantity_limit_refusal(variables, ql, calc=calc)
            if message:
                raise ValueError(message)
            continue
        t_idx = np.array(indices, dtype=np.int64)
        t_coeffs = np.array(coeffs, dtype=float)
        if ql.min_val is not None:
            out.append((t_idx, t_coeffs, ql.min_val - offset))
        if ql.max_val is not None:
            out.append((t_idx, -t_coeffs, -(ql.max_val - offset)))

    if calc is not None:
        out += _calculated_constraints(variables, calc, frame)

    # A widened variable's own min and max: the box the acquisition searches
    # is the whole frame, so without these a suggestion could fall to 0.
    for col, var in ([] if frame is None else widened(columns, frame)):
        low, high = float(var.low), float(var.high)
        f_low, f_high = frame[col]
        span = f_high - f_low
        idx = np.array([col], dtype=np.int64)
        if low > f_low:
            out.append((idx, np.array([1.0], dtype=float),
                        (low - f_low) / span))
        if high < f_high:
            out.append((idx, np.array([-1.0], dtype=float),
                        -(high - f_low) / span))
    return out


def check(variables, quantity_limits, property_limits, properties, recipe,
          calc=None) -> bool:
    # The tolerance rides on the amounts as given, as the app's does.
    scale = 1.0 + sum(abs(float(a or 0.0)) for a in recipe.values())
    # No ingredients is no amount per 100 g, so it meets no property limit;
    # the linear form would read it as 0 >= 0 and let it through.
    empty = ingredient_total(variables, recipe) <= 1e-9 * scale
    # A recipe made before an ingredient was added holds its baseline.
    recipe = {**{v.name: v.absent for v in variables
                 if v.kind == "ingredient" and v.name not in recipe
                 and v.absent}, **recipe}
    for pl in property_limits:
        if pl.min_val is None and pl.max_val is None:
            continue
        if empty or missing_property_values(variables, properties, pl.metric):
            return False
        coeff_of = None
        for bound, sign in ((pl.min_val, -1), (pl.max_val, 1)):
            if bound is None:
                continue
            coeff_of = _property_coeff(variables, properties, pl.metric, bound)
            residual = sum(coeff_of(name) * float(amount or 0.0)
                           for name, amount in recipe.items())
            slack = 1e-9 * scale * (1.0 + abs(float(bound)))
            if sign < 0 and residual < -slack:
                return False
            if sign > 0 and residual > slack:
                return False
    for ql in quantity_limits:
        total_val = sum(recipe.get(name, 0.0) for name in ql.ingredients)
        slack = limit_slack(total_val)
        if ql.min_val is not None and total_val < float(ql.min_val) - slack:
            return False
        if ql.max_val is not None and total_val > float(ql.max_val) + slack:
            return False
    for name, form in (calc.forms if calc else {}).items():
        value = calc.value(form, recipe)
        low, high = calc.held[name]
        if value < low - limit_slack(value if low <= 0 else low):
            return False
        if high is not None and value > high + limit_slack(high):
            return False
    return True


def total_band(total: float) -> tuple[float, float]:
    value = float(total)
    return (value * (1.0 - FORMULATION_TOTAL_TOLERANCE),
            value * (1.0 + FORMULATION_TOTAL_TOLERANCE))


def total_reach(variables, calc=None) -> tuple[float, float]:
    ingredients = [v for v in variables if v.kind == "ingredient"]
    if calc is not None:
        # Fill to total takes what is left, so there is no largest total:
        # only one too small for the other ingredients.
        low, high = _form_reach(variables, {v.name: 1.0 for v in ingredients
                                            if v.name != calc.fill}, calc)
        return low, (float("inf") if calc.fill else high)
    return (sum(float(v.low) for v in ingredients),
            sum(float(v.high) for v in ingredients))


def _share_to_total(free, room_of, need):
    free = list(free)
    for _ in range(40):
        residual = need - sum(free)
        if abs(residual) <= 1e-9:
            break
        headroom = ([c - f for f, c in zip(free, room_of)] if residual > 0
                    else list(free))
        share = sum(headroom)
        if share <= 1e-12:
            break
        for k, head in enumerate(headroom):
            free[k] = min(room_of[k],
                          max(0.0, free[k] + residual * head / share))
    return free


def project_onto_total(variables, recipe, total, calc=None,
                       held=None) -> dict | None:
    """`recipe` moved onto the total inside every range, or None. `held`
    pins some variables where a calculation needs them (snap_to_total)."""
    held = held or {}
    by_name = {v.name: v for v in variables}
    weights, constant = _through(
        calc, {v.name: 1.0 for v in variables if v.kind == "ingredient"})
    for name, k in weights.items():
        if name in held:
            constant += k * held[name]
        elif by_name[name].fixed:
            constant += k * float(by_name[name].low)
    names, lows, caps, start = [], [], [], []
    for var in searched(variables):
        if var.kind != "ingredient" or var.fixed or var.name in held:
            continue
        low, high = float(var.low), float(var.high)
        value = _amount(recipe.get(var.name, var.absent))
        names.append(var.name)
        lows.append(low)
        caps.append(max(0.0, high - low))
        start.append(min(max(value - low, 0.0), max(0.0, high - low)))
    # What a gram of each is worth to the total: 1, plus what every
    # calculation reads it at.
    worth = [weights.get(name, 0.0) for name in names]
    movable = [i for i, k in enumerate(worth) if k > 0]
    sinks = [i for i, k in enumerate(worth) if k < 0]

    base = constant + sum(k * low for k, low in zip(worth, lows))
    base += sum(worth[i] * start[i] for i in sinks)
    need = float(total) - base
    snapped = {**recipe, **held}
    for i, name in enumerate(names):
        snapped[name] = lows[i] + start[i]
    done = (lambda r: r) if calc is None else calc.filled

    if not movable and not sinks:
        if abs(need) > 1e-6 * (1.0 + abs(float(total))):
            return None
        for var in searched(variables):
            if var.kind == "ingredient" and var.fixed:
                snapped[var.name] = float(var.low)
        return done(snapped)

    # A variable worth less than nothing raises the total by falling.
    room = sum(worth[i] * caps[i] for i in movable)
    lift = sum(-worth[i] * start[i] for i in sinks)
    drop = sum(-worth[i] * (caps[i] - start[i]) for i in sinks)
    if need < -drop - 1e-9 or need > room + lift + 1e-9:
        return None
    up_need = min(max(need, 0.0), room)
    free = _share_to_total([worth[i] * start[i] for i in movable],
                           [worth[i] * caps[i] for i in movable], up_need)
    for k, i in enumerate(movable):
        snapped[names[i]] = lows[i] + free[k] / worth[i]
    if sinks:
        headroom = [-worth[i] * (caps[i] - start[i]) for i in sinks]
        fell = _share_to_total(headroom, [-worth[i] * caps[i] for i in sinks],
                               sum(headroom) + need - up_need)
        for k, i in enumerate(sinks):
            snapped[names[i]] = lows[i] + caps[i] + fell[k] / worth[i]
    return done(snapped)


def snapped_if_it_still_fits(variables, quantity_limits, property_limits,
                             properties, recipe, total, calc=None) -> dict:
    snapped = snap_to_total(variables, recipe, total, calc)
    if snapped is None or not check(variables, quantity_limits,
                                    property_limits, properties, snapped, calc):
        return recipe
    return snapped


def _below_zero(calc, recipe):
    for name, form in calc.forms.items():
        value = calc.value(form, recipe)
        if value < -1e-9 * (1.0 + abs(value)):
            return name
    return None


def _pinned_at_zero(variables, calc, recipe, name, held):
    """The variables `name` is calculated from, moved until it comes out at
    exactly 0, each by its share of the room it has; None when they cannot."""
    form = calc.forms[name]
    free = {v.name: v for v in searched(variables)
            if v.kind == "ingredient" and not v.fixed}
    rows = [n for n, k in form.terms.items() if k and n in free and n not in held]
    if not rows:
        return None
    need = -calc.value(form, recipe)
    room = []
    for row in rows:
        k, value = form.terms[row], _amount(recipe.get(row))
        headroom = (float(free[row].high) - value if k > 0
                    else value - float(free[row].low))
        room.append(max(0.0, abs(k) * headroom))
    gained = _share_to_total([0.0] * len(rows), room, need)
    if abs(sum(gained) - need) > 1e-6 * (1.0 + abs(need)):
        return None
    return {row: _amount(recipe.get(row)) + worth / form.terms[row]
            for row, worth in zip(rows, gained)}


def snap_to_total(variables, recipe, total, calc=None) -> dict | None:
    """project_onto_total, then every calculated ingredient that came out
    below nothing is pinned at 0 and the rest projected again. Each pass
    holds at least one more variable, so it ends."""
    if calc is None:
        return project_onto_total(variables, recipe, total)
    held = {}
    for _ in range(len(variables) + 1):
        snapped = project_onto_total(variables, recipe, total, calc, held)
        below = None if snapped is None else _below_zero(calc, snapped)
        if below is None:
            return snapped
        pinned = _pinned_at_zero(variables, calc, snapped, below, held)
        if pinned is None:
            return None
        held.update(pinned)
        recipe = snapped
    return None


def off_total(variables, recipe, total) -> bool:
    own = ingredient_total(variables, recipe)
    total = float(total)
    return own > 0 and abs(own - total) > MODEL_TOTAL_MARGIN * total


def at_total(variables, recipe, total, calc=None) -> dict:
    own = ingredient_total(variables, recipe)
    if own <= 0:
        return dict(recipe)
    factor = float(total) / own
    if calc is not None:
        # A calculation's constant does not scale, so the factor is the one
        # that puts the sum on the total once they are worked out again.
        terms, constant = calc.through(
            {v.name: 1.0 for v in variables if v.kind == "ingredient"})
        moving = calc.value(Form(terms=terms), recipe)
        if abs(moving) > 1e-12 and (float(total) - constant) / moving > 0:
            factor = (float(total) - constant) / moving
        scaled = at_total_by(searched(variables), recipe, factor)
        return calc.filled({**recipe, **scaled})
    return at_total_by(variables, recipe, factor)


def at_total_by(variables, recipe, factor) -> dict:
    out = dict(recipe)
    for var in variables:
        if var.kind == "ingredient":
            out[var.name] = amount(var, recipe) * factor
        else:
            out[var.name] = float(recipe.get(var.name, 0.0))
    return out


def _limited_total_reach(variables, quantity_limits, property_limits,
                         properties, calc=None):
    """(lowest, highest) the ingredients can add up to once the limits hold
    too (one small linear programme each way), or None when no limit
    narrows anything or no formulation meets them all. The formulation
    total's own limit is left out: the total is what is being asked about."""
    limits = [ql for ql in quantity_limits
              if ql.source != "formulation_total"
              and (ql.min_val is not None or ql.max_val is not None)]
    props = [pl for pl in property_limits
             if (pl.min_val is not None or pl.max_val is not None)
             and not missing_property_values(variables, properties, pl.metric)]
    if not limits and not props:
        return None
    from scipy.optimize import linprog
    columns = searched(variables)
    index = {v.name: i for i, v in enumerate(columns)}

    def row(terms):
        terms, constant = _through(calc, terms)
        coeffs = [0.0] * len(columns)
        for name, coeff in terms.items():
            if name in index:
                coeffs[index[name]] += coeff
        return coeffs, constant

    a_ub, b_ub = [], []

    def at_least(terms, value):
        coeffs, constant = row(terms)
        a_ub.append([-c for c in coeffs])
        b_ub.append(constant - float(value))

    def at_most(terms, value):
        coeffs, constant = row(terms)
        a_ub.append(coeffs)
        b_ub.append(float(value) - constant)

    for ql in limits:
        members = set(ql.ingredients)
        terms = _property_terms(variables,
                                lambda name: 1.0 if name in members else 0.0)
        if ql.min_val is not None:
            at_least(terms, ql.min_val)
        if ql.max_val is not None:
            at_most(terms, ql.max_val)
    for pl in props:
        if pl.min_val is not None:
            at_least(_property_terms(variables, _property_coeff(
                variables, properties, pl.metric, pl.min_val)), 0.0)
        if pl.max_val is not None:
            at_most(_property_terms(variables, _property_coeff(
                variables, properties, pl.metric, pl.max_val)), 0.0)
    names = {v.name for v in variables if v.kind == "ingredient"}
    for name in (calc.forms if calc else ()):
        at_least({name: 1.0}, 0.0)
    objective, constant = row(_property_terms(
        variables, lambda name: 1.0 if name in names else 0.0))
    bounds = [(float(v.low), float(v.high)) for v in columns]
    ends = []
    for sign in (1.0, -1.0):
        try:
            answer = linprog([sign * c for c in objective],
                             A_ub=a_ub or None, b_ub=b_ub or None,
                             bounds=bounds, method="highs")
        except ValueError:
            return None
        if answer.status != 0:
            return None
        ends.append(round(constant + sign * float(answer.fun), 9))
    return ends[0], ends[1]


def limited_total_reach(variables, quantity_limits, property_limits,
                        properties, calc=None) -> tuple[float, float] | None:
    """total_reach narrowed by the limits, or None when they narrow nothing
    or there is a Fill to total (a port of food_bo.py limited_total_reach)."""
    if calc is not None and calc.fill:
        return None
    limited = _limited_total_reach(variables, quantity_limits,
                                   property_limits, properties, calc)
    if limited is None:
        return None
    plain = total_reach(variables, calc)
    low, high = max(plain[0], limited[0]), min(plain[1], limited[1])
    if abs(low - plain[0]) < 1e-9 and abs(high - plain[1]) < 1e-9:
        return None
    return low, high
