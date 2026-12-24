"""The two sheets, through egbo, and back in amounts people can weigh.

The rules, limits and scoring are egbo's. This file only hands it what the
sheets say, rounds what comes back, and says where a refusal belongs."""
import itertools
import json
import math
import os
import re
import time

import numpy as np

os.environ["EGBO_ENGINE"] = "light"
import egbo  # noqa: E402  (after the engine is chosen)
from egbo._limits import _achievable_property, fill_range_refusal  # noqa: E402

GOALS = {"Higher is better": "max", "Lower is better": "min", "Target": "target"}
FILL = "write only Fill to total, with nothing else."
SIZE = r"[Ff]ormulation total (\S+) is out of reach: the "
# egbo's own refusals, in this plugin's words: what is wrong, then what to do. {like} is an ingredient to give an example with.
WORDS = [(re.compile(theirs), ours) for theirs, ours in (
    (r'"[^"]*": Fill to total has to stand on its own.*', FILL),
    (r"There is no ingredient called (?i:fill|rest)\b.*", FILL),
    (r"There is no ingredient called ([A-Z]{1,3}\d+);.*", r"use ingredient names instead of cells such as \1, like 50% of {like}."),
    (r"There is no ingredient called (.+); check the spelling.*", r'"\1" is not an ingredient on Setup. Check the spelling, or write it like 50% of {like}.'),
    (r'("[^"]*"): multiply an amount by a number.*', r"\1 multiplies two ingredients. Multiply one by a number, like 0.5 * {like}."),
    (r'("[^"]*"): divide by a number, not by.*', r"\1 divides by an ingredient. Divide by a number, like {like} / 2."),
    (r'("[^"]*"): divide by a number other than 0.*', r"\1 divides by 0. Use another number."),
    (r'("[^"]*"): (?:use only|write "% of").*', r"\1 is not a calculation Food Optimizer can read. Write it like 50% of {like} or 0.5 * {like}."),
    (r"a calculation can use ingredients .* process setting (.+)\.", r"a calculation cannot use \1, a process setting. Use an ingredient."),
    (r"its calculation comes out below 0.*", "this calculation always gives less than 0 {unit}. Change it."),
    (r"Only one ingredient can be Fill to total, not (.+) and (.+)\.", r"\1 and \2 are both Fill to total. Only one can be, so change the other."),
    (r"(.+) fills to the total and has to be (\S+) to 1e\+09, but (.*)", r"\1 has to be at least \2 {unit}, but \3 {unit}. Change its Lowest, or the Default batch size."),
    (r"(.+) fills to the total and has to be (.+), but (.*)", r"\1 has to be \2 {unit}, but \3 {unit}. Change its Lowest and Highest, or the Default batch size."),
    (r"(.*) per 100 g(\) cannot .*)", r"\1\2"),
    (r"(The limit on .+\(at least .*\)) cannot be met: the amounts allowed only reach (\S+).*", r"\1 cannot be met: the most possible is \2. Lower the limit, or {higher}."),
    (r"(The limit on .+\(at most .*\)) cannot be met: the .*?(?:never get below|add up to) (\S+).*", r"\1 cannot be met: the least possible is \2. Raise the limit, or {lower}."),
    (r"No formulation meets all the limits at the formulation total (\S+).*", r"No formulation can meet all the limits at a Default batch size of \1 {unit}. Loosen a limit, widen a range, or change the batch size."),
    (r"No formulation meets all the limits.*", "No formulation can meet all the limits together. Loosen one, or widen a range."),
    (r"Every variable is fixed.*", "Lowest and Highest are the same for everything, so there is nothing to vary. Widen at least one."),
)]


class Refusal(Exception):
    """What is wrong and what to do about it, and what on the sheets it is about."""

    def __init__(self, message, about=None, **words):
        message = str(message)
        for theirs, ours in WORDS:
            message = theirs.sub(ours, message)
        for name, word in words.items():
            message = message.replace("{" + name + "}", word)
        super().__init__(message)
        self.about = about


def build(p):
    """The egbo Optimizer for these sheets, with every usable formulation told."""
    s, opt = p["setup"], egbo.Optimizer(seed=p["seed"])
    size = s["size"]
    for i in s["ingredients"]:
        low, high = i["low"], i["high"]
        if i["calculation"]:                 # only Fill to total keeps a range; egbo ignores the others'
            low, high = low or 0, 1e9 if high is None else high
        add = opt.add_process_parameter if i["type"] == "Process setting" else opt.add_ingredient
        try:
            add(i["name"], low, high)
        except ValueError as err:
            raise Refusal(err, ["ingredient", i["name"]]) from err
        before = p["ranges"].get(i["name"])
        if before and low == high:           # learned on the range it varied over before it was fixed
            opt.variables[-1].search_range = list(before)
    calculated = [i for i in s["ingredients"] if i["calculation"]]
    # All at once: one may use another that comes after it.
    for i in calculated:
        opt._var(i["name"]).calculation = i["calculation"]
    for i in calculated:
        try:
            opt.set_calculation(i["name"], i["calculation"])
        except ValueError as err:
            named = next((c["name"] for c in calculated if str(err).startswith(c["name"] + ":")), i["name"])
            why, loop = err, re.search(r"in a circle: (.+)\. Change one", str(err))
            others = loop and list(dict.fromkeys(loop[1].split(" → ")))
            if loop and len(others) == 1:
                why = f"{others[0]} is calculated from itself. Use another ingredient."
            elif loop:
                why = (f"{', '.join(others[:-1])} and {others[-1]} are calculated from each other. "
                       "Clear one calculation and enter Lowest and Highest.")
            like = next((x["name"] for x in s["ingredients"] if x["name"] != named and x["type"] != "Process setting"), "Butter")
            raise Refusal(why, ["calculation", named], like=like) from err
    waiting = opt._calc().needs_size() if calculated else []
    if waiting and size is None:
        raise Refusal(f"{waiting[0]} needs a Default batch size. Enter one.", ["size"])
    for name in {n for i in s["ingredients"] for n in i["properties"]}:
        opt.set_property_values(name, {i["name"]: i["properties"].get(name) for i in s["ingredients"]
                                       if i["type"] != "Process setting"})
    whole = size is not None and bool(opt._ingredient_names())
    if whole:                                # before the limits: Fill to total needs it to be judged
        set_size(opt, size)
    add_limits(opt, s["limits"])
    if whole and s["limits"]:                # and again, now that the limits narrow what can be reached
        opt.clear_formulation_total()
        set_size(opt, size)
    given = [m["share"] for m in s["measurements"] if m["share"] is not None]
    rest = (100 - sum(given)) / max(1, len(s["measurements"]) - len(given))    # blanks share what is left
    shares = [rest if m["share"] is None else m["share"] for m in s["measurements"]]
    for m, share in zip(s["measurements"], shares):
        opt.add_objective(m["name"], 100 * share / sum(shares), GOALS[m["goal"]], m["target"], m["min"], m["max"])
    return opt


def set_size(opt, size):
    try:
        opt.set_formulation_total(size)
    except ValueError as err:
        raise Refusal(out_of_reach(opt, size, str(err)), ["size"]) from err


def out_of_reach(opt, size, why):
    """Which way the batch size is wrong, and what to change."""
    found = re.search(r"(ingredients add up to|limits allow) (\S+) to (\S+)$", why)
    if not found:
        return why
    what, low, high = found.groups()
    calc, start = opt._calc(), f"Default batch size is {size:g} {{unit}}, but the "
    if what.startswith("limits"):
        return f"{start}limits allow only {low if low == high else f'{low} to {high}'} {{unit}}. Change it, or loosen a limit."
    if calc and calc.fill and float(low) > size:
        return (f"{start}ingredients other than {calc.fill} add up to at least {low} {{unit}}. "
                "Raise it, or lower their Lowest amounts.")
    reach = low if low == high else f"at least {low}" if float(high) > 1e8 else f"{low} to {high}"
    return f"{start}ingredients add up to {reach} {{unit}}. Change it, or change Lowest and Highest."


def add_limits(opt, limits):
    step, together = 10.0 ** -decimals(opt), {}
    for limit in limits:                     # egbo keeps one limit per thing, so two become one
        key = limit["property"] or frozenset(limit["on"])
        old = together.get(key, dict(limit, low=None, high=None))
        both = lambda which, pick: pick([v for v in (old[which], limit[which]) if v is not None], default=None)
        together[key] = dict(old, low=both("low", max), high=both("high", min))
    for limit in together.values():
        low, high, about = limit["low"], limit["high"], ["limit", limit["text"]]
        if low is not None and high is not None and low > high:
            raise Refusal(f"Limit on {limit['text']}: At least {low:g} is above At most {high:g}. Change one.", about)
        if low is not None and low == high:  # egbo wants a little room; the amounts are then rounded onto it
            room = abs(low) * .005 if limit["property"] else step / 2
            low, high = low - room, high + room
        try:
            if limit["property"]:
                opt.add_constraint(limit["property"], low, high)
            else:
                opt.add_quantity_constraint(limit["on"], low, high)
        except ValueError as err:
            raise Refusal(err, about, **levers(limit["property"])) from err
    broken = {key: why for key, why in opt._limit_refusals().items() if key[0] != "total"}
    if broken:
        (kind, what), message = next(iter(broken.items()))
        about = next(x["text"] for x in limits if (x["property"] == what if kind == "property"
                                                   else x["on"] and set(x["on"]) == set(what)))
        raise Refusal(message, ["limit", about], **levers(kind == "property"))


def levers(is_property):
    """What else would make room for a limit: a cost can go either way with an amount."""
    ranges = "widen the ranges"
    return {"lower": ranges, "higher": ranges} if is_property else {"lower": "lower the Lowest amounts", "higher": "raise the Highest amounts"}


def average(opt, name, amounts):
    """A property of the whole formulation: the average by weight."""
    names = opt._ingredient_names()
    total = sum(amounts[n] for n in names)
    if total <= 0:
        return None
    return sum(opt.properties[n][name] * amounts[n] for n in names) / total


def tell(opt, p):
    """Give egbo the rows. Returns the blank calculated amounts, worked out."""
    filled, scored = [], {m["name"]: m for m in p["setup"]["measurements"]}
    places = decimals(opt)
    for row in p["rows"]:
        blank = [n for n, v in row["amounts"].items() if v is None]
        amounts = {n: v for n, v in row["amounts"].items() if v is not None}
        if blank and row["state"] != "not scored":
            try:
                amounts = opt.fill_calculations(amounts)
            except ValueError:
                pass                         # other amounts are still to be typed
            filled += [[row["number"], n, round(amounts[n], places)] for n in blank if n in amounts]
        if len(amounts) < len(row["amounts"]):
            continue
        row["amounts"] = amounts
        if row["state"] != "scored":
            continue
        results = {}
        for name, m in scored.items():
            if m["property"]:
                value = average(opt, name, amounts)
                if value is None:
                    raise Refusal(f"Formulation {row['number']}: the amounts add up to 0. Enter what went in, or put x under Not scored.", ["row", row["number"]])
                results[name] = min(max(value, m["min"]), m["max"])
            elif name not in row.get("without", []):
                results[name] = row["scores"][name]
        try:
            opt.tell(amounts, results, formulation=row["number"], without=row.get("without", []))
        except ValueError as err:
            raise Refusal(err, ["row", row["number"]]) from err
    known = {v.name for v in opt.variables}
    waiting = [r["amounts"] for r in p["rows"] if r["state"] != "scored" and None not in r["amounts"].values()]
    opt.mark_issued([r for r in waiting + p["retired"] if set(r) == known], p["next"])
    return filled


# ---- amounts people can weigh

def _step(span):
    """The largest of 1, 0.1, 0.01 ... that still leaves ten steps in `span`."""
    return 10.0 ** min(0, math.floor(math.log10(span / 10) + 1e-9)) if span > 0 else .1


def decimals(opt):
    """Decimals for every ingredient: 1, or more when a range is narrow."""
    calc, spans = opt._calc(), []
    for v in opt.variables:
        if v.kind != "ingredient":
            continue
        terms = calc.form(v.name).terms if calc else {v.name: 1.0}
        spans.append(sum(abs(k) * (opt._var(n).high - opt._var(n).low) for n, k in terms.items()))
    return max([1] + [-round(math.log10(_step(s))) for s in spans if s > 1e-9])


def shown(opt, rows):
    """`decimals`, or more where a limit needed finer steps."""
    places = decimals(opt)
    free = [v.name for v in opt.variables if v.kind == "ingredient" and not v.calculation]
    return next((d for d in (places, places + 1) if all(abs(round(r[n], d) - r[n]) < 1e-7 for r in rows for n in free)), places + 2)


class Weighable:
    """Rounds a suggestion so the amounts shown add up and keep every limit."""

    def __init__(self, opt, step, coarsest):
        self.opt, self.calc, self.step = opt, opt._calc(), step
        self.free = [v for v in opt.variables if not v.calculation]
        self.names = [v.name for v in self.free] + (list(self.calc.forms) if self.calc else [])
        self.weighed = np.array([opt._var(n).kind == "ingredient" for n in self.names])
        self.steps = np.array([step if v.kind == "ingredient" else min(step * 10, _step(v.high - v.low))
                               for v in self.free])
        self.lows = np.array([math.ceil(v.low / s - 1e-6) for v, s in zip(self.free, self.steps)], float)
        self.highs = np.array([math.floor(v.high / s + 1e-6) for v, s in zip(self.free, self.steps)], float)
        self.held = self.highs < self.lows   # narrower than a step, or fixed between two
        self.held |= np.array([v.fixed for v in self.free])
        self.size = opt.formulation_total
        rows = []                            # (weights over the ingredients, lowest, highest), in grams
        for q in opt.quantity_limits:
            if q.source is not None:
                continue                     # the total: exact, below
            low, high = q.min_val, q.max_val
            if None not in (low, high) and high - low < 1.01 * coarsest:
                low = high = (low + high) / 2                # "exactly", see add_limits
            rows.append(([float(n in q.ingredients) for n in self.names], low, high))
        for q in opt.property_limits:
            value = np.array([opt.properties.get(n, {}).get(q.metric, 0.0) if w else 0.0
                              for n, w in zip(self.names, self.weighed)])
            for bound, sign in ((q.min_val, 1), (q.max_val, -1)):
                if bound is not None:
                    row = sign * (value - bound) * self.weighed
                    rows.append((row / max(np.abs(row).max(), 1e-12), 0.0, None))
        for n, (low, high) in (self.calc.held.items() if self.calc else ()):
            rows.append(([float(n == m) for m in self.names], low, high))
        if self.size is not None:
            rows.append((self.weighed.astype(float), self.size, self.size))
        self.weights = np.array([r[0] for r in rows], float).reshape(len(rows), len(self.names))
        self.least = np.array([-np.inf if r[1] is None else r[1] for r in rows])
        self.most = np.array([np.inf if r[2] is None else r[2] for r in rows])

    def amounts(self, free):
        """Every amount for many candidates at once, calculated ones rounded too."""
        if not self.calc:
            return free
        place, columns = {n: i for i, n in enumerate(self.names)}, [free]
        for name, form in self.calc.forms.items():
            if name == self.calc.fill:
                columns.append(np.zeros((len(free), 1)))
                continue
            value = form.const + form.batch * self.calc.size + sum(k * free[:, place[n]] for n, k in form.terms.items())
            columns.append((np.round(value / self.step) * self.step).reshape(-1, 1))
        out = np.hstack(columns)
        if self.calc.fill:                   # what the amounts shown leave
            out[:, place[self.calc.fill]] = self.size - out[:, self.weighed].sum(axis=1)
        return out

    def broken(self, free):
        """How far each candidate is outside the limits, in steps."""
        value = self.amounts(free) @ self.weights.T
        out = np.maximum(self.least - value, value - self.most) / self.step
        return np.where(out > 1e-6, out, 0.0).sum(axis=1)

    def shown(self, x):
        values = self.amounts(x)[0]
        out = {n: round(float(v), 9) for n, v in zip(self.names, values)}
        return {v.name: out[v.name] for v in self.opt.variables}

    def round(self, recipe, taken=()):
        """The nearest amounts found that keep every limit and are not in `taken`, or None."""
        raw = np.array([recipe[v.name] for v in self.free], float)
        start = np.clip(np.round(raw / self.steps), self.lows, np.maximum(self.lows, self.highs))
        moving = np.flatnonzero(~self.held)
        eye = np.eye(len(raw))[moving]
        moves = np.array([*eye, *-eye, *(a - b for a, b in itertools.permutations(eye, 2))]).reshape(-1, len(raw))
        real = lambda x: np.where(self.held, raw, x * self.steps)
        cost = lambda x: 1e3 * self.broken(real(x)) + np.abs(real(x) - raw) @ (1 / self.steps)
        now = start[None, :]
        for _ in range(200):
            if self.broken(real(now))[0] == 0:
                break
            tries = now + moves
            tries = tries[((tries >= self.lows) & (tries <= self.highs) | self.held).all(axis=1)]
            if not len(tries):
                return None
            costs = cost(tries)
            if costs.min() >= cost(now)[0] - 1e-9:
                return None
            now = tries[[costs.argmin()]]
        if self.broken(real(now))[0] > 0:
            return None
        got = self.shown(real(now))
        for _ in range(2):                   # one step away, then two
            if alike(got) not in taken:
                break
            now = np.unique((now[:, None, :] + moves).reshape(-1, len(raw)), axis=0) if len(moves) else now
            now = now[((now >= self.lows) & (now <= self.highs) | self.held).all(axis=1)]
            now = now[self.broken(real(now)) == 0]
            if not len(now):
                return None
            now = now[np.argsort(cost(now), kind="stable")]
            got = next((g for g in (self.shown(real(x[None, :])) for x in now) if alike(g) not in taken), got)
        return None if alike(got) in taken else got


def alike(amounts):
    return tuple(sorted((n, round(v, 6) + 0.0) for n, v in amounts.items()))


def weighable(opt, rows, told=()):
    """In amounts people can weigh, none of them the same as another or one in `told`."""
    places, out, taken = decimals(opt), [], {alike(r) for r in told}
    sizes = [Weighable(opt, 10.0 ** -d, 10.0 ** -places) for d in (places, places + 1, places + 2)]
    for row in rows:
        for size in sizes:                   # finer steps only where the limits need them
            got = size.round(row, taken)
            if got:
                break
        out.append(got or {n: round(v, 6) for n, v in row.items()})
        taken.add(alike(out[-1]))
    return out


# ---- what the panel asks for

def near(opt, recipe, others):
    """Within 2 % of its range on every amount that varies: the same thing to make."""
    free = [v for v in opt.variables if not v.calculation and not v.fixed]
    return any(all(abs(recipe[v.name] - o.get(v.name, 0)) <= .02 * (v.high - v.low) for v in free) for o in others)


def ask(p, step):
    opt = build(p)
    tell(opt, p)
    started, issued, state = time.perf_counter(), opt.retired[-12:], (opt.next_formulation_no, list(opt.retired))
    told = opt.recipes
    if len(opt.recipes) < opt.n_init:
        # Still in the opening design, which steps past its own points only while they are unrounded; ours are rounded.
        # A repeat has to stay one here, to be seen and passed over; one step beside it is no new formulation.
        issued, told = issued + [dict(r) for r in opt.recipes], ()
    try:
        rows = weighable(opt, opt.ask(p["count"], progress=step), told)
        fresh = [r for r in rows if not near(opt, r, issued)]
        # Replacing teaches the model nothing, and the opening design learns nothing, so either may pick the same again: ask for enough to have others.
        for extra in (len(issued), 2 * len(issued) + 4):
            if len(fresh) == len(rows):
                break
            opt.next_formulation_no, opt.retired, opt.open_rows = state[0], list(state[1]), []
            more = weighable(opt, opt.ask(p["count"] + extra), told)
            for r in more:
                if len(fresh) < len(rows) and not near(opt, r, issued + fresh):
                    fresh.append(r)
        rows = fresh + [r for r in rows if r not in fresh][:len(rows) - len(fresh)]
    except ValueError as err:
        limits = p["setup"]["limits"]
        raise Refusal(err, ["limit", limits[0]["text"]] if limits else None) from err
    return {"rows": rows, "decimals": shown(opt, rows), "seconds": time.perf_counter() - started}


def check(p, step):
    opt = build(p)
    filled = tell(opt, p)
    if not opt.active_variables():
        raise Refusal("Every variable is fixed", ["ingredient", p["setup"]["ingredients"][0]["name"]])
    fill = fill_range_refusal(opt.variables, opt._calc())
    if fill:                                 # egbo says so only when asked for a Round
        raise Refusal(fill, ["ingredient", opt._calc().fill])
    return {"scores": [[h["formulation"], h["score"]] for h in opt.history()], "filled": filled, "decimals": decimals(opt)}


def calculation(p, step):
    """Try one calculation, with the others as they are."""
    for i in p["setup"]["ingredients"]:
        if i["name"] == p["name"]:
            i["calculation"] = p["text"]
    p["setup"]["limits"] = []
    try:
        build(p)
    except Refusal as err:
        if p["setup"]["size"] is not None or err.about != ["size"]:
            raise                            # a batch size still missing is asked for on Setup, after this
    return {}


def reach(p, step):
    """Lowest and highest a property can come out at, or already has."""
    p["setup"]["measurements"] = [m for m in p["setup"]["measurements"] if not m["property"]]
    opt = build(p)
    low, high = _achievable_property(opt.variables, opt.properties, p["property"], opt._calc())
    if opt.formulation_total is not None:    # tighter: the amounts also have to add up
        low, high = at_size(opt, p["property"], low, high)
    seen = [average(opt, p["property"], r["amounts"]) for r in p["rows"] if None not in r["amounts"].values()]
    return {"low": min([low] + [v for v in seen if v is not None]), "high": max([high] + [v for v in seen if v is not None])}


def at_size(opt, name, low, high):
    from scipy.optimize import linprog
    calc = opt._calc()
    names = [v.name for v in opt.variables if not v.calculation]
    form = lambda terms: calc.through(terms) if calc else (terms, 0.0)
    line = lambda terms: [terms.get(n, 0.0) for n in names]
    value, extra = form({n: opt.properties[n][name] for n in opt._ingredient_names()})
    weight, fixed = form({n: 1.0 for n in opt._ingredient_names()})
    if any(abs(k) > 1e-12 for k in weight.values()):
        ends = []
        for sign in (1, -1):
            got = linprog(sign * np.array(line(value)), A_eq=[line(weight)], b_eq=[opt.formulation_total - fixed],
                          bounds=[(v.low, v.high) for v in opt.variables if not v.calculation])
            if not got.success:
                return low, high
            ends.append((sign * got.fun + extra) / opt.formulation_total)
        return max(low, ends[0]), min(high, ends[1])
    return low, high


WORK, REST = 4.2, .6


def resting(step):
    """Desktop Excel asks people about a plugin that keeps a processor core
    over 90 % busy for 15 seconds, so long work rests a moment every 5."""
    try:
        import asyncio
        from pyodide.ffi import can_run_sync, run_sync
    except ImportError:
        return step
    since = [time.perf_counter()]

    def rest(part):
        step(part)
        if time.perf_counter() - since[0] > WORK and can_run_sync():
            run_sync(asyncio.sleep(REST))
            since[0] = time.perf_counter()
    return rest


JOBS = {"ask": ask, "check": check, "calculation": calculation, "reach": reach}


def run(request, step=lambda part: None):
    p = json.loads(request)
    try:
        return json.dumps(JOBS[p["do"]](p, resting(step)))
    except Refusal as err:
        return json.dumps({"problem": {"message": str(err).replace("{unit}", p["setup"].get("unit", "g")), "about": err.about}})
