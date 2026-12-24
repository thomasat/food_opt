"""Calculations: an ingredient's amount written as text over the other
ingredients and the batch size, read into numbers.

    sum     := product (('+' | '-') product)*
    product := part (('*' | '/') part | '%' 'of' part)*
    part    := ['-'] (number | ingredient | 'batch size' | '(' sum ')')

'Fill to total' (or 'rest'), alone, is whatever the other ingredients leave.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache

_SIGNS = {"+": "+", "-": "-", "−": "-", "–": "-", "—": "-",
          "*": "*", "×": "*", "·": "*", "/": "/", "÷": "/",
          "%": "%", "(": "(", ")": ")"}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_THOUSANDS = re.compile(r"[1-9]\d{0,2},\d{3}")
_BATCH = re.compile(r"batch\s+size(?![^\W_])", re.IGNORECASE)
_REST = re.compile(r"(?:fill\s+to\s+total|rest)(?![^\W_])", re.IGNORECASE)
_WORD = re.compile(r"[^\W_][\w '-]*")


@dataclass
class Form:
    """A constant, a multiple of the batch size, and a multiple of each
    ingredient named; or, with `rest`, what the others leave."""

    const: float = 0.0
    batch: float = 0.0
    terms: dict[str, float] = field(default_factory=dict)
    rest: bool = False

    def __add__(self, other):
        terms = dict(self.terms)
        for name, k in other.terms.items():
            terms[name] = terms.get(name, 0.0) + k
        return Form(self.const + other.const, self.batch + other.batch, terms)

    def __sub__(self, other):
        return self + other.scaled(-1)

    def scaled(self, k):
        return Form(self.const * k, self.batch * k,
                    {name: v * k for name, v in self.terms.items()})

    def is_number(self):
        return not (self.rest or self.batch or self.terms)


def parse(text, names):
    """The Form `text` means. `names` are the ingredients it may use. Raises
    ValueError with one plain sentence."""
    body = str(text).strip().removeprefix("=").strip()
    if not body:
        raise ValueError("The calculation is empty.")
    if _REST.fullmatch(body):
        return Form(rest=True)
    return _Reader(body, names).read()


def resolve(calculations, ingredients, settings=()):
    """{name: Form} for every calculation, in the order they can be worked
    out, each written over the ingredients that have none. `settings` are
    the process settings, known only so that using one is refused by name."""
    return _resolve(calculations, ingredients, settings)[1]


def _resolve(calculations, ingredients, settings):
    """(the Forms as written, the Forms of `resolve`)."""
    known = [*ingredients, *settings]
    raw = {}
    for name, text in calculations.items():
        if name not in ingredients:
            raise ValueError(f"There is no ingredient called {name}.")
        try:
            raw[name] = parse(text, known)
        except ValueError as err:
            raise ValueError(f"{name}: {err}") from None
        for used in raw[name].terms:
            if used in settings:
                raise ValueError(
                    f"{name}: a calculation can use ingredients and batch "
                    f"size, not the process setting {used}.")
    fills = [name for name, form in raw.items() if form.rest]
    if len(fills) > 1:
        raise ValueError("Only one ingredient can be Fill to total, not "
                         + " and ".join(fills) + ".")
    done, chain = {}, []

    def work_out(name):
        if name in done:
            return
        if name in chain:
            loop = " → ".join([*chain[chain.index(name):], name])
            raise ValueError(
                f"These calculations go round in a circle: {loop}. Change one.")
        chain.append(name)
        form = raw[name]
        if form.rest:
            parts = {other: -1.0 for other in ingredients if other != name}
            result = Form(batch=1.0)
        else:
            parts, result = form.terms, Form(form.const, form.batch)
        for other, k in parts.items():
            if other in raw:
                work_out(other)
            result += done.get(other, Form(terms={other: 1.0})).scaled(k)
        chain.pop()
        done[name] = result

    for name in raw:
        work_out(name)
    return raw, done


@lru_cache(maxsize=64)
def _resolved(calculations, ingredients, settings):
    return _resolve(dict(calculations), ingredients, settings)


@dataclass
class Calculated:
    """A project's calculated ingredients, worked out for one batch size."""

    raw: dict[str, Form]        # as written
    forms: dict[str, Form]      # over the searched variables, in working order
    size: float                 # the batch size (0 while there is none)
    held: dict[str, tuple[float, float | None]]   # lowest, highest or None
    fill: str | None            # the Fill to total ingredient
    absent: dict[str, float]    # amounts of a recipe made before a variable

    def form(self, name):
        return self.forms.get(name) or Form(terms={name: 1.0})

    def through(self, terms):
        """(terms, constant): `terms` over the searched variables only."""
        form = Form()
        for name, k in terms.items():
            if k != 0:
                form += self.form(name).scaled(k)
        return form.terms, form.const + form.batch * self.size

    def value(self, form, recipe, size=None):
        out = form.const + form.batch * (self.size if size is None else size)
        for name, k in form.terms.items():
            out += k * float(recipe.get(name, self.absent.get(name, 0.0)) or 0.0)
        return out

    def filled(self, recipe, size=None):
        """`recipe` with every calculated ingredient worked out."""
        out = dict(recipe)
        for name, form in self.forms.items():
            out[name] = self.value(form, out, size)
        return out

    def needs_size(self):
        return [name for name, form in self.raw.items()
                if form.rest or form.batch]

    def pinned(self):
        """The one amount the Fill to total ingredient is held at, or None."""
        low, high = self.held.get(self.fill, (0.0, None))
        if high is None or low <= 0 or high - low > 1e-6 * (1 + abs(high)):
            return None
        return high


def calculated(variables, total):
    """The Calculated of `variables`, or None when nothing is calculated."""
    texts = tuple((v.name, v.calculation) for v in variables if v.calculation)
    if not texts:
        return None
    raw, forms = _resolved(
        texts,
        tuple(v.name for v in variables if v.kind == "ingredient"),
        tuple(v.name for v in variables if v.kind != "ingredient"))
    fill = next((name for name, form in raw.items() if form.rest), None)
    # Every calculated ingredient is held at or above nothing; Fill to total
    # also inside its own range. The others' ranges wait unused.
    held = {name: (0.0, None) for name in forms}
    for v in variables:
        if v.name == fill:
            held[fill] = (max(0.0, float(v.low)), float(v.high))
    return Calculated(raw, forms, float(total or 0.0), held, fill,
                      {v.name: float(v.absent or 0.0) for v in variables})


def searched(variables):
    """The variables that have a column in the search."""
    if not any(v.calculation for v in variables):
        return variables
    return [v for v in variables if not v.calculation]


class _Reader:
    def __init__(self, body, names):
        self.body = body
        self.names = sorted(names, key=len, reverse=True)
        self.tokens = list(self._tokens())
        self.at = 0

    def _fail(self, why):
        raise ValueError(f'"{self.body}": {why}')

    def _unreadable(self):
        self._fail("use only ingredient names, numbers, batch size, %, "
                   "brackets and + - * /.")

    def _name_at(self, i):
        for name in self.names:
            end = i + len(name)
            if (self.body[i:end].lower() == name.lower()
                    and not self.body[end:end + 1].isalnum()):
                return name
        return None

    def _tokens(self):
        body, i = self.body, 0
        while i < len(body):
            if body[i].isspace():
                i += 1
                continue
            # A name first: it may start with a digit or hold a sign. As in
            # the app, except that 'batch size' is always the batch size.
            batch = _BATCH.match(body, i)
            name = None if batch else self._name_at(i)
            number = _NUMBER.match(body, i)
            if batch:
                yield "batch", None
                i = batch.end()
            elif name is not None:
                yield "name", name
                i += len(name)
            elif number:
                if _THOUSANDS.fullmatch(number[0]):
                    raise ValueError(
                        f'"{number[0]}" can mean {number[0].replace(",", "")} '
                        f'or {number[0].replace(",", ".")}. Write one of those.')
                yield "number", float(number[0].replace(",", "."))
                i = number.end()
            elif body[i] in _SIGNS:
                yield _SIGNS[body[i]], None
                i += 1
            elif body[i] in "xX" and not body[i + 1:i + 2].isalnum():
                yield "*", None
                i += 1
            elif re.match(r"of(?![^\W_])", body[i:], re.IGNORECASE):
                yield "of", None
                i += 2
            elif _REST.match(body, i):
                self._fail("Fill to total has to stand on its own.")
            elif body[i].isalpha():
                word = _WORD.match(body, i)[0].strip()
                raise ValueError(f"There is no ingredient called {word}; "
                                 "check the spelling.")
            else:
                self._unreadable()

    def _next(self, *kinds):
        """Take the next token if it is one of `kinds`."""
        if self.at < len(self.tokens) and self.tokens[self.at][0] in kinds:
            self.at += 1
            return self.tokens[self.at - 1]
        return None

    def read(self):
        form = self._sum()
        if self.at != len(self.tokens):
            self._unreadable()
        return form

    def _sum(self):
        form = self._product()
        while sign := self._next("+", "-"):
            other = self._product()
            form = form + other if sign[0] == "+" else form - other
        return form

    def _product(self):
        form = self._part()
        while sign := self._next("*", "/", "%"):
            if sign[0] == "%" and not self._next("of"):
                self._fail('write "% of" and what it is a percentage of.')
            other = self._part()
            if sign[0] == "/":
                if not other.is_number():
                    self._fail("divide by a number, not by an amount.")
                if other.const == 0:
                    self._fail("divide by a number other than 0.")
                form = form.scaled(1.0 / other.const)
            elif form.is_number():
                form = other.scaled(
                    form.const / 100.0 if sign[0] == "%" else form.const)
            elif sign[0] == "*" and other.is_number():
                form = form.scaled(other.const)
            else:
                self._fail("multiply an amount by a number, not by another "
                           "amount.")
        return form

    def _part(self):
        if self._next("-"):
            return self._plain_part().scaled(-1)
        return self._plain_part()

    def _plain_part(self):
        token = self._next("number", "name", "batch", "(")
        if token is None:
            self._unreadable()
        kind, value = token
        if kind == "number":
            return Form(value)
        if kind == "name":
            return Form(terms={value: 1.0})
        if kind == "batch":
            return Form(batch=1.0)
        form = self._sum()
        if not self._next(")"):
            self._unreadable()
        return form
