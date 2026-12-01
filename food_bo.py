import contextlib
import copy
import hashlib
import io
import json
import logging
import math
import re
from collections import namedtuple
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import torch
from openpyxl import Workbook
from openpyxl.styles import (Alignment, Border, Font, PatternFill, Protection,
                             Side)
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties
from torch.quasirandom import SobolEngine

from botorch.acquisition import (
    qLogExpectedImprovement,
    qLogNoisyExpectedImprovement,
)
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Warp
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.optim.initializers import gen_batch_initial_conditions
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.sampling import get_polytope_samples
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.kernels import (
    LinearKernel,
    MaternKernel,
    PolynomialKernel,
    RBFKernel,
    ScaleKernel,
)
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior

from storage import LocalStorage, StorageError
import wording
import custom_records


# The stored name of the round a recorded formulation belongs to. It is
# spelled the old way — `batch` — because stored field names never change, and
# it lives here rather than as a bare literal in every file that reads the
# record: a one-word "batch" or "Batch" in a screen module is a label, and the
# vocabulary guard refuses one there. EVERY reader uses it, this file
# included: spelled two ways, a grep for the key stopped finding half of
# the code that reads it.
ROUND_FIELD = "batch"


# Column names history_frame() (and any future export) reserves for itself;
# a variable with one of these names would silently overwrite that column.
RESERVED_VARIABLE_NAMES = {
    "Experiment", "Date", "Overall Score", "Recipe",
    "Formulation", "Round", "Batch", "Trial", "Note",
    # ...and as either language shows them (wording.accepted): the same
    # names are refused in English and in Spanish, so a project or an
    # ingredients file opens the same way in both.
    *wording.accepted("OVERALL_SCORE_COLUMN"), *wording.accepted("FORMULATION_CAP"),
    *wording.accepted("ROUND_CAP"), *wording.accepted("TRIAL_CAP"),
    *wording.accepted("NOTE"),
    # Both spellings of the two columns that were renamed in 0.5.0: a
    # project made before the rename may hold a variable of the old name,
    # and the new name has to be reserved from today on.
    "Recorded", *wording.accepted("DATE_RECORDED_COLUMN"),
    "Best", *wording.accepted("BEST_SO_FAR_COLUMN"), "Total",
    # The workbook's own row labels. An ingredient named "Not scored" put an
    # amount on the row the upload reads the tick off, and the whole
    # formulation came back as a row nobody scored.
    *wording.accepted("NOT_SCORED"), *wording.accepted("MEASURED_COLUMN"),
    # The properties grid's row column (spec 1.5). Its other columns are the
    # project's own property names, so a property — or an ingredient — of
    # this name would put two columns of one name on one grid.
    *wording.accepted("PROPERTIES_ROW_COLUMN"),
}

# The batch table's own total column carries the unit it is summing —
# 'Total (g)', 'Total (ml)' — so an ingredient named 'Total (g)' collides with
# it just as plainly as one named 'Total'. Two columns of the same name break
# the batch table outright and put the formulation total on the sheet where
# that ingredient's own amount belongs.
_TOTAL_COLUMN_RE = re.compile(r"^total(\s*\(.*\))?$", re.IGNORECASE)


# What a missing ingredient-file column is called on screen. The file may
# head its columns Min and Max, or Lowest and Highest; the boxes on the screen
# say Lowest and Highest, so that is what any message about them says.
_FILE_COLUMNS = {'Name': wording.NAME_LABEL, 'Min': wording.LOWEST_LABEL,
                 'Max': wording.HIGHEST_LABEL}


# The what-is-it-trying column is headed with the best formulation's number,
# or with the allowed amounts while the cold start is still spreading them
# out. An ingredient of either name collides with that column exactly as one
# named 'Total (g)' collides with the total, so both headers are read off the
# wording that writes them rather than spelled out a second time here — in
# both languages, as every reserved name is (wording.accepted).
_COMPARED_COLUMN_RE = re.compile(
    "^(" + "|".join(re.escape(words) + r"\s*\d+"
                    for words in wording.accepted("COMPARED_WITH_FORMULATION"))
    + "|" + "|".join(re.escape(words) for words in wording.accepted("COMPARED_WITH_ALLOWED"))
    + ")$", re.IGNORECASE)


def is_reserved_name(name):
    """True when a variable name would overwrite a column the app owns.
    Capitalisation is ignored: 'total' and 'Total (g)' are the same column."""
    name = str(name).strip()
    return (name.lower() in {r.lower() for r in RESERVED_VARIABLE_NAMES}
            or bool(_TOTAL_COLUMN_RE.match(name))
            or bool(_COMPARED_COLUMN_RE.match(name)))


# ------------------------------------------------------------------ #
# The notes the app writes itself (spec 2026-11-30-spanish-desktop §6). A
# project file keeps them in English whatever the language, so it reads the
# same in both; they are shown in this run's words. Each is the whole note,
# or the note's start: "Not scored · burner failed", "Engine's pick 6.1"
# (a number may follow the numbered ones), "Actual amounts · Not scored · x".
# ------------------------------------------------------------------ #
_NOTE_MARKERS = ("NOT_SCORED", "IMPORTED_NOTE", "OWN_FORMULATION_NOTE",
                 "AMOUNTS_AS_WEIGHED", "EDITED_FORMULATION", "ENGINE_PICK_NOTE",
                 "REPEAT_OF_FORMULATION")
_NUMBERED_NOTES = ("ENGINE_PICK_NOTE", "REPEAT_OF_FORMULATION")
_NOTE_JOIN = " · "


def _swap_note(text, pairs):
    """`text` with the marker it starts with swapped, by `pairs` of (from,
    to, numbered); what follows a ` · ` is swapped the same way."""
    for source, target, numbered in pairs:
        number = r"(\s[0-9]+(?:[.][0-9]+)?)?" if numbered else "()"
        match = re.fullmatch(re.escape(source) + number + "(?:" + re.escape(_NOTE_JOIN)
                             + "(.*))?", text, re.DOTALL)
        if match:
            rest = match.group(2)
            return (target + (match.group(1) or "")
                    + ("" if rest is None else _NOTE_JOIN + _swap_note(rest, pairs)))
    return text


def display_note(stored):
    """A stored note as this run shows it: the app's own English notes
    (Not scored, Made earlier, Engine's pick, …) in this language. Other
    text — anything the bench typed — passes through. English: the same."""
    if not isinstance(stored, str) or not stored or wording.LANGUAGE == "en":
        return stored
    pairs = [(getattr(wording.EN, name), getattr(wording, name),
              name in _NUMBERED_NOTES) for name in _NOTE_MARKERS]
    return _swap_note(stored, pairs)


def stored_note(shown):
    """A note as a project file keeps it: the app's own notes, written in
    either language, in English (the reverse of display_note). Every place
    a note is stored goes through this, so a note typed, prefilled or read
    off a workbook in Spanish is kept as English is."""
    if not isinstance(shown, str) or not shown:
        return shown
    pairs = [(word, getattr(wording.EN, name), name in _NUMBERED_NOTES)
             for name in _NOTE_MARKERS for word in wording.accepted(name)
             if word != getattr(wording.EN, name)]
    return _swap_note(shown, pairs) if pairs else shown


def either_language(name):
    """Every item of the word list `name` (a tuple of words) as either
    language writes it: a unit typed "points" in English is still a word
    for a score in Spanish, and a file's "fill to total" still reads."""
    return {word for words in wording.accepted(name) for word in words}


def file_number(value):
    """A number cell of a file brought back: float(value), as it always
    was; in Spanish a text cell written with a decimal comma ("7,5") too
    (wording.parse_number). Raises what float() raises for anything else."""
    try:
        return float(value)
    except (TypeError, ValueError):
        number = wording.parse_number(value) if isinstance(value, str) else None
        if number is None:
            raise
        return number


# ------------------------------------------------------------------ #
# Pre-mixes (0.7.0 wave 3): an ingredient made from its own parts. The two
# ways one is made are the two ways it reaches the flat list of amounts the
# model searches, and each is spelled ONCE, here.
#
#   portioned — the pre-mix is made once and portioned into every
#               formulation, so it is ONE row with its own Lowest and
#               Highest and its parts are no rows at all;
#   weighed   — it is weighed into each formulation part by part, so the
#               PARTS are the rows and the pre-mix itself is not one.
#
# The words the reader sees for these are wording's; these are the stored
# values, and nothing here is screen text.
# ------------------------------------------------------------------ #

# What a pre-mix is not made less than, whatever the round needs: a blend
# of fine powders and coarse salt cannot be made at 7.5 g to any
# homogeneity. One pre-mix can be told it needs more (see
# set_premix_smallest_quantity).
PREMIX_SMALLEST_QUANTITY = 100.0
PREMIX_PORTIONED = 'portioned'
PREMIX_WEIGHED = 'weighed'
PREMIX_MODES = (PREMIX_PORTIONED, PREMIX_WEIGHED)

# What the reader sees for each, and the answer back from what a file
# writes. One pair, read both ways, so the sheet and the loader can never
# drift apart.
PREMIX_MADE_AS = {
    PREMIX_PORTIONED: wording.PREMIX_MADE_AS_PORTIONED,
    PREMIX_WEIGHED: wording.PREMIX_MADE_AS_WEIGHED,
}

# What the column said before 0.7.0's fix wave took the comma out of it,
# so an ingredients file written then still loads. The old spellings live
# in wording with the new ones; nothing here writes a word of its own.
PREMIX_MADE_AS_WAS = {text.lower(): PREMIX_PORTIONED
                      for text in wording.PREMIX_MADE_AS_PORTIONED_WAS}
PREMIX_MADE_AS_WAS[wording.OLD_WEIGHED_MODE] = PREMIX_WEIGHED
PREMIX_MADE_AS_WAS[wording.OLD_VARIABLE_BLEND_MODE] = PREMIX_WEIGHED
PREMIX_MADE_AS_WAS[wording.OLD_VARIABLE_RATIO_MODE] = PREMIX_WEIGHED

# The four optional fields, and what a new project answers for each. They
# are OFF: Vendor and SKU are specification data, typed once at set-up and
# never read again, and Lot and Actual are two more columns down every
# printed page of a project that never wanted them.
RECORD_FIELDS = ('vendor', 'sku', 'lot', 'actual')
RECORD_FIELDS_OFF = {name: False for name in RECORD_FIELDS}

# The tag a limit over a weighed pre-mix's parts carries, so limit_label
# answers with the pre-mix's own name rather than with Water + Oil. The
# same mechanism the total of each formulation's limit uses.
PREMIX_LIMIT_SOURCE = 'premix:'


def premix_limit_source(name):
    """What a limit on one pre-mix's parts is tagged with."""
    return PREMIX_LIMIT_SOURCE + str(name)


def premix_named_by(source):
    """The pre-mix a limit's tag names, or None for any other limit."""
    text = str(source or "")
    if not text.startswith(PREMIX_LIMIT_SOURCE):
        return None
    return text[len(PREMIX_LIMIT_SOURCE):]


def _amount_of(recipe, name, absent=0.0):
    """How much of one row a recorded formulation holds: what is on file,
    or `absent` for a row that formulation never had — nothing, or the
    baseline of an ingredient added later at the amount it was always
    used at (FoodOptimizer._absent_amount). A recorded amount written by
    an older file can be a string or a blank, and a rewritten history must
    not turn either into a traceback."""
    try:
        return float(recipe.get(name, absent) or 0.0)
    except (TypeError, ValueError):
        return 0.0


# ------------------------------------------------------------------ #
# Formula cells (0.5.0 wave 2, "rules"): the Set up grid's Formula column
# lets an ingredient's amount be read off the batch size and the other rows
# instead of typed by hand. parse_formula turns a cell's text into a
# LinearForm; nothing here touches the grid or the model — that is later
# work, not this one's.
# ------------------------------------------------------------------ #

class FormulaError(ValueError):
    """A Formula cell's text could not be turned into a LinearForm. Its one
    argument is already the sentence to show at the cell, worded in
    wording.py — food_bo never writes one of its own."""


class LinearForm:
    """What a formula cell's text means, once it has been read: a constant,
    a multiple of the batch size, and a multiple of each other row it
    names. `terms` maps a name to what it is multiplied by; a name absent
    from it counts as a multiple of 0, so two forms that only differ by a
    zero term still combine and compare as if they agreed.

    `rest` marks the one shape that is not a sum of multiples at all:
    '= rest' on its own, standing for whatever is left of the batch size
    once every other row is filled in. A LinearForm with rest set carries
    no const, batch or terms — the grammar never combines it with
    anything else, since parse_formula refuses that at the cell."""

    def __init__(self, const=0.0, batch=0.0, terms=None, rest=False):
        self.const = float(const)
        self.batch = float(batch)
        self.terms = {name: float(v) for name, v in (terms or {}).items()}
        self.rest = bool(rest)

    def is_constant(self):
        """True for a plain number: no batch size, no name, not the rest.
        The multiply and divide rules below are the only place this is
        asked, since those are the only operators a formula may not use
        between two amounts."""
        return not self.rest and self.batch == 0.0 and not self.terms

    def names(self):
        """The other rows this formula reads (not the batch size, which is
        its own field, and not the rest, which reads no row at all)."""
        return set(self.terms)

    def scaled(self, k):
        """This form multiplied through by the plain number k: how a
        leading '−' and a '× number' / '÷ number' are all carried out."""
        return LinearForm(self.const * k, self.batch * k,
                          {name: v * k for name, v in self.terms.items()})

    def __add__(self, other):
        terms = dict(self.terms)
        for name, v in other.terms.items():
            terms[name] = terms.get(name, 0.0) + v
        return LinearForm(self.const + other.const, self.batch + other.batch,
                          terms)

    def __sub__(self, other):
        return self + other.scaled(-1)

    def __eq__(self, other):
        return (isinstance(other, LinearForm) and self.rest == other.rest
                and self.const == other.const and self.batch == other.batch
                and self.terms == other.terms)

    def __repr__(self):
        return "LinearForm(const=%r,batch=%r,terms=%r,rest=%r)" % (
            self.const, self.batch, self.terms, self.rest)


# Both alphabets a formula may be typed in, mapped to the one symbol the
# parser below reads: the typographic row the spec prints (−×÷) and the
# ASCII row the bench types (-*/) mean the same four operators.
#
# And the characters a keyboard produces without being asked. macOS smart
# dashes, Word and Excel all turn a typed '-' into an en or em dash, which
# looks like a minus sign and is not one; '·' is the multiplication dot a
# scientist writes by hand. Refusing them named a character the reader
# could not tell apart from the one that works.
_FORMULA_OPS = {'+': '+', '-': '-', '−': '-', '–': '-', '—': '-',
               '*': '*', '×': '*', '·': '*', '/': '/', '÷': '/'}


def _formula_word_ends(body, end):
    """True when a token matched up to `end` is not immediately followed by
    more of the same word — so a name that is a prefix of a longer,
    unlisted word (or 'batch size' inside a longer phrase) is never
    mistaken for a match."""
    return end >= len(body) or not body[end].isalnum()


def _phrase_ends(body, start, phrase):
    """Where `phrase` ends in `body` at `start` when it is there however
    much space was typed between its words, else None.

    'batch  size' with two spaces is 'batch size' to every reader but the
    tokenizer, which called it an ingredient and printed the name back in a
    sentence the reader could not tell from the one that works."""
    at = start
    for k, word in enumerate(phrase.split()):
        if k:
            while at < len(body) and body[at].isspace():
                at += 1
            if at == start:
                return None
        if not body[at:].lower().startswith(word.lower()):
            return None
        at += len(word)
    return at if _formula_word_ends(body, at) else None


_FORMULA_WORDS = {}


def _formula_words():
    """A Calculation cell's built-in words (spec §17): for each, the
    English spelling every stored formula keeps, then the other languages'
    spellings, which a formula may also be typed in whatever language the
    app runs in. Keyed 'rest', 'batch' and 'of'."""
    if not _FORMULA_WORDS:
        import wording_es   # read for its words only; `wording` stays as is
        for key, name in (('rest', 'REST_TOKEN'), ('batch', 'BATCH_SIZE_NOUN'),
                          ('of', 'PERCENT_OF_WORD')):
            english = getattr(wording.EN, name)
            others = tuple(dict.fromkeys(
                w for w in (getattr(wording, name), getattr(wording_es, name))
                if w.lower() != english.lower()))
            _FORMULA_WORDS[key] = (english, others)
    return _FORMULA_WORDS


def _is_rest_word(word):
    """True when `word`, alone in a cell, is the rest, in any language's
    word. Never a row of that name: formula_is_rest, which every reader of
    the flag asks, knows no names, and the two must agree."""
    english, others = _formula_words()['rest']
    return word.strip().lower() in {w.lower() for w in (english, *others)}


def _scan_formula(body, names, has_batch_size=True, lenient=False):
    """_formula_tokens, told the kind of the token before each one: another
    language's 'of' is that word only straight after a '%'."""
    last = [None]
    for token in _formula_tokens(body, names, has_batch_size, lenient, last):
        last[0] = token[0]
        yield token


def _formula_tokens(body, names, has_batch_size, lenient, last):
    """The text after the Formula cell's leading '=' has been stripped, cut
    into the grammar's tokens: numbers, 'batch size', the given names
    (longest first, case-insensitive), brackets, the four operators and the
    two words of a percentage ('%' and 'of'). Yields (kind, value, start,
    end), the token's place in `body` included, so a built-in word can be
    respelt without touching anything around it.

    The built-in words are read in every language the app speaks (spec
    §17). The English ones come first, exactly as they always have; another
    language's 'batch size' and 'of' yield to a row of that name, so no
    English project's formula changes meaning (the rest is
    _is_rest_word's). Another language's 'of' is read only straight after
    a '%' (`last[0]`, the kind of the token before), so a name starting
    'De' is still named whole in a refusal. A decimal comma is read in
    Spanish only: the grammar gives the comma no other meaning (a name
    starts with a letter).

    Raises FormulaError as soon as a token cannot be placed: a character
    the grammar has no use for, a name nothing in the project wears, or
    'batch size' asked of a project with no default to read it from.
    `lenient` raises nothing: an unknown word comes back as 'WORD' and a
    stray character as 'CHAR', for the readers that only respell."""
    words = _formula_words()
    ordered_names = sorted({str(nm) for nm in names}, key=len, reverse=True)
    batch_english, batch_others = words['batch']
    of_english, of_others = words['of']
    # The words a refusal can name back: English, and this run's own.
    rest_words = {words['rest'][0], wording.REST_TOKEN}
    decimal_marks = '.,' if wording.LANGUAGE == 'es' else '.'
    lowered = body.lower()
    i, n = 0, len(body)

    def batch_size(start, end):
        if not has_batch_size and not lenient:
            raise FormulaError(wording.FORMULA_NEEDS_BATCH_SIZE)
        return ('BATCH_SIZE', body[start:end], start, end)

    while i < n:
        ch = body[i]
        if ch.isspace():
            i += 1
        elif ch in _FORMULA_OPS:
            yield (_FORMULA_OPS[ch], None, i, i + 1)
            i += 1
        elif ch == '%':
            # A percentage is the wording the Limits box above the grid
            # uses for the same idea, so the cell reads it too: '1.5 % of
            # batch size' is '× 0.015'.
            yield ('%', None, i, i + 1)
            i += 1
        elif ch in '()':
            yield (ch, None, i, i + 1)
            i += 1
        elif ch.isdigit():
            j = i
            while j < n and body[j].isdigit():
                j += 1
            if (j < n and body[j] in decimal_marks and j + 1 < n
                    and body[j + 1].isdigit()):
                j += 1
                while j < n and body[j].isdigit():
                    j += 1
            yield ('NUMBER', float(body[i:j].replace(',', '.')), i, j)
            i = j
        elif ch.isalpha():
            # However much space was typed between its two words: the
            # refusal printed the name back character for character as the
            # one that works, and the reader could not see the difference.
            end = _phrase_ends(body, i, batch_english)
            if end is not None:
                yield batch_size(i, end)
                i = end
                continue
            matched = None
            for nm in ordered_names:
                end = i + len(nm)
                if (lowered.startswith(nm.lower(), i)
                        and _formula_word_ends(body, end)):
                    matched = nm
                    break
            if matched is not None:
                yield ('NAME', matched, i, i + len(matched))
                i += len(matched)
                continue
            end = next((e for e in (_phrase_ends(body, i, p)
                                    for p in batch_others) if e is not None),
                       None)
            if end is not None:
                yield batch_size(i, end)
                i = end
                continue
            # A lone x is what a scientist's hand writes for ×, and what a
            # keyboard offers instead of it. Only ever a LONE one: the
            # names above are matched first, so a row called X, an Xanthan
            # gum and a Flax all win, and 'x2' is not a times sign at all.
            if ch in 'xX' and _formula_word_ends(body, i + 1):
                yield ('*', None, i, i + 1)
                i += 1
                continue
            # The second half of a percentage, and only ever that: a row
            # really called 'of' is matched above, as a name. Another
            # language's word ('de') only where a percentage has just
            # been written: anywhere else it starts a name ('De Cecco').
            candidates = (of_english,) + (of_others if last[0] == '%' else ())
            word = next((w for w in candidates
                         if lowered.startswith(w.lower(), i)
                         and _formula_word_ends(body, i + len(w))), None)
            if word is not None:
                yield ('OF', None, i, i + len(word))
                i += len(word)
                continue
            j = i
            while j < n and body[j].isalnum():
                j += 1
            if lenient:
                yield ('WORD', body[i:j], i, j)
                i = j
                continue
            if any(lowered.startswith(w.lower(), i)
                   and _formula_word_ends(body, i + len(w))
                   for w in rest_words):
                raise FormulaError(wording.FORMULA_REST_ALONE)
            while j < n and (body[j].isalnum() or body[j] in " '-"):
                j += 1
            raise FormulaError(wording.formula_unknown_name(body[i:j].strip()))
        elif lenient:
            yield ('CHAR', ch, i, i + 1)
            i += 1
        else:
            raise FormulaError(wording.FORMULA_UNREADABLE)


def _tokenize_formula(body, names, has_batch_size):
    """_scan_formula's tokens as (kind, value), for the parser."""
    return [(kind, None if kind == 'BATCH_SIZE' else value)
            for kind, value, _, _ in _scan_formula(body, names,
                                                   has_batch_size)]


def _respelt_formula(text, names, english):
    """`text` with its built-in words, and the decimal mark of its numbers,
    in English (`english`) or in this run's language; every other
    character, user names included, exactly as it was. Only a word in the
    other spelling moves, so English typed in English comes back byte for
    byte. Text that is not a formula comes back unchanged."""
    if not isinstance(text, str) or not text.strip().startswith('='):
        return text
    at = text.index('=') + 1
    body = text[at:]
    if english:
        rest, batch, of = (_formula_words()[k][0]
                           for k in ('rest', 'batch', 'of'))
    else:
        rest, batch, of = (wording.REST_TOKEN, wording.BATCH_SIZE_NOUN,
                           wording.PERCENT_OF_WORD)
    core = body.strip()
    if _is_rest_word(core):
        if core.lower() == rest.lower():
            return text
        start = body.index(core)
        return text[:at] + body[:start] + rest + body[start + len(core):]
    out, last, previous = [], 0, None
    for kind, _, start, end in _scan_formula(body, names, lenient=True):
        new = piece = body[start:end]
        if (kind == 'BATCH_SIZE'
                and ' '.join(piece.lower().split()) != batch.lower()):
            new = batch
        elif (kind == 'OF' and previous == '%'
              and piece.lower() != of.lower()):
            new = of
        elif kind == 'NUMBER':
            new = piece.replace(',', '.') if english else wording.decimal_mark(piece)
        out += [body[last:start], new]
        last, previous = end, kind
    out.append(body[last:])
    return text[:at] + "".join(out)


def canonical_formula(text, names=()):
    """A Calculation cell as it is stored: its built-in words (rest, batch
    size, the `of` in `% of`) in English and its numbers with a decimal
    point, whichever language it was typed in. `names` are the project's
    rows, so a name holding one of those words is never respelt. English
    typed in English comes back exactly as typed."""
    return _respelt_formula(text, names, english=True)


def display_formula(stored, names=()):
    """A stored Calculation cell as this run's language shows it: `resto`,
    `tamaño de lote`, `% de` and a decimal comma in Spanish; in English,
    the text exactly as stored. Where the shown words would read back as
    something else (a row called `tamaño de lote`), the stored text is
    shown."""
    if wording.LANGUAGE == 'en' or not isinstance(stored, str):
        return stored
    shown = _respelt_formula(stored, names, english=False)
    if _formula_meaning(shown, names) != _formula_meaning(stored, names):
        return stored
    return shown


def _formula_meaning(text, names):
    """What a cell says, whatever the spelling of its built-in words: the
    rest, or its tokens with names, numbers and anything unread kept."""
    body = text.strip()[1:]
    if _is_rest_word(body):
        return ('REST',)
    return tuple((kind, value if kind in ('NAME', 'NUMBER', 'WORD', 'CHAR')
                  else None)
                 for kind, value, _, _ in _scan_formula(body, names,
                                                        lenient=True))


class _FormulaParser:
    """expr := term (('+'|'−') term)* · term := factor (('×'|'÷') factor |
    '%' 'of' factor)* · factor := ['−'] (number | name | 'batch size' |
    '(' expr ')') — the grammar in task-1-brief.md, read over the token
    list _tokenize_formula produced, plus the percentage the Limits box
    above the grid writes the same idea in."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def _peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return (None, None)

    def _advance(self):
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self):
        value = self._expr()
        if self.pos != len(self.tokens):
            raise FormulaError(wording.FORMULA_UNREADABLE)
        return value

    def _expr(self):
        value = self._term()
        while self._peek()[0] in ('+', '-'):
            op, _ = self._advance()
            rhs = self._term()
            value = value + rhs if op == '+' else value - rhs
        return value

    def _term(self):
        value = self._factor()
        while self._peek()[0] in ('*', '/', '%'):
            op, _ = self._advance()
            if op == '%':
                # 'N % of X' is 'X × N/100'. It binds like a multiplication
                # because that is what it is, and the number has to be a
                # plain one for the same reason a multiplier does.
                if self._peek()[0] != 'OF':
                    raise FormulaError(wording.FORMULA_UNREADABLE)
                self._advance()
                rhs = self._factor()
                if not value.is_constant():
                    raise FormulaError(wording.FORMULA_TWO_AMOUNTS)
                value = rhs.scaled(value.const / 100.0)
                continue
            rhs = self._factor()
            if op == '*':
                if value.is_constant():
                    value = rhs.scaled(value.const)
                elif rhs.is_constant():
                    value = value.scaled(rhs.const)
                else:
                    raise FormulaError(wording.FORMULA_TWO_AMOUNTS)
            else:
                if not rhs.is_constant():
                    raise FormulaError(wording.FORMULA_DIVIDE_BY_AMOUNT)
                if rhs.const == 0:
                    raise FormulaError(wording.FORMULA_DIVIDE_BY_ZERO)
                value = value.scaled(1.0 / rhs.const)
        return value

    def _factor(self):
        negate = False
        if self._peek()[0] == '-':
            negate = True
            self._advance()
        kind, val = self._peek()
        if kind == 'NUMBER':
            self._advance()
            value = LinearForm(const=val)
        elif kind == 'NAME':
            self._advance()
            value = LinearForm(terms={val: 1.0})
        elif kind == 'BATCH_SIZE':
            self._advance()
            value = LinearForm(batch=1.0)
        elif kind == '(':
            self._advance()
            value = self._expr()
            if self._peek()[0] != ')':
                raise FormulaError(wording.FORMULA_UNREADABLE)
            self._advance()
        else:
            raise FormulaError(wording.FORMULA_UNREADABLE)
        return value.scaled(-1) if negate else value


def parse_formula(text, names, has_batch_size):
    """Read a Formula cell's text and return the LinearForm it means.

    `names` are every OTHER row's name this formula may reference (an
    ingredient or a process setting; not the row the formula is on, which
    is not this function's business to know). `has_batch_size` says
    whether the project has a default batch size for 'batch size' to mean;
    without one that token is refused here, at the cell, rather than left
    for a later screen to trip over.

    Raises FormulaError(sentence) — one sentence, worded in wording.py —
    the moment the text cannot be read as this grammar:

        expr := term (('+'|'−') term)*
        term := factor (('×'|'÷') factor | '%' 'of' factor)*
        factor := ['−'] (number | name | 'batch size' | '(' expr ')')

    '= rest' (wording.REST_TOKEN, case-insensitive, alone in the cell) is
    the one exception: not an expression at all, but the balance of the
    batch size, returned as LinearForm(rest=True). Combined with anything
    else, 'rest' is refused rather than read as an unknown name."""
    if not isinstance(text, str):
        raise FormulaError(wording.FORMULA_UNREADABLE)
    if not text.strip().startswith('='):
        # One character short of a good rule is not gibberish, and the
        # generic sentence never said which character was missing.
        raise FormulaError(wording.RULE_NEEDS_EQUALS)
    body = text.strip()[1:]
    if _is_rest_word(body):
        return LinearForm(rest=True)
    tokens = _tokenize_formula(body, names, has_batch_size)
    return _FormulaParser(tokens).parse()


def formula_is_rest(text):
    """True when this cell says '= rest' and nothing else.

    Through the parser, never a string compare: '=rest', '= REST' and
    '=  rest ' are all the same cell to parse_formula, and every reader of
    a Formula cell — the grid, the CSV loader, the Set-up sheet — has to
    agree with it or a project loads with half the app thinking it has a
    rest row and half thinking it has none. `names` is empty on purpose:
    '= rest' is decided before a single name is looked up, and anything
    else is not the rest whatever it reads."""
    try:
        return parse_formula(text, (), True).rest
    except FormulaError:
        return False


def _amount(value):
    """One cell of a formulation as a number: a blank, a missing row or a
    value that is not a number at all counts as nothing. A formula reads
    the other rows through this, so one odd cell cannot break a whole
    round."""
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _renamed_in_formula(text, renames, names):
    """`text` with every row `renames` moves rewritten, and every other name
    in it left exactly as it was.

    `renames` is the whole {old name: new name} map of one save, applied in
    ONE pass: each name in the cell is looked up once, in the spelling the
    project had when the cell was typed, and the answer is written straight
    out. Applying them one after another would read the second rename
    against the text the first one just wrote, so a chain (Sugar→Butter,
    Flour→Sugar) would rewrite the Butter it had only just produced.

    Longest name first, the same order the tokenizer reads them in, so
    renaming Cream in a project that also has Cream cheese leaves the
    longer row alone. Capitals are ignored on the way in and the new name
    is written as the project spells it."""
    known = sorted({n for n in names if n}, key=len, reverse=True)
    moves = {str(old).lower(): new for old, new in (renames or {}).items()}
    if not known or not moves:
        return text
    pattern = re.compile("|".join(re.escape(n) for n in known), re.I)
    out, at = [], 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if start < at:
            continue
        if ((start and text[start - 1].isalnum())
                or (end < len(text) and text[end].isalnum())):
            continue
        out.append(text[at:start])
        out.append(moves.get(match.group().lower(), match.group()))
        at = end
    out.append(text[at:])
    return "".join(out)


# How many results the cold start spreads across the allowed amounts before
# the model starts aiming, and how large a change — as a fraction of a
# variable's own allowed range — still counts as staying close to the best.
COLD_START_RUNS = 5

# How narrow a fixed column's recorded history may be before _search_bounds
# stops treating it as a frame at all. Relative to the numbers themselves:
# 175 °C and 0.0001 g are not near each other on one absolute scale.
_FIXED_SPAN_FLOOR = 1e-9

# `tell(batch_no=NO_BATCH)`: this formulation belongs to no batch this
# project generated. None cannot say it — None means "the open batch" — and
# patching batch_history afterwards left the open batch's own total written
# against a formulation made before the project existed.
NO_BATCH = object()
CLOSE_TO_THE_BEST = 0.15
# A suggestion farther than this from every formulation recorded before its
# Round explores (0.8.0 e2e fixes A2, review I3): twice the near cut, so
# the three roles are three, and "balanced" is not left empty by one cut
# used twice. Both cuts are compared with _ROLE_EPS, insights' own _EPS.
FAR_FROM_TESTED = 2 * CLOSE_TO_THE_BEST
_ROLE_EPS = 1e-9
# How many process settings one what-is-it-trying line names, on its own so
# that a project of eight settings does not bury the amounts under them. The
# ingredients have their own count, which vs_best_text takes as an argument.
SETTINGS_SHOWN = 3


def limit_slack(value):
    """How far an amount may sit past a limit on several rows and still
    meet it: _check_constraints' relative slack, which a sum reached the
    long way round (a share at a time) needs. The limit's shown number
    (limit_number) is held to the same slack, so the two cannot disagree."""
    return 1e-6 * (1.0 + abs(float(value)))


def limit_number(value):
    """A limit's number as the screens and sheets write it: to at most 2
    decimals, as the tables show amounts ('98.7', '0.65'), when that short
    number is one the limit check itself accepts (limit_slack); otherwise
    the 'g' form (the yogurt pilot's 98.69051 reads 98.6905: 98.69 is
    0.0005 off, past the check's slack, and a batch adding to it would be
    told it broke the limit it appears to meet), with more digits only
    when even that is too far off."""
    value = float(value)
    candidates = [f"{value:.2f}".rstrip("0").rstrip(".")]
    candidates += [f"{value:.{digits}g}" for digits in range(6, 18)]
    for text in candidates:
        text = "0" if text == "-0" else text
        if abs(float(text) - value) <= limit_slack(float(text)):
            return wording.decimal_mark(text)
    return wording.decimal_mark(repr(value))


def join_unit(text, unit):
    """'6 N', '7/10' — a unit that starts with a slash joins tight, everything
    else takes one space. Every screen goes through this, so a project whose
    panel scores are '/10' never reads '7 /10'."""
    unit = str(unit or "")
    if not unit:
        return str(text)
    return f"{text}{unit}" if unit.startswith("/") else f"{text} {unit}"


def unit_after_number(unit):
    """The unit as it is written after a number. A "/"-style unit (such as
    /10) is shown once, in the measurement's label or column header, so after
    a number it is nothing at all: '5', not '5/10'."""
    unit = str(unit or "")
    return "" if unit.startswith("/") else unit


def _per_unit_text(value, per):
    """'2.5 g fat per 100 g': four significant figures, then the project's
    own per-amount words. The decimal mark is this language's on the number
    only: the unit is the user's text and is never rewritten."""
    return f"{wording.decimal_mark(f'{value:.4g}')} {per}"


def label_with_unit(name, unit):
    """'Firmness (/10)' — the one place a "/"-style unit is written. Every
    other unit rides after its number, so the label stays bare ('Firmness',
    measured '6 N')."""
    unit = str(unit or "")
    return f"{name} ({unit})" if unit.startswith("/") else str(name)


def entry_label(name, unit):
    """'Cook loss (%)' — how a measurement is labelled where the cell beside
    it is EMPTY.

    A blank cell cannot display a unit after its value, so the label is the
    only place the unit can be said, and a bench handed "Cook loss" with
    nothing else on the page writes 18, 0.18 or 18.4 g. Everywhere a number
    is already printed the unit rides after it and label_with_unit above is
    the right one.
    """
    unit = str(unit or "")
    return f"{name} ({unit})" if unit else str(name)


def _fmt_g(value):
    """'20', '57.7' — a number the way the refusals write a size
    (batch_total_text): no trailing zeros."""
    return wording.num(float(value))


def fmt_amount(value, unit="", decimals=2):
    """An amount as prose: '12.50 g', '0.30 g', '' for a missing value.

    Always two decimals. A weighing sheet that mixes '0.3 g', '33.9 g' and
    '11.88 g' cannot be read down the column, and 0.30 g is the precision a
    balance works to. A process setting is not an amount and does not come
    through here: a cook temperature is 180 °C, never 180.00 °C."""
    if value is None:
        return ""
    txt = f"{float(value):.{decimals}f}"
    if float(txt) == 0:
        txt = f"{0.0:.{decimals}f}"     # never '-0.00'
    return join_unit(wording.decimal_mark(txt), unit)


def fmt_setting(value, unit=""):
    """A process setting as prose: '188.49 °C', '180 °C', '' for a missing
    value. A setting is dialled in, not weighed: at most two decimals, and no
    trailing zeros, because 188.494 is a precision no oven dial has and
    180.00 is a precision nobody typed. Every screen that shows a setting —
    the batch table, the printable sheets, the amounts table — goes through
    here, so the three always agree."""
    if value is None:
        return ""
    txt = f"{float(value):.2f}".rstrip("0").rstrip(".")
    if txt in ("", "-0"):
        txt = "0"
    return join_unit(wording.decimal_mark(txt), unit)


def amount_range_placeholder(low, high):
    """'0–60', and just '20' when a row is FIXED. A box whose placeholder
    reads '20–20' asks the reader to work out that the two ends are the same
    number; the one number says it outright."""
    if float(low) == float(high):
        return wording.num(float(low))
    return f"{wording.num(float(low))}–{wording.num(float(high))}"


def outside_message(name, value, low, high, unit, what, tail=""):
    """'Firmness 12 N is outside your range of 0 to 10 N.' — the one builder
    for every out-of-bounds line, so a measurement typed into the grid, one
    read off an uploaded sheet and an amount imported from a file are refused
    in the same words. `what` names the bounds, `tail` is any sentence that
    follows. A "/"-style unit stays off the numbers, as it does everywhere."""
    unit = unit_after_number(unit)
    # A fixed row has one allowed amount, and "0 to 0" said it twice. A
    # Fill to total row may have a Lowest and no Highest.
    if math.isinf(float(high)):
        reach = wording.at_least_text(wording.num(float(low)))
    else:
        reach = (wording.num(float(low)) if float(low) == float(high)
                 else wording.range_text(low, high))
    return (wording.value_outside(
        join_unit(f"{name} {wording.num(float(value))}", unit), what,
        join_unit(reach, unit)) + tail)


def scale_outside_message(name, value, low, high, unit):
    """'Crunch 12 is outside 0–10. Fix it, or raise Scale maximum in Set
    up.' —
    a result typed outside its measurement's scale (Scale minimum to Scale
    maximum). The unit rides after both numbers ('12 N is outside 0–20 N');
    a "/"-style unit, or one that is a word for a score ('score', 'points'),
    is left off: '12 score' does not read."""
    unit = unit_after_number(unit)
    if unit.strip().lower() in either_language("SCORE_WORD_UNITS"):
        unit = ""
    reach = (wording.num(float(low)) if float(low) == float(high)
             else f"{wording.num(float(low))}–{wording.num(float(high))}")
    return wording.outside_scale(name, join_unit(wording.num(float(value)), unit),
                                 join_unit(reach, unit),
                                 above=float(value) > float(high))


def local_date(ts):
    """The date a stored moment fell on where the user is standing. Results
    are stamped in UTC, so slicing the first ten characters off the stamp
    dated a batch recorded at 23:25 as tomorrow."""
    if not isinstance(ts, str) or not ts:
        return ""
    try:
        moment = datetime.fromisoformat(ts)
    except ValueError:
        return ts[:10]
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return wording.date_shown(moment.astimezone())


def number_list(numbers):
    """'1', '1 and 2', '7, 8 and 9'. Lives here because refusals raised by the
    model name formulations too, and ui_helpers already imports from this
    module."""
    items = [str(n) for n in numbers]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + wording.AND_JOIN + items[-1]


# ------------------------------------------------------------------ #
#  0.5.0 · reading an edited grid
#
#  `st.data_editor` hands back a DataFrame: the rows the user left alone,
#  the ones they changed, and the ones they typed on the empty line at the
#  bottom, with no way of telling them apart. GRID_ID is how they are told
#  apart — a hidden column carrying the name each row is filed under today,
#  so a name typed over it is a RENAME of that row and a row that arrives
#  without one is new.
#
#  Every cell is read through the three helpers below, because a grid cell
#  is never quite a value: a number box left empty comes back as NaN, a text
#  box as None or "", and a column the frame does not have at all is simply
#  missing.
# ------------------------------------------------------------------ #
GRID_ID = "_id"


def _grid_frame(data, columns):
    """A grid frame with its rows numbered from 1, so that "Row 3" under the
    grid names the third row the reader can see."""
    frame = pd.DataFrame(data, columns=columns)
    frame.index = pd.RangeIndex(start=1, stop=len(frame) + 1)
    return frame


def _grid_rows(frame):
    """(row number, row) for every row, numbered as the grid shows them —
    by position, never by the frame's own index, which an edited frame may
    have renumbered."""
    return [(i, row) for i, (_, row)
            in enumerate(frame.iterrows(), start=1)]


def _cell(row, column, default=None):
    """One cell, or `default` for one that is empty, missing or NaN."""
    if column not in row:
        return default
    value = row[column]
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    return value


def _text_cell(row, column):
    return str(_cell(row, column, "")).strip()


def _number_cell(row, column):
    """(number, True) for a cell that holds one, (None, True) for an empty
    one, and (None, False) for a cell holding something that is not a number
    at all — which is a refusal, not a blank."""
    value = _cell(row, column)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, True
    if isinstance(value, str) and "," in value and wording.LANGUAGE == "es":
        # The Lowest and Highest text cells show "12,50" in Spanish
        # (_range_cell) and are typed that way.
        number = wording.parse_number(value)
        return number, number is not None
    try:
        return float(value), True
    except (TypeError, ValueError):
        return None, False


def _file_text(row, column, present=True):
    """One text cell of an ingredient file, as the grid would read it: the
    text, stripped, and "" for a blank, a missing column or a NaN."""
    if not present:
        return ""
    value = row.get(column)
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _file_formula(row, present=True):
    """A Calculation cell of an ingredient file, as the grid reads it, with
    the spellings a bench writes for Fill to total read as '= rest' (0.8.0
    e2e fixes B1, review I9): "Fill to total" in any case was refused as
    "Start a calculation with =." Anything else is the cell as typed."""
    text = _file_text(row, wording.FORMULA_LABEL, present)
    if text.lower() in either_language("FILL_TO_TOTAL_IMPORT_ALIASES"):
        return f"= {wording.REST_TOKEN}"
    return text


def _refuse_file_limits(name, row):
    """Refuse, by name, an ordinary row of an ingredient file whose Lowest
    or Highest would load as NaN (03 I8: a blank cell, or an Excel '= rest'
    read as its missing cached value, loaded silently with no limits), and
    one that holds a spreadsheet formula with no value saved (a file
    written by a script). The row's own words, never "row 7"."""
    labels = {'Min': wording.LOWEST_LABEL, 'Max': wording.HIGHEST_LABEL}
    blank = []
    for column, label in labels.items():
        value = row.get(column)
        if isinstance(value, str) and value.strip().startswith('='):
            raise ValueError(wording.import_spreadsheet_formula(name, label, value.strip()))
        if _cell(row, column) is None or (isinstance(value, str) and not value.strip()):
            blank.append(label)
    if blank:
        raise ValueError(wording.import_limits_not_numbers(name, tuple(blank)))


def _file_range(row):
    """(Lowest, Highest) for a row of an ingredient file that carries a
    formula: the two cells when both hold numbers, and (0, 0) when either is
    blank. Dormant on a calculated row, and on the Fill to total row the
    range it is held inside (_held_range) — where (0, 0) means no range of
    its own — so a cell that cannot be read is not worth a refusal here."""
    out = []
    for column in ('Min', 'Max'):
        try:
            out.append(file_number(_file_text(row, column)))
        except (TypeError, ValueError):
            return 0.0, 0.0
    return out[0], out[1]


def _normal_fill(low, high):
    """One Fill to total range, said one way: (None, None) for none. 0 and
    0 is a row given no range of its own (an ingredient file's two zeros, a
    new grid row's), and a Lowest of 0 or less says nothing the floor of
    nothing every calculated row keeps does not already say."""
    if low is not None and low <= 0.0:
        low = None
    if low is None and high == 0.0:
        high = None
    return low, high


def _file_fill_limits(name, row):
    """(Lowest, Highest) of the Fill to total row of an ingredient file,
    None for a blank cell. A cell holding a word ('n/a', the app's own word
    for a calculated row) is read as blank too: before 0.9.0 the two cells
    of this row were never read, and a file that loaded then still does."""
    out = []
    for column in ('Min', 'Max'):
        text = _file_text(row, column)
        try:
            value = file_number(text) if text else None
        except (TypeError, ValueError):
            value = None
        out.append(value if value is None or math.isfinite(value) else None)
    if out[0] is not None and out[1] is not None and out[0] > out[1]:
        raise ValueError(wording.file_lowest_above_highest(name, out[0],
                                                           out[1]))
    return _normal_fill(out[0], out[1])


def _without_the_total(refusals):
    """A _limit_refusals answer less the batch size's own limit. A range
    edit that puts the batch size out of reach is not refused: the size is
    cleared and the screen says so (_sync_formulation_total, reason
    'unreachable'). Only fixing a row is refused for it, as it always was."""
    return {key: message for key, message in refusals.items()
            if key != ('total',)}


def _range_from_cells(row):
    """(Lowest, Highest, whether both cells hold something readable) for one
    row of the ingredients grid.

    The two cells are text now (see _range_cell), so they are read back
    through the same _number_cell every other number on a grid goes through:
    a cell holding anything but a number is still a refusal. The one word
    that is not a refusal is the app's own `worked out`, which is what the
    cells of a formula row say — it reads as no number at all, and a row
    with no formula to work it out from then asks for one."""
    low, low_ok = _number_cell(row, wording.LOWEST_LABEL)
    high, high_ok = _number_cell(row, wording.HIGHEST_LABEL)
    for column, ok in ((wording.LOWEST_LABEL, low_ok),
                       (wording.HIGHEST_LABEL, high_ok)):
        if not ok and _text_cell(row, column) in (wording.WORKED_OUT, wording.CALCULATED_RANGE, wording.OLD_CALCULATED_LABEL, wording.OLD_CALCULATED_RANGE):
            if column == wording.LOWEST_LABEL:
                low, low_ok = None, True
            else:
                high, high_ok = None, True
    return low, high, (low_ok and high_ok)


def _number_cells_refusal(row, columns, values=None):
    """The refusal for number cells that are empty or hold text, naming the
    cells (wording.cells_need_numbers). Message only: whether the row is
    refused is decided by the caller. `values` are what the caller read the
    cells as, where it has already filled a blank in (a calculation rubbed
    out hands the row back its old amounts); a cell is blank when its
    value is None."""
    blank, typed = [], []
    for i, column in enumerate(columns):
        value, ok = _number_cell(row, column)
        text = _text_cell(row, column)
        if not ok and text not in _APP_RANGE_WORDS:
            typed.append((column, text))
        elif (value if values is None else values[i]) is None:
            blank.append(column)
    return wording.cells_need_numbers(blank, typed)


_RANGE_CELLS = (wording.LOWEST_LABEL, wording.HIGHEST_LABEL)
# What the app itself writes into the Lowest and Highest cells of a row
# that is calculated: read as no number, never quoted back as one.
_APP_RANGE_WORDS = (wording.WORKED_OUT, wording.CALCULATED_RANGE,
                    wording.OLD_CALCULATED_LABEL, wording.OLD_CALCULATED_RANGE)


def grid_signature(frame):
    """One comparable value per row, for asking whether a grid still says
    what the project says. Compared cell by cell rather than frame by frame:
    an editor hands back its own dtypes (an int typed into a float column, a
    blank as NaN), and two frames that read the same on screen are not equal
    to pandas."""
    return [tuple(_signature_cell(row.get(column)) for column in frame.columns)
            for _, row in frame.iterrows()]


def _signature_cell(value):
    """One cell, as the thing it means: a blank, a number, or text."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return value
    try:
        return round(float(value), 9)
    except (TypeError, ValueError):
        return str(value).strip()


def _grid_ids(frame):
    return [_text_cell(row, GRID_ID) for _, row in frame.iterrows()]


def _made_as_cell(row):
    """The `Made as` cell as an answer: "" for the ordinary case, however it
    was written. `bought in` is the word the select shows for a row that is
    not a pre-mix, and a file may leave the cell empty for the same thing."""
    text = _text_cell(row, wording.MADE_AS_LABEL)
    if text.strip().lower() in {*(w.lower() for w in wording.accepted("PREMIX_MADE_AS_BOUGHT_IN")), wording.OLD_SINGLE_MODE}:
        return ""
    return text


def _row_is_blank(row):
    """True for the empty line at the bottom of a dynamic grid, clicked and
    then left alone. It is not an addition and it is not an error.

    A row that carries an `_id` is never blank however empty its cells look:
    it is a row of the project with its visible answers rubbed out, and
    skipping it would have taken it off the grid — a deletion, applied with
    no question asked and no copy kept. It falls through to the row reader
    and is refused there for having no name."""
    if _text_cell(row, GRID_ID):
        return False
    return not any(str(_cell(row, c, "")).strip() for c in row.index
                   if c != GRID_ID
                   and not (c == wording.MADE_AS_LABEL
                            and not _made_as_cell(row)))


def _share_to_total(free, room_of, need):
    """`free` moved so that it adds up to `need`, every part of it kept
    between 0 and its own `room_of`.

    The correction is shared out in proportion to what each part can still
    take, which is what stops an amount pinned at its end from swallowing
    it and the loop from stalling. The numbers are contributions to the
    total, not amounts: the caller works in what each part of an amount is
    WORTH and divides the coefficient back out afterwards.
    """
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


def _rename_order(rows):
    """The order to write the existing rows in so that no rename ever lands
    on a name another row is still wearing.

    Renaming A to B while B is still on the grid under another row is only
    safe once B has moved out of the way. Anything whose target is free goes
    first, which frees more names, and so on. What is left when nothing can
    move is a swap — A to B and B to A — and that is handed back to be
    refused by name rather than half-applied.
    """
    pending = [(row_no, spec) for row_no, spec in rows
               if spec['id'] is not None]
    held = {spec['id'] for _, spec in pending}
    order = []
    while pending:
        movable = [item for item in pending
                   if item[1]['name'] not in (held - {item[1]['id']})]
        if not movable:
            return order, pending[0]
        for item in movable:
            order.append(item[0])
            held.discard(item[1]['id'])
            held.add(item[1]['name'])
            pending.remove(item)
    return order, None


def _proposed_variable(spec):
    """One row of the finished grid as a variable dict, for the feasibility
    question. A copy: the real row is not touched until the answer is in."""
    var = dict(spec['var']) if spec['var'] is not None else {
        'type': 'continuous'}
    var['name'] = spec['name']
    var['category'] = spec['category']
    var['bounds'] = (float(spec['low']), float(spec['high']))
    var['type'] = var.get('type', 'continuous')
    var['unit'] = spec['unit']
    # As typed, not as stored: this copy is what a question about the
    # finished grid — a loop, a formula that can never be a real amount — is
    # asked against, and the cell the reader just edited is the answer.
    var['formula'] = spec['formula']
    var['balance'] = spec['balance']
    if spec['balance'] and spec.get('fill') is not None:
        var['fill_limits'] = list(spec['fill'])
    return var


def _kind_label(var):
    """The Type cell's word for a row: Ingredient or Process setting."""
    return (wording.KIND_SETTING if var.get('category', 'ingredient') == 'process'
            else wording.KIND_INGREDIENT)


def _duplicate_name_errors(rows):
    """Two rows of one grid wearing one name, blamed on the row that MOVED.

    One name, one thing: two rows with the same name are two columns of one
    name on every table in the app, and a second spelling of it is the same
    collision under another face. Which row to say it against is the whole
    question — the reader typed into one of them, and blaming the other asks
    them to fix a row they never touched. The row that moved is the one
    whose Name no longer matches the identity it arrived with; when both
    moved (or both are new) the later one is the one they just typed.
    """
    errors = []
    first = {}
    for row_no, spec in rows:
        lowered = spec['name'].lower()
        twin = first.get(lowered)
        if twin is None:
            first[lowered] = (row_no, spec)
            continue
        blamed, other = (twin, spec) if _row_moved(twin[1]) and not _row_moved(
            spec) else ((row_no, spec), twin[1])
        if other['name'] != blamed[1]['name']:
            message = wording.name_differs_only_by_case(other['name'])
        elif _row_moved(other):
            # Neither row is a saved one under this name: "already the name
            # of an ingredient" pointed at an ingredient the project does
            # not have yet.
            message = wording.name_on_two_rows(other['name'])
        else:
            message = _name_taken_message(other['name'],
                                          blamed[1]['category'])
        errors.append((blamed[0], message))
    return errors


def _row_moved(spec):
    """True when this row's name is not the one it arrived under — a rename,
    or a row typed on the empty line at the bottom."""
    return spec['id'] is None or spec['id'] != spec['name']


def _formula_after_renames(text, renames, spelled):
    """One formula cell with every name this save is renaming rewritten,
    and everything else left exactly as it was.

    The cell was typed against the names the project had when it was
    written, so a rename of a row it names leaves it spelling a row that no
    longer exists. rename_variable rewrites it after the fact through the
    same _renamed_in_formula; this is the same answer BEFORE the save, so
    the grid never refuses an untouched cell for a row the reader can see.

    Every rename of the save at once, read against the spelling the project
    had before any of them landed: a chain (Sugar→Butter, Flour→Sugar) means
    what it says on the grid the reader is looking at, not what one pass
    would leave for the next to read.
    """
    return _renamed_in_formula(text, renames, spelled)


def _formula_cell_moved(spec):
    """True when this row's Formula cell says something different from what
    the project has filed under it — a formula given, changed or rubbed
    out. A rename written into an untouched cell is not a change, and a new
    row that arrives without one has not changed anything either."""
    was = (("", False) if spec['var'] is None
           else (str(spec['var'].get('formula') or ""),
                 bool(spec['var'].get('balance'))))
    return was != (spec.get('formula_typed', spec['formula']),
                   spec['balance'])


def _renames(rows):
    """{old name: new name} for the rows of a finished grid that moved."""
    return {spec['id']: spec['name'] for _, spec in rows
            if spec['id'] and spec['id'] != spec['name']}


def _limits_over(limits, names, renamed=None, deleted=()):
    """The amount limits that would survive the finished grid: one that has
    lost an ingredient is pruned, one whose ingredients were renamed is
    rewritten (rename_variable does exactly that), and the total's own limit
    is over whatever the ingredient list now is.

    `deleted` is applied FIRST, which is the order the save itself keeps. A
    limit on a Salt this save deletes is gone; without that step, a Water
    renamed to Salt in the same save would have left the limit reading as a
    limit on the new row."""
    renamed, gone = renamed or {}, set(deleted)
    kept = []
    for qc in limits:
        if qc.get('source') == 'formulation_total':
            kept.append(dict(qc, ingredients=list(names)))
            continue
        if any(n in gone for n in qc['ingredients']):
            continue
        moved = [renamed.get(n, n) for n in qc['ingredients']]
        if all(n in names for n in moved):
            kept.append(dict(qc, ingredients=moved))
    return kept


def _properties_over(properties, renamed, deleted=()):
    """An ingredient's property figures follow its name, as rename_variable
    moves them. Without this a row renamed in the same save reads as having
    no figure for anything, and a property limit looks broken when it is
    not.

    The deleted rows go first, for the same reason and in the same order the
    save keeps: delete Salt and rename Water to Salt, and mapping the two
    together would have given the new Salt the old one's figures — or, worse,
    whichever of the two the dict happened to write last."""
    gone = set(deleted)
    return {renamed.get(name, name): values
            for name, values in (properties or {}).items()
            if name not in gone}


def _what_moved(before, after):
    """Which part of a grid row changed, as a set of "unit", "supplier" and
    "other".

    They are kept apart because they cost different things. "other" — the
    allowed amounts, the type, a setting's baseline — is a change to the
    question the model is being asked, and retires the open round. A unit is
    how a number is written, not the number, and has a sentence of its own
    to say. A vendor and an SKU are printed on the sheets and read by
    nothing. A FORMULA is "other": the row leaves the search vector, so what
    the model is being asked is a different question. The row's NAME is not
    in here at all: a rename goes through rename_variable, which moves
    everything filed under it.
    """
    if before == after:
        return set()
    if before is None:
        return {'other'}                 # a row that was not there before
    moved = set()
    if before[3] != after[3]:
        moved.add('unit')
    if before[4:6] != after[4:6]:
        moved.add('supplier')
    if (before[1], before[2], before[6:]) != (after[1], after[2],
                                             after[6:]):
        moved.add('other')
    return moved


# A share on the grid is shown and typed to one decimal: anything closer
# to what was shown than this is the same share handed back, not a typed
# one (final review M-7).
SHARE_TOLERANCE = 0.005


def _shares_moved(typed, final):
    """True when the column on screen will not come back holding what was
    typed into it."""
    return any(abs(float(typed[name]) - float(final.get(name, 0)))
               > 0.5 for name in typed)


# The refusals the grid has to give BEFORE it writes anything, so they are
# written once and raised from two places: the model path that discovers
# them after the fact, and the grid's own validation pass.
LAST_VARYING_ROW_ERROR = wording.LAST_VARYING_ROW_ERROR
AMOUNTS_MISSING_DELETE_ERROR = wording.AMOUNTS_MISSING_DELETE_ERROR


# Every sentence below is wording's; these names are what the rest of this
# file already reads them by.
_reserved_name_message = wording.reserved_name_message
_name_taken_message = wording.name_taken_by_variable
_target_outside_message = wording.target_outside_message
_baseline_outside_message = wording.baseline_outside_message
LOWEST_ABOVE_HIGHEST_ERROR = wording.LOWEST_ABOVE_HIGHEST_ERROR
RANGE_ENDS_ERROR = wording.RANGE_ENDS_ERROR
TARGET_REQUIRED_ERROR = wording.TARGET_REQUIRED_ERROR


def _objective_scoring_state(obj):
    """The fields that feed closeness. A change to any of them recalculates
    every overall score already stored, which is what decides whether a save
    keeps a copy first and says it recalculated."""
    return (obj['goal'],
            None if obj.get('target') is None else float(obj['target']),
            float(obj.get('min_val', 0.0)), float(obj.get('max_val', 10.0)))


def _objective_state(obj):
    """Everything one row of the measurements grid says about a measurement,
    as one comparable value — the share apart, which is set for the column
    as a whole. The unit is in here and NOT in the scoring state above: it
    is how a number is written, not the number."""
    return _objective_scoring_state(obj) + (str(obj.get('unit', "") or ""),)


def _used_ingredient_message(name, numbers):
    return wording.ingredient_was_used(name, number_list(numbers),
                                       many=len(numbers) != 1)


def goal_text(obj):
    """'Target 6 N', 'Higher is better', 'Lower is better' — what a good
    number looks like, in ONE rendering.

    It was written three ways for one cell: 'Hit a target' beside a Target
    of 6 on the grid, 'Target 6' in the Results table, and 'target 6' in
    lower case on the round sheets and the record-results labels. A bench
    worker holding the sheet and a scientist reading Results were reading
    the same fact in different words and different case. A '/10' rides on
    the measurement's own name instead of on every number in its row.
    """
    if obj.get('goal') == 'target' and obj.get('target') is not None:
        return join_unit(wording.target_value(obj['target']),
                         unit_after_number(obj.get('unit')))
    return wording.GOAL_LABELS.get(obj.get('goal'),
                                   wording.GOAL_LABELS['max'])


# The old name for the same sentence, kept because three screens and two
# sheets already ask for it by this one.
goal_line = goal_text


def measurement_range_text(obj):
    """'0 to 10 N' — the Range cell, in the measurement's own unit."""
    return join_unit(wording.range_text(obj['min_val'], obj['max_val']),
                     unit_after_number(obj.get('unit')))


# --------------------------------------------------------------------- #
#  The workbook: what the bench carries away from the screen.
# --------------------------------------------------------------------- #
# What an uploaded workbook came back with. The frame is the rows
# parse_batch_results reads, and beside it travel the two things a sheet
# says that are not results: the amounts somebody wrote in the Actual
# cells, and the lot numbers, which belong to the round rather than to any
# one formulation. They are not columns of the frame — its columns are the
# shape the parser reads, and a lot number is not a result — and they are
# not smuggled on the frame either: something that has to survive a trip
# through session state should be visible in the signature that hands it
# over.
UploadedWorkbook = namedtuple("UploadedWorkbook", ["frame", "actual", "lots", "bench_records", "custom_records"],
                              defaults=(None, None))


def uploaded_parts(upload):
    """(rows, what was weighed, the lots) out of whatever the upload step
    left behind. A comma-separated file — and a frame put straight into the
    app's own state — carries the rows and nothing else."""
    if isinstance(upload, UploadedWorkbook):
        return upload.frame, dict(upload.actual or {}), dict(upload.lots or {})
    return upload, {}, {}

# What a browser is told a workbook is. Not screen text: the one string
# every download button hands to Streamlit.
WORKBOOK_MIME = ("application/vnd.openxmlformats-officedocument"
                 ".spreadsheetml.sheet")

_BOLD = Font(bold=True)
_TITLE_FONT = Font(bold=True, size=14)
# A cell to write in is a box on paper. Nothing on a sheet is a run of
# typed underscores: a rule drawn by the spreadsheet stays straight.
_THIN = Side(style="thin", color="FF999999")
_WRITE_IN = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_TWO_DP = "0.00"
_ONE_DP = "0.0"
# The one shade a write-in cell wears, on every sheet of every workbook.
# The sheets are protected, so the shading is the only thing that says in
# advance which cells will take a number: a technician who finds out by
# being refused has already lost the line they were typing.
_WRITE_IN_FILL = PatternFill("solid", fgColor="FFF2CC")
# Vendor and SKU are printed, never read. On a formulation page they sit
# under the ingredient's own name in this grey, so the name stays the
# thing the eye lands on.
_QUIET_FONT = Font(color="FF808080", size=9)
# Unlocked, for the cells the app will read back. Locked is openpyxl's
# default, so every other cell is already closed once the sheet is
# protected.
_UNLOCKED = Protection(locked=False)


# What a technician's tick looks like once a spreadsheet has read it: a
# cross, a tick, a letter, TRUE. A cell holding 0, "no" or "false" is
# somebody answering the question rather than leaving it blank — and so is
# the empty box the sheet prints into that cell, which is what an untouched
# Not scored cell comes back holding.
_NOT_TICKED = {"", "0", "0.0", "no", "n", "false", "none", "-",
               wording.TICK_BOX}


def _is_ticked(value):
    """True when the Not scored box on a sheet has been marked."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() not in _NOT_TICKED


_log = logging.getLogger(__name__)


def _damaged(detail):
    """The ValueError a copy that cannot be opened is refused with, and the
    one place its reason is written down.

    ONE sentence reaches the screen. The old refusals named the stored
    field — "This copy's 'recipe_history' section has the wrong shape." —
    which is four of the words the app retired, programmer punctuation and
    a shape, shown to a food scientist whose saved copy will not open. The
    detail is what an engineer reading the log needs, and it is the only
    place it belongs.
    """
    _log.warning("saved copy refused: %s", detail)
    return ValueError(wording.COPY_DAMAGED)


def _as_number(value):
    """A cell the screen wrote as text, back as the number it holds — or
    None when it is a word. The pre-mix grids carry a share as a float and a
    weighed part's two amounts as '0.00' strings, because a grid column that
    may hold `sum of its parts` cannot be a number column; the sheet has no
    such trouble and prints one kind of cell per column."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return None if isinstance(value, float) and np.isnan(value) else float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _write_cell(sheet, row, column, value, bold=False, fill=None,
                number_format=None, border=False, wrap=False):
    """One cell, with the furniture the sheets use over and over."""
    cell = sheet.cell(row=row, column=column, value=value)
    if bold:
        cell.font = _BOLD
    if fill is not None:
        cell.fill = fill
    if number_format is not None:
        cell.number_format = number_format
    if border:
        cell.border = _WRITE_IN
    if wrap:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    return cell


def _write_in_cell(sheet, row, column, value=None, wrap=False):
    """A cell the bench fills in: boxed, shaded and unlocked, so it is the
    one kind of cell a protected sheet still takes a number in. Every cell
    written this way is a cell the upload reads back, and no other cell is
    unlocked — the sheet is closed exactly where the app is deaf."""
    cell = _write_cell(sheet, row, column, value, fill=_WRITE_IN_FILL,
                       border=True, wrap=wrap)
    cell.protection = _UNLOCKED
    return cell


def _write_banner(sheet, row, column, text, last_column):
    """One line of instruction across the width of the sheet: merged,
    wrapped and given the room its second line needs. Left in a single
    column it is cut off at the print edge, and an instruction the printed
    page ends halfway through is worse than none."""
    cell = _write_cell(sheet, row, column, text, wrap=True)
    if last_column > column:
        sheet.merge_cells(start_row=row, start_column=column,
                          end_row=row, end_column=last_column)
    sheet.row_dimensions[row].height = max(30, 15 * (math.ceil(len(text) / 60) + 1))
    return cell


def _protect(sheet):
    """Lock the sheet around its write-in cells. A summary sheet whose
    amounts were overtyped on the way to the bench came back as results for
    a formulation the app had never suggested, and nothing in the file said
    so."""
    sheet.protection.sheet = True
    return sheet


def _set_widths(sheet, widths):
    for i, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(i)].width = width


def _fit_to_page(sheet, last_row, last_column, landscape=False):
    """One page wide, portrait unless the batch is too wide for it. A sheet
    that prints its last two ingredients on a second page is a sheet the
    bench weighs out wrong."""
    sheet.page_setup.orientation = ("landscape" if landscape else "portrait")
    sheet.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0 if landscape else 1
    sheet.print_area = f"A1:{get_column_letter(max(1, last_column))}{max(1, last_row)}"


def _write_frame(sheet, frame, two_decimals=(), freeze=True, title=None,
                 note=None):
    """A DataFrame onto a sheet: bold headers, the values below, columns as
    wide as their longest cell, and two decimals on the columns that hold
    amounts — a downloaded 11.875 beside a screen that says 11.88 reads as a
    third number.

    `title` puts one line above the header, saying what the table is, and
    `note` a second under it — which on these sheets is the line saying the
    app does not read this one back."""
    columns = list(frame.columns)
    widest = [len(str(name)) for name in columns]
    top = 1 if title is None else 2
    if title is not None:
        _write_cell(sheet, 1, 1, title).font = _TITLE_FONT
    if note is not None:
        # Beside the title, not above the header: the header row is where
        # every reader of this sheet — the eye and the parser alike — looks
        # for the column names.
        _write_cell(sheet, 1, 2, note)
    for c, name in enumerate(columns, start=1):
        _write_cell(sheet, top, c, str(name), bold=True)
    for r, (_, row) in enumerate(frame.iterrows(), start=top + 1):
        for c, name in enumerate(columns, start=1):
            value = row[name]
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            if isinstance(value, (np.integer,)):
                value = int(value)
            elif isinstance(value, (np.floating,)):
                value = float(value)
            widest[c - 1] = max(widest[c - 1], len(str(value)))
            _write_cell(sheet, r, c, value,
                        number_format=(_TWO_DP if name in two_decimals
                                       else None))
    # Four characters of padding, and never wider than a column a reader can
    # take in: a note of three sentences would otherwise push everything
    # after it off the page.
    _set_widths(sheet, [min(60, max(10, width + 4)) for width in widest])
    if freeze and columns:
        sheet.freeze_panes = f"A{top + 1}"
    return sheet


def _keep_text_cells(book):
    """Every cell of a download stays the text the app wrote. openpyxl
    makes any text that starts with = a formula, so a name, note or record
    typed as "=1+1" or '=HYPERLINK("x")' would run in Excel (or show
    #NAME?); and a Calculation such as "= rest" is the app's own notation,
    never Excel's. The app writes no spreadsheet formulas of its own, so
    every formula cell here is such a text: it is written as a string, its
    visible text unchanged. Cells that are text already are left alone, so
    a workbook with no such text is byte for byte what it was."""
    for sheet in book.worksheets:
        # The cells written, only: iter_rows() would add an empty cell (and
        # an empty <row>) at every gap, changing the file.
        for cell in list(sheet._cells.values()):
            if cell.data_type == "f" and isinstance(cell.value, str):
                cell.data_type = "s"


def frame_workbook(sheets):
    """One workbook from {sheet name: DataFrame}. The ingredients template
    goes out this way, so the file a project starts from is the same kind of
    file every other download is."""
    book = Workbook()
    first = True
    for name, frame in sheets.items():
        sheet = book.active if first else book.create_sheet()
        sheet.title = name
        _write_frame(sheet, frame)
        first = False
    _keep_text_cells(book)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


_TEMPLATE_HEADERS = ("NAME_LABEL", "LOWEST_LABEL", "HIGHEST_LABEL", "UNIT_LABEL",
                     "TYPE_LABEL", "FORMULA_LABEL", "PART_OF_LABEL",
                     "MADE_AS_LABEL", "PREMIX_SHARE_LABEL", "PREMIX_LABEL",
                     "BASELINE_LABEL", "VENDOR_LABEL", "SKU_LABEL")


def ingredients_template_workbook(path):
    """The ingredients template as a workbook: the column headers and ONE
    example row, in the shape the uploader reads back. One file to fill in
    and hand back, rather than a comma-separated file to be talked through a
    spreadsheet's import dialog.

    One row, not eight. A file arriving with a full ingredient list already
    in it is an export, and the reader who downloaded a "template" then has
    to work out which lines are theirs and which the app's."""
    frame = pd.read_csv(path).rename(columns={"Rule": wording.FORMULA_LABEL,
                                            "Formula": wording.FORMULA_LABEL,
                                            wording.OLD_COMPOSITION_LABEL: wording.PREMIX_SHARE_LABEL,
                                            wording.OLD_MADE_AS_LABEL: wording.MADE_AS_LABEL})
    # The shipped file is headed in English; the template goes out in this
    # run's words (Nombre, Mínimo, … in Spanish). The other columns are the
    # file's own property names, user data, and stay as written.
    frame = frame.rename(columns={
        word: getattr(wording, name)
        for name in _TEMPLATE_HEADERS for word in wording.accepted(name)[1:]
        if getattr(wording, name) not in frame})
    # A file written before the column was renamed still reads (the loader
    # accepts both spellings; so does the template it hands out).
    if wording.PREMIX_LABEL in frame and wording.PART_OF_LABEL not in frame:
        frame = frame.rename(columns={wording.PREMIX_LABEL:
                                      wording.PART_OF_LABEL})
    if wording.MADE_AS_LABEL in frame:
        # The one example row is an ordinary row of the list: not a pre-mix,
        # not a PART of one (a part has a Part of cell and no range of its
        # own), and not a worked-out row, whose Lowest and Highest do not
        # apply. The pre-mix columns STAY, empty, because a reader who
        # downloads the template can learn the shape no other way.
        ordinary = frame[wording.MADE_AS_LABEL].fillna("").eq("")
        ordinary &= frame[wording.LOWEST_LABEL].notna()
        if wording.PART_OF_LABEL in frame:
            ordinary &= frame[wording.PART_OF_LABEL].fillna("").eq("")
        if wording.FORMULA_LABEL in frame:
            ordinary &= frame[wording.FORMULA_LABEL].fillna("").eq("")
        # A file of nothing but pre-mixes and their parts still owes a
        # template a row: the columns are what the reader came for, and an
        # empty sheet teaches nothing.
        if ordinary.any():
            frame = frame[ordinary].copy()
        else:
            frame = frame.head(1).copy()
        for column in (wording.PART_OF_LABEL, wording.MADE_AS_LABEL,
                       wording.PREMIX_SHARE_LABEL):
            if column in frame:
                frame[column] = ""
    first = [wording.NAME_LABEL, wording.LOWEST_LABEL,
             wording.HIGHEST_LABEL, wording.UNIT_LABEL]
    frame = frame[first + [c for c in frame.columns if c not in first]]
    return frame_workbook({wording.INGREDIENTS_SHEET: frame.head(1)})


# --------------------------------------------------------------------------- #
#  Expert-selectable BO hyperparameters (optional "arm 3").
#  bo_config == None  =>  library defaults, i.e. byte-identical to the standard
#  non-adaptive arm. A validated dict swaps in the expert's chosen kernel /
#  lengthscale prior / noise handling / acquisition. Chosen ONCE at project
#  start (not per iteration): the GP's lengthscale/noise VALUES still refit from
#  data each iteration via MLE; only the structural config is fixed a priori.
# --------------------------------------------------------------------------- #
# The same four lists the expert boxes on Set up offer, read from wording so
# a value the screen can pick can never be one the loader refuses.
_KERNELS = set(wording.KERNEL_OPTIONS)
_LENGTHSCALE = set(wording.LENGTHSCALE_PRIOR_OPTIONS)
_NOISE = set(wording.NOISE_OPTIONS)
_ACQ = set(wording.ACQUISITION_OPTIONS)
_LS_PRIORS = {"default": (3.0, 6.0), "long": (3.0, 1.0), "short": (3.0, 12.0)}
DEFAULT_BO_CONFIG = {
    "kernel": "matern52", "lengthscale_prior": "default",
    "noise": "default", "acquisition": "qlognei",
}


def validate_bo_config(spec):
    """Coerce a raw config dict to valid values. Returns None for an empty/None
    spec (None => library defaults, identical to the standard arm)."""
    if not spec:
        return None

    def pick(key, allowed, default):
        v = str(spec.get(key, default)).strip().lower()
        return v if v in allowed else default

    return {
        "kernel": pick("kernel", _KERNELS, "matern52"),
        "lengthscale_prior": pick("lengthscale_prior", _LENGTHSCALE, "default"),
        "noise": pick("noise", _NOISE, "default"),
        "acquisition": pick("acquisition", _ACQ, "qlognei"),
    }


def _build_covar(cfg, dim):
    kernel = cfg.get("kernel", "matern52")
    if kernel in ("matern52", "matern32"):
        nu = 2.5 if kernel == "matern52" else 1.5
        conc, rate = _LS_PRIORS.get(cfg.get("lengthscale_prior", "default"), _LS_PRIORS["default"])
        base = MaternKernel(nu=nu, ard_num_dims=dim, lengthscale_prior=GammaPrior(conc, rate))
    elif kernel == "rbf":
        conc, rate = _LS_PRIORS.get(cfg.get("lengthscale_prior", "default"), _LS_PRIORS["default"])
        base = RBFKernel(ard_num_dims=dim, lengthscale_prior=GammaPrior(conc, rate))
    elif kernel == "linear":
        base = LinearKernel()
    elif kernel == "poly2":
        base = PolynomialKernel(power=2)
    else:
        base = MaternKernel(nu=2.5, ard_num_dims=dim)
    return ScaleKernel(base)


# Two restarts of the acquisition optimiser whose values agree to this
# relative tolerance are the same quality of suggestion. Which one is
# suggested is decided by the candidates themselves, compared rounded to
# ACQ_TIE_DECIMALS (normalised units), never by the last bits of a float:
# Windows rounds those differently from the Mac (0.9.0).
ACQ_TIE_RTOL = 1e-4
ACQ_TIE_DECIMALS = 3

# The acquisition optimiser's effort for every suggestion: restarts, and the
# raw samples the restarts start from (_top_starts takes the best
# ACQ_RESTARTS of them, so ACQ_RAW_SAMPLES must be at least ACQ_RESTARTS).
# The NeurIPS paper's EGBO runs used 10 x 512, and the web app adopted it in
# ce28d02 (the 20 x 1024 before it was ~2.6x slower with no tested benefit).
ACQ_RESTARTS = 10
ACQ_RAW_SAMPLES = 512


def _escape_csv_text(cell):
    """A text cell a spreadsheet would run as a formula (it starts with
    = + - @ tab or CR) gets a leading '. A text that parses as a negative
    number ("-1.5") is left alone, so it stays a number when imported back;
    "+1" is escaped all the same (it is a formula to a spreadsheet)."""
    if isinstance(cell, str) and cell[:1] in ("=", "+", "-", "@", "\t", "\r"):
        if cell[0] == "-":
            try:
                float(cell)
                return cell
            except ValueError:
                pass
        return "'" + cell
    return cell


def _pick_restart(candidates, values):
    """The restart a suggestion is taken from: of those within ACQ_TIE_RTOL
    of the best value (a floor of 1 in absolute terms, for log values near
    zero), the lexicographically smallest candidate."""
    # A NaN value is the worst a restart can be (never the best, never tied);
    # a +inf is the best, and among several the candidates decide.
    values = torch.nan_to_num(values.detach().reshape(-1), nan=-math.inf)
    best = float(values.max())
    if math.isinf(best):
        tied = [j for j in range(len(values)) if float(values[j]) == best]
        if not tied:
            tied = [int(values.argmax())]
    else:
        floor = best - ACQ_TIE_RTOL * max(1.0, abs(best))
        tied = [j for j in range(len(values)) if float(values[j]) >= floor]
    return min(tied, key=lambda j: tuple(
        round(float(x), ACQ_TIE_DECIMALS) for x in candidates[j].reshape(-1)))


def _top_starts(*args, options=None, **kwargs):
    """optimize_acqf's starting points: the best raw samples, not a
    Boltzmann draw among them that a last-bit change could flip."""
    return gen_batch_initial_conditions(
        *args, options={**(options or {}), "topn": True}, **kwargs)


def _generated_totals_from(raw):
    """batch_generated_totals from a saved file: {round: {formulation: sum}},
    anything malformed left out."""
    out = {}
    for k, row in (raw or {}).items() if isinstance(raw, dict) else ():
        try:
            sums = {int(n): float(t) for n, t in (row or {}).items()}
            # Infinity or NaN is a damaged entry too (T1 review M1).
            out[int(k)] = {n: t for n, t in sums.items() if math.isfinite(t)}
        except (TypeError, ValueError, AttributeError, OverflowError):
            continue
    return out


def _generation_records_from(raw):
    """round_generation from a saved file: {round: record}, anything
    malformed left out."""
    out = {}
    for k, record in (raw or {}).items() if isinstance(raw, dict) else ():
        try:
            # Lists, not anything iterable: "123" is not rows 1, 2, 3; and a
            # damaged picks drops the whole record (final review M-4).
            picks = record.get("picks")
            if not isinstance(record["rows"], list) or (
                    picks is not None and not isinstance(picks, list)):
                raise TypeError("rows and picks are lists")
            rec = {"seed": int(record["seed"]),
                   "rows": [int(n) for n in record["rows"]],
                   "n": int(record["n"]), "regime": str(record["regime"]),
                   "key": str(record.get("key") or "")}
            # The numbers ask() issued (T3 I-2), kept when there are any.
            if picks:
                rec["picks"] = [int(n) for n in picks]
            out[int(k)] = rec
        # int(float('inf')) raises OverflowError: a damaged entry, dropped,
        # never a reason to refuse the copy (T1 review M1).
        except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
            continue
    return out


def valid_tasting_noise(value):
    """Final demo (B5): a saved tasting noise as a positive number of
    points, else None (the assumed 1 point): an older file has none, and a
    damaged value never stops a project opening."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


class FoodOptimizer:
    CLASS_VERSION = 17  # bump when adding methods/attrs to force session refresh

    # How far a suggested formulation may sit from the total it was asked
    # for. A total is an equality, and an equality is not something a
    # continuous search can be held to exactly; half a percent is narrower
    # than any bench scale and wide enough that the search always has room.
    FORMULATION_TOTAL_TOLERANCE = 0.005
    # 0.8.0 BO views (spec 2026-09-30-bo-views §1, review B1): a recorded
    # formulation whose ingredients add up to more than this share off the
    # Formulation total is learned AT the total. Twice the band, so a row
    # the snap left at the band's edge (a float of 99.4999999) never counts.
    MODEL_TOTAL_MARGIN = 2 * FORMULATION_TOTAL_TOLERANCE

    # How many space-filling points the opening looks at before it gives up
    # and asks the model. A batch that cannot be filled from the first pool
    # is one the limits have made narrow, and a wider pool is cheap.
    COLD_START_POOLS = (2048, 8192)

    def __init__(self, project_name="experiment", robust=False, storage=None):
        """Initialize or load a food optimization project.

        Args:
            project_name: Name used for the .pkl save file.
            robust: If True, uses Input Warping for cliffs/traps.
                    If False (default), uses standard GP for smooth problems.
            storage: Persistence backend. Defaults to LocalStorage() (the
                     desktop app's on-disk .pkl files); a cloud backend can
                     be injected instead.
        """
        self.project_name = project_name
        self.robust = robust
        self.filename = f"{project_name}.pkl"   # informational; kept for compat
        self.storage = storage if storage is not None else LocalStorage()

        self.variables = []
        self.objectives = []
        # The pre-mixes, in the order they were added: name -> {'mode',
        # 'parts', 'versions'}. An ingredient made from its own parts,
        # which reaches `variables` one of two ways — see _sync_premix,
        # the one place that mapping happens.
        self.premixes = {}
        self.ingredient_properties = {}
        # Properties named in the app rather than in an ingredient file. The
        # ordered union of these and the columns a file brought in is what
        # properties() answers, and what the screen lists.
        self.property_names = []
        self.constraints = []
        self.quantity_constraints = []
        self.screening_model = None
        self.bo_config = None  # None => library defaults; dict => expert-chosen (arm 3)
        # Final demo (B5): the Overall score's tasting noise SD the Review
        # judges by while Repeats give under 3 df; None = the assumed 1 point.
        # Review-side only: suggestions never read it.
        self.tasting_noise = None

        self.X_history = []
        self.Y_history = []
        self.recipe_history = []
        self.results_history = []
        self.timestamps_history = []  # UTC ISO per tell(); parallel to results_history
        # Identity. A formulation's number is permanent and never reissued:
        # numbers are drawn at generation from next_formulation_no, and a
        # discarded, deleted or undone number simply retires.
        self.formulation_ids = []     # global formulation number per scored row
        self.batch_history = []       # batch number per scored row, or None
        self.notes_history = []       # the lab's note per scored row, or ""
        self.skipped = []             # generated but never scored: dicts with
                                      # formulation / batch / recipe / note
        self.retired_suggestions = []  # handed out, dropped without a record
        self.set_aside = []           # numbers of recorded formulations moved
                                      # to Not scored while waiting (0.8.0)
        self.next_formulation_no = 1
        # The same rule for batches: a batch number is permanent. Deriving it
        # from the batches still on file handed batch 2's number to the next
        # batch as soon as batch 2 was deleted, so two different sets of
        # formulations wore one number in the same project's records.
        self.next_batch_number = 1
        # The scramble the space-filling opening is drawn from, fixed once
        # per project (see _sobol_seed). None means "derive it from the name".
        self.sobol_seed = None
        # One unit for every amount in the project. Grams is the default a
        # food scientist expects; a blank unit made every amount ambiguous.
        self.amount_unit = "g"
        self.amount_unit_backfilled = False  # True only for a file with no unit
        # A free-text note on where the measurement targets came from — a
        # benchmark product, a published panel, a brief from marketing. Blank
        # says nothing was recorded; shown as a caption once it is set.
        self.targets_source = ""
        self.method = ""
        # What this project records beside what it asks for. Off for a new
        # project: see set_records.
        self.recorded_fields = dict(RECORD_FIELDS_OFF)
        self.bench_records = {}
        self.custom_records = custom_records.empty()
        self.pending_batch = None     # the open batch: [{'formulation', 'recipe'}]
        self.result_drafts = {}       # formulation -> unfinished measurements/note
        self.pending_batch_no = None  # its batch number
        self.pending_batch_created = None   # ISO date it was generated, for the sheets
        self.pending_batch_discarded = []   # numbers a regenerate retired, for one caption
        # The total each formulation in the open batch is made to, or None for
        # "as generated". The amounts stored with a result are always as
        # generated, so without this the number the bench actually weighed out
        # was lost the moment the batch closed.
        self.pending_batch_total = None
        self.batch_totals = {}        # batch number -> the total it was made to
        # 0.8.0 BO views, display metadata only (review B1, B4): the sum
        # each formulation of a Round had before the Batch size box first
        # re-sized it (round -> {formulation: sum}), and how each Round was
        # generated (round -> {"seed", "rows", "n", "regime", "key"}).
        # Neither is read by ask().
        self.batch_generated_totals = {}
        self.round_generation = {}
        # Lot numbers written on the sheets and read back: round number ->
        # {ingredient: the lot it was weighed from}. Empty until a sheet
        # comes back carrying them.
        self.lots = {}
        # The total every SUGGESTED formulation adds up to, or None for "any
        # total the allowed amounts reach". Unlike pending_batch_total, which
        # records what one batch was weighed out to after the fact, this is
        # part of the question the model is asked: it writes the limit over
        # every ingredient that both the space-filling opening and the model
        # obey, so a batch comes off the bench at the size the mixer or the
        # panel needs.
        self.formulation_total = None
        # The formula rows written out over the columns the search moves,
        # with the variable list they were worked out from. Rebuilt the
        # moment that list, a formula or the balance changes; see
        # _resolved_forms.
        self._forms_cache = None
        self.load_error = None  # set to a plain-language string if load() fails
        self.save_error = None  # set when a cloud save fails; cleared on success
        self.last_saved_at = None  # records successful save time; timezone-aware datetime or None

        try:
            exists = self.storage.exists(project_name)
        except StorageError as e:
            # Backend down: must NOT save (would overwrite a real project
            # with a blank one). Surface as a load error instead.
            self.load_error = str(e)
        else:
            if exists:
                self.load()
            elif self.storage.persist_empty_on_init:
                self.save()

    # ------------------------------------------------------------------ #
    #  Setup: Ingredients & Process Parameters
    # ------------------------------------------------------------------ #

    def _name_is_free(self, name, skip=None):
        """Raise unless `name` is free for something in this project to wear.

        One name, one thing: an ingredient, a process setting, a measurement
        and a property all head columns of the same tables, so no two of them
        may share one. The three doors that name something — adding a
        variable, renaming one, naming a property — ask here, so they refuse
        the same clashes in the same words. `skip` is the row already wearing
        the name and entitled to keep it (the one being renamed).

        The variable pass is a plain refusal, which is the answer at two of
        those doors. Adding is the third and has its own answers first:
        re-adding a name the project already has is an EDIT, and a second
        spelling of one has a sentence of its own — so add calls this with
        the row it is editing as `skip`, once those have had their say.
        """
        self._name_is_free_of_variables(name, skip=skip)
        self._name_is_free_of_measurements(name, skip=skip)
        self._name_is_free_of_properties(name)
        self._name_is_free_of_premixes(name, skip=skip)

    # Four passes, asked together everywhere but on a grid.
    #
    # A grid is saved whole, so a name another ROW of it is giving up in the
    # same save is free by the time the save lands — Flour renamed to Barley
    # leaves Flour for the next row to take, and a deleted Salt leaves Salt
    # — and the grid's own pass over its finished names is what catches a
    # real collision. So each grid skips the pass about its own rows and
    # asks the other two, which name things it cannot move.

    def _name_is_free_of_variables(self, name, skip=None):
        lowered = str(name).strip().lower()
        for var in self.variables:
            if var is skip or var['name'].lower() != lowered:
                continue
            raise ValueError(_name_taken_message(
                var['name'], var.get('category', 'ingredient')))

    def _name_is_free_of_measurements(self, name, skip=None):
        lowered = str(name).strip().lower()
        for obj in self.objectives:
            if obj is not skip and obj['name'].lower() == lowered:
                raise ValueError(
                    wording.name_taken_by_measurement(obj['name']))

    def _name_is_free_of_properties(self, name):
        if self._known_property(name) is not None:
            raise ValueError(wording.name_taken_by_property(name))

    def _name_is_free_of_premixes(self, name, skip=None):
        """Raise unless `name` is free of the pre-mixes.

        A pre-mix's own NAME is one thing, and a second thing wearing it
        is the same blend in the bowl twice.

        A PART is different, and only half of it is owned. Weighed, a part
        IS a row of the list, so a second row of that name would stand for
        the same mass twice and is refused. Portioned, a part is no row at
        all — it is a quantity inside the pre-mix — so the same water may
        be a part of the dry blend and a row of its own beside it. Each
        mass is weighed once, and the round's totals add the two under the
        one name.

        `skip` is the row already wearing the name and entitled to keep
        it. The one row that qualifies is the row a PRE-MIX itself put in
        the list: setting its allowed amounts, or re-adding it to edit
        them, is not a second thing taking the name. Everything else —
        a new row, a rename onto the name, a property — is refused.
        """
        lowered = str(name).strip().lower()
        if (isinstance(skip, dict)
                and str(skip.get('name', "")).strip().lower() == lowered
                and lowered in {n.lower()
                                for n in self._premix_row_names()}):
            return
        for group, premix in self.premixes.items():
            if group.lower() == lowered:
                raise ValueError(wording.name_taken_by(group,
                                                       wording.A_PREMIX))
            if premix['mode'] != PREMIX_WEIGHED:
                continue
            for part in premix['parts']:
                if part['name'].lower() == lowered:
                    raise ValueError(
                        wording.name_taken_by_part(part['name'], group))

    def _check_new_variable(self, name, min_val, max_val, category):
        """Shared validation for add_ingredient / add_process_parameter.
        Returns the stripped name. Same-name same-category is allowed (the
        caller updates bounds); a clash with the other category is an error."""
        name = str(name).strip()
        if not name:
            raise ValueError(wording.NAME_REQUIRED_ERROR)
        # Re-adding a row the project already has is an edit, never refused
        # for its name: a project from before Spanish may hold an
        # ingredient named "Nota".
        edit = any(v['name'] == name and v.get('category', 'ingredient') == category
                   for v in self.variables)
        if not edit and is_reserved_name(name):
            raise ValueError(_reserved_name_message(name))
        # Equal is allowed, and is how a row is FIXED: one amount, in every
        # formulation. Only Lowest ABOVE Highest is a range with nothing in
        # it, and that is what is refused.
        if float(min_val) > float(max_val):
            raise ValueError(wording.lowest_above_highest(min_val, max_val))
        for v in self.variables:
            if v['name'].lower() == name.lower() and v.get('category', 'ingredient') != category:
                other = v.get('category', 'ingredient')
                other_label = (wording.AN_INGREDIENT if other == 'ingredient'
                               else wording.A_PROCESS_SETTING)
                raise ValueError(wording.name_taken_by(v['name'],
                                                      other_label))
        for v in self.variables:
            # Same name, same category, different capitals. The exact name is
            # an EDIT (the caller updates the bounds); a second spelling of it
            # would be a second row, with the same name on every table.
            if v['name'] != name and v['name'].lower() == name.lower():
                raise ValueError(wording.name_differs_only_by_case(v['name']))
        # The row this add is really an edit of, if there is one: it is
        # allowed to go on wearing its own name.
        editing = next((v for v in self.variables if v['name'] == name), None)
        # An ingredient's amount does not go below nothing (stable 940a0ce).
        # A Lowest already on file is not this save's doing: a project saved
        # before this check may hold one, and refusing every later edit of
        # the row for it would leave no way to correct its Highest.
        if (category == 'ingredient' and float(min_val) < 0
                and not (editing is not None
                         and float(editing['bounds'][0]) == float(min_val))):
            raise ValueError(wording.lowest_below_zero(min_val))
        self._name_is_free(name, skip=editing)
        return name

    def add_ingredient(self, name, min_val, max_val, unit=None,
                       keep_lowest=False, baseline=None):
        """Add a single ingredient. Safe to call mid-run (adaptive EGBO): the
        ingredient is treated as absent (=0, or `baseline`) in every prior
        recipe, and the encoded history is rebuilt so the GP stays
        dimensionally consistent.

        `keep_lowest` keeps the Lowest the caller typed even mid-run. The old
        add form disabled that box and this method forced it to 0, because
        absent-in-past encodes as 0 and a bound that excluded it looked like
        a contradiction. The grid lifts it: "5 g of salt in every formulation
        from here on" is a thing a formulator asks for, and the formulations
        already made are still honest observations of a formulation with none
        of it in. The screen says so once, in the save flash.

        `unit` is this ingredient's own unit — the water may be in ml while
        the powders are in g. None means "no unit of its own": the ingredient
        follows the project's default (`amount_unit`), which is what a 0.2.x
        project's ingredients do and what a blank CSV cell means.

        Returns the amount limits this change emptied of meaning (see
        prune_amount_limits), as every other unit edit does: adding an
        ingredient that already exists is one of the ways a unit changes, and
        a limit that then adds grams to millilitres is a number of nothing.

        `baseline` is the amount every formulation already made used (stable
        e2752b7): an ingredient that was in the base formulation all along,
        held at 0.8 g rather than varied, and only now searched. Those
        formulations are then read at that amount rather than at none, and
        the Lowest the caller typed is kept, as `keep_lowest` keeps it. It
        must lie within the allowed amounts, it means something only once
        results exist, and it lives on the row (`_absent_value`) and in the
        encoding: the amounts on file are never rewritten. None is the
        ingredient that was not there at all, exactly as before.

        On a row that already carries one, `baseline` corrects it and the
        history is read again, as a process setting's is. On a row that
        has none it is refused, as the grid refuses it: that ingredient was
        in every formulation at its own recorded amounts, so a baseline
        would read nothing, and dropping it in silence loses what was typed.

        A baseline of 0 is no baseline (stable e2752b7): the formulations
        already made had none of it, which is what an ingredient without one
        already reads. Nothing is stored, the Lowest follows `keep_lowest`
        as it would with none, and on a row that carries one it clears it.
        """
        name = self._check_new_variable(name, min_val, max_val, 'ingredient')
        min_val, max_val = float(min_val), float(max_val)
        cleared = baseline is not None and float(baseline) == 0.0
        if cleared:
            baseline = None
        for var in self.variables:
            if var['name'] == name:
                stored = var.get('_absent_value')
                if baseline is not None and stored is None:
                    raise ValueError(wording.only_a_setting_has(
                        wording.BASELINE_LABEL))
                moved = (baseline is not None
                         and float(baseline) != float(stored))
                unset = cleared and stored is not None
                if moved and not min_val <= float(baseline) <= max_val:
                    raise ValueError(_baseline_outside_message(
                        baseline, min_val, max_val))
                self._check_fixed_feasible(name, min_val, max_val, 'ingredient')
                self._write_bounds(var, min_val, max_val)
                if unit is not None:
                    var['unit'] = str(unit).strip()
                if moved:
                    var['_absent_value'] = float(baseline)
                    self._reencode_history()
                elif unset:
                    del var['_absent_value']
                    self._reencode_history()
                removed = self.prune_amount_limits()
                self._drop_pending_batch()
                self.save()
                return removed
        if self.X_history:
            if len(self.recipe_history) != len(self.X_history):
                raise ValueError(wording.CANNOT_ADD_WITHOUT_AMOUNTS)
            if baseline is not None:
                baseline = float(baseline)
                if not min_val <= baseline <= max_val:
                    raise ValueError(_baseline_outside_message(
                        baseline, min_val, max_val))
            elif not keep_lowest:
                min_val = 0.0   # absent-in-past encodes as 0
        else:
            baseline = None     # nothing made yet, so nothing read at it
        self._check_fixed_feasible(name, min_val, max_val, 'ingredient')
        var = {
            'name': name,
            'type': 'continuous',
            'bounds': (min_val, max_val),
            'category': 'ingredient',
            # Printed on the sheets, never read by the model. Task 3 fills
            # them in from the grid; every row carries them from the start so
            # the shape on disk is one shape.
            'vendor': "",
            'sku': "",
            # Worked out rather than searched, and the one row that takes
            # whatever is left of the batch size. Blank and False are what
            # a row typed by hand holds, and what import_json backfills, so
            # a row added today and the same row restored from a copy are
            # the same dict.
            'formula': "",
            'balance': False,
        }
        if unit is not None:
            var['unit'] = str(unit).strip()
        if baseline is not None:
            var['_absent_value'] = baseline
        self.variables.append(var)
        if self.X_history:
            self._reencode_history()
        removed = self.prune_amount_limits()
        self._drop_pending_batch()
        self.save()
        return removed

    def load_ingredients_from_csv(self, df):
        """Bulk-load ingredients from a DataFrame (used by the app).

        Raises ValueError if experiments already exist, since reloading
        would invalidate encoded history vectors. Returns the amount limits
        the new file emptied of meaning (see prune_amount_limits).

        Three optional columns say what a pre-mix is, so a bench can bring
        a part-built project in one file: `Pre-mix` names the group a part
        belongs to, `Made as` (on the pre-mix's own row) says which of the
        two ways it is made, and `% of pre-mix` is that part's share of a
        portioned one. A file carrying none of them loads exactly as it
        always did.
        """
        if self.X_history:
            raise ValueError(wording.CANNOT_RELOAD_INGREDIENTS)

        # Accept any capitalization/whitespace for the required headers, and
        # fail with a plain-language error (the app shows ValueError text to
        # the user) instead of a KeyError when one is missing.
        # Lowest/Highest are what every box on the screen says; Min/Max are
        # what a sheet written for an older version carries. Both are read,
        # and neither is mentioned to the user in the other's place.
        canonical = {'name': 'Name', 'min': 'Min', 'max': 'Max', 'type': 'Type',
                     'unit': 'Unit', 'lowest': 'Min', 'highest': 'Max',
                     # Both spellings: the column is Rule now, and a file
                     # written by 0.5.0 before the rename carries Formula.
                     'calculation': wording.FORMULA_LABEL,
                     'rule': wording.FORMULA_LABEL,
                     'formula': wording.FORMULA_LABEL}
        # The pre-mix columns, each read under its own heading and under
        # the same heading with the hyphen left out, because a sheet typed
        # by hand carries either. The headings are wording's, so the two
        # spellings are worked out from them rather than written down here
        # a second time and left to drift.
        for name in ("PART_OF_LABEL", "MADE_AS_LABEL", "PREMIX_SHARE_LABEL"):
            label = getattr(wording, name)
            for word in wording.accepted(name):
                canonical.setdefault(word.lower(), label)
                canonical.setdefault(word.lower().replace("-", ""), label)
        # The column was headed `Pre-mix` before this wave; a file written
        # then still reads.
        canonical[wording.OLD_MADE_AS_LABEL.lower()] = wording.MADE_AS_LABEL
        canonical[wording.OLD_COMPOSITION_LABEL] = wording.PREMIX_SHARE_LABEL
        canonical[wording.OLD_COMPOSITION_LABEL_UNHYPHENATED] = wording.PREMIX_SHARE_LABEL
        for word in wording.accepted("PREMIX_LABEL"):
            canonical.setdefault(word.lower(), wording.PART_OF_LABEL)
            canonical.setdefault(word.lower().replace("-", ""), wording.PART_OF_LABEL)
        # The headers either language writes (spec 2026-11-30-spanish-desktop
        # §7): Nombre, Mínimo, Máximo, … read as Name, Lowest, Highest, ….
        for name, key in (("NAME_LABEL", 'Name'), ("LOWEST_LABEL", 'Min'),
                          ("HIGHEST_LABEL", 'Max'), ("TYPE_LABEL", 'Type'),
                          ("UNIT_LABEL", 'Unit'),
                          ("FORMULA_LABEL", wording.FORMULA_LABEL)):
            for word in wording.accepted(name):
                canonical.setdefault(word.lower(), key)
        df = df.rename(columns={
            c: canonical[c.strip().lower()]
            for c in df.columns if c.strip().lower() in canonical
        })
        missing = [c for c in ('Name', 'Min', 'Max') if c not in df.columns]
        if missing:
            raise ValueError(wording.ingredients_file_missing_columns(
                ", ".join(_FILE_COLUMNS[c] for c in missing)))

        process_vars = [v for v in self.variables if v.get('category') == 'process']
        # Kept whole until the file is known to be readable: a refusal
        # writes nothing, here as everywhere, and a file refused half way
        # down used to leave the rows it had already read standing.
        variables_before = self.variables
        properties_before = self.ingredient_properties
        premixes_before = self.premixes
        try:
            self.variables = []
            self.ingredient_properties = {}
            self.premixes = {}

            # Rule among them, so a column of rules is read as what the
            # grid's own Rule cell holds and never as a property of every
            # ingredient. The three pre-mix columns likewise: they say
            # where a row belongs, not how much of something is in it.
            standard_cols = {'Name', 'Min', 'Max', 'Type', 'Unit',
                             wording.FORMULA_LABEL, wording.PART_OF_LABEL,
                             wording.MADE_AS_LABEL, wording.PREMIX_SHARE_LABEL}
            prop_cols = [c for c in df.columns if c not in standard_cols]

            rows = self._read_file_rows(df, prop_cols)
            # The file is read whole before anything is built, so a part
            # may be written above the pre-mix it belongs to.
            self._build_file_premixes(rows)
            in_list = self._file_rows_in_the_list(rows)
            for record in rows:
                name = record['name']
                self.ingredient_properties[name] = dict(
                    self.ingredient_properties.get(name) or {},
                    **record['props'])
                if record is not in_list.get(name.lower()):
                    continue
                self.variables.append(self._file_variable(record))

            # The settings go back BEFORE the formulas are read: a formula may
            # name one, and a project asked about its own rows without them
            # called them unknown.
            self.variables.extend(process_vars)
            # Every row this file's pre-mixes put in the list is theirs:
            # the file said so, row by row, in its Part of column.
            self._backfill_premix_rows()
            self._check_file_formulas()
        except Exception:
            self.variables = variables_before
            self.ingredient_properties = properties_before
            self.premixes = premixes_before
            raise
        # A column of the file is a property of this project from now on, and
        # it keeps its place in the file's own order. A property named in the
        # app earlier stays named: the file replaces the values, not the list.
        for col in prop_cols:
            self._remember_property(str(col).strip())
        # The new file can rename every unit and drop ingredients outright,
        # so the limits are re-checked against it and the caller is told.
        removed = self.prune_amount_limits()
        self._drop_pending_batch()
        self.save()
        return removed

    def _read_file_rows(self, df, prop_cols):
        """One record per row of an ingredients file, read and checked on
        its own: what it is called, which pre-mix it belongs to or
        declares, its rule, its unit and its property cells.

        Its two amount cells are NOT read here. Whether a row is a row of
        the searched list at all depends on how its pre-mix is made, and
        that is not known until the whole file has been read."""
        present = {label: label in df.columns
                   for label in (wording.PART_OF_LABEL, wording.MADE_AS_LABEL,
                                 wording.PREMIX_SHARE_LABEL,
                                 wording.FORMULA_LABEL)}
        rows, taken = [], set()
        for i, (_, row) in enumerate(df.iterrows()):
            row_no = i + 2
            raw_name = row.get('Name')
            blank = raw_name is None or (isinstance(raw_name, float)
                                         and np.isnan(raw_name))
            name = "" if blank else str(raw_name).strip()
            if not name:
                raise ValueError(wording.file_row_name_blank(row_no))
            if is_reserved_name(name):
                raise ValueError(wording.file_row_reserved_name(row_no, name))
            group = _file_text(row, wording.PART_OF_LABEL,
                               present[wording.PART_OF_LABEL])
            made_as = _file_text(row, wording.MADE_AS_LABEL,
                                 present[wording.MADE_AS_LABEL])
            if (made_as.strip().lower()
                    in {*(w.lower() for w in wording.accepted("PREMIX_MADE_AS_BOUGHT_IN")), wording.OLD_SINGLE_MODE}):
                made_as = ""
            if made_as and group:
                raise ValueError(wording.file_row_premix_in_premix(row_no,
                                                                   name))
            # One name, one thing — with the one exception a pre-mix makes:
            # the same water may be a part of the dry blend and of the wet
            # one, so a name is repeated only across DIFFERENT pre-mixes.
            key = (group.lower(), name.lower())
            if key in taken:
                raise ValueError(wording.file_row_duplicate_name(row_no, name))
            taken.add(key)
            share, readable = _number_cell(row, wording.PREMIX_SHARE_LABEL)
            if not readable:
                raise ValueError(wording.file_row_share_not_a_number(
                    row_no, _text_cell(row, wording.PREMIX_SHARE_LABEL)))
            props = {}
            for col in prop_cols:
                try:
                    value = file_number(row[col])
                except (ValueError, TypeError):
                    continue
                if not pd.isna(value):
                    # The file's own capitalisation, kept: the picker and
                    # the limits list show this name, and 'Fat per 100 g'
                    # lower-cased read as a different column from the one
                    # the caption above it names. Matching ignores case.
                    props[str(col).strip()] = value
            unit = _file_text(row, 'Unit', 'Unit' in df.columns)
            rows.append({
                'row': row_no, 'name': name, 'group': group,
                'made_as': made_as, 'share': 0.0 if share is None else share,
                # A formula is data a bench can bring in a file: the cell
                # is read exactly as the grid's own is.
                'formula': _file_formula(row, present[wording.FORMULA_LABEL]),
                'unit': unit, 'props': props, 'cells': row})
        return rows

    def _build_file_premixes(self, rows):
        """The pre-mixes an ingredients file declares, in its own order,
        with their parts and their shares rebalanced to 100."""
        for record in rows:
            if not record['made_as']:
                continue
            try:
                mode = self._premix_mode(record['made_as'])
            except ValueError:
                raise ValueError(wording.file_row_made_as_unknown(
                    record['row'], record['made_as']))
            self.premixes[record['name']] = {'mode': mode, 'smallest': None,
                                             'parts': [],
                                             'versions': {}}
        for record in rows:
            group = record['group']
            if not group:
                continue
            premix = self.premixes.get(group)
            if premix is None:
                raise ValueError(wording.file_row_unknown_premix(
                    record['row'], group))
            premix['parts'].append({
                'name': record['name'], 'share': float(record['share']),
                'unit': record['unit'], 'vendor': "", 'sku': ""})
        for premix in self.premixes.values():
            # Exactly what set_premix_parts does, and for the same reason:
            # what per cent of the pre-mix each part is only means anything
            # against a column that adds up to 100. A pre-mix weighed into
            # each formulation has its parts' own amounts instead, and its
            # share column is empty; nothing is divided by that nothing.
            total = sum(p['share'] for p in premix['parts'])
            if total > 0 and abs(total - 100.0) > 1e-9:
                for part in premix['parts']:
                    part['share'] = part['share'] * 100.0 / total

    def _file_rows_in_the_list(self, rows):
        """{lower-cased name: the ONE record that becomes an ingredient
        row}, for every name the file puts in the searched list.

        A pre-mix made in one bowl is that row and its parts are not; a
        pre-mix weighed into each formulation is its parts and not itself.
        A part of two pre-mixes has two rows in the file and one row in
        the list, and it is the first of them that carries its amounts."""
        chosen = {}
        for record in rows:
            name = record['name'].lower()
            if record['made_as']:
                if self.premixes[record['name']]['mode'] == PREMIX_PORTIONED:
                    chosen[name] = record
                continue
            group = record['group']
            if group and self.premixes[group]['mode'] == PREMIX_PORTIONED:
                continue
            chosen.setdefault(name, record)
        return chosen

    def _file_variable(self, record):
        """One ingredient row, from the record of the file row that builds
        it."""
        row, name, formula = record['cells'], record['name'], record['formula']
        if formula:
            # A worked-out row may still carry a range — dormant, except on
            # the Fill to total row, which is held inside it (_held_range):
            # the grid shows the word instead of it, and rubbing the formula out
            # gives the row its amounts back rather than a row pinned at
            # nothing. A file that leaves the two cells blank leaves the
            # row with none.
            min_val, max_val = _file_range(row)
        else:
            _refuse_file_limits(name, row)
            try:
                min_val, max_val = file_number(row['Min']), file_number(row['Max'])
            except (ValueError, TypeError):
                typed = []
                for column, label in (('Min', wording.LOWEST_LABEL),
                                      ('Max', wording.HIGHEST_LABEL)):
                    try:
                        file_number(row[column])
                    except (ValueError, TypeError):
                        typed.append((label, _file_text(row, column)))
                raise ValueError(wording.file_amounts_not_numbers(name,
                                                                  typed))
            if min_val > max_val:
                raise ValueError(wording.file_lowest_above_highest(
                    name, min_val, max_val))
            # The grid's and the single-row door's own rule (stable
            # 940a0ce): an amount does not go below nothing. Every row of
            # this file is an ingredient; settings never come through it.
            if min_val < 0:
                raise ValueError(wording.file_lowest_below_zero(name,
                                                                min_val))
        var = {
            'name': name,
            'type': 'continuous',
            'bounds': (min_val, max_val),
            'category': 'ingredient',
            'vendor': "",
            'sku': "",
            'formula': formula,
            # Through the parser, never a string compare: '=rest' and
            # '= REST' are the rest to every other reader of this cell, and
            # a file that set the flag by spelling left the project with a
            # rest row half the app could not see.
            'balance': formula_is_rest(formula),
        }
        if var['balance']:
            # The Fill to total row's own range is enforced, so the numbers
            # a file gives it are its range: a blank is no limit on that
            # side. A file that gives none adds no key.
            fill = _file_fill_limits(name, row)
            if fill != (None, None):
                var['fill_limits'] = list(fill)
        # A blank Unit cell means "the project's default", not a blank
        # unit: a file listing ml against the water alone should leave
        # every other row in whatever the project is set to.
        if record['unit']:
            var['unit'] = record['unit']
        return var

    def _check_file_formulas(self):
        """Refuse a file whose Formula column cannot be read, before it is
        saved.

        The same two questions the grid asks over a finished grid, asked of
        the rows the file just built: one row at most takes the rest, and no
        formula leads back to itself. A formula is read with `batch size`
        allowed whatever the project's default is now — a file is loaded
        before the size is set, and a project with none answers 0 — so the
        one thing not asked here is a default a later save will supply.

        Every formula row is parsed, the rest ones included: skipping the
        rows a flag called the rest meant the flag was trusted to say what
        the text says, and the two could differ.
        """
        if not any(self.has_formula(v) for v in self.variables):
            return
        balance = [v for v in self.variables
                   if formula_is_rest(v.get('formula') or "")]
        if len(balance) > 1:
            raise ValueError(wording.one_balance_only(
                number_list([v['name'] for v in balance]),
                many=len(balance) > 2))
        names = [v['name'] for v in self.variables]
        for var in self.variables:
            if not var.get('formula'):
                continue
            # Stored in English whichever language the file was typed in.
            var['formula'] = canonical_formula(var['formula'], names)
            # Every refusal about one row's calculation is said against
            # that row by name: a file has no grid row for the reader to be
            # looking at.
            try:
                form = parse_formula(var['formula'],
                                     [v['name'] for v in self.variables], True)
            except FormulaError as e:
                raise FormulaError(wording.named_row_error(var['name'],
                                                           str(e)))
            if var['name'] in form.names():
                raise ValueError(wording.named_row_error(
                    var['name'], wording.RULE_USES_ITS_OWN_ROW))
            trouble = self._rule_names_a_setting(form)
            if trouble:
                raise ValueError(wording.named_row_error(var['name'],
                                                         trouble))
        self._formula_order()

    def add_process_parameter(self, name, min_val, max_val, baseline=None,
                              unit="", step=None):
        """Add a process parameter (e.g. baking temperature, mixing time).

        Added mid-run it requires `baseline` — the value used in ALL prior
        batches — because past experiments ran at a fixed setting, not at 0.
        History then encodes at that baseline (its 'absent' value), and min is
        NOT forced to 0 (unlike an ingredient). `baseline` must lie in [min, max].

        `unit` is the setting's own unit (°C, min, rpm). A setting is not an
        amount, so it never wears the project's amount unit; without one of
        its own a sheet printed a bare "Cook temperature: 175".

        `step` is what the dial can be set to. Nobody sets a planetary mixer
        to 109.04 s, and a sheet that asks for it is a sheet the bench has
        to round for itself, three different ways on three formulations. A
        setting with a step is suggested on that step.
        """
        name = self._check_new_variable(name, min_val, max_val, 'process')
        min_val, max_val = float(min_val), float(max_val)
        unit = str(unit or "").strip()
        for var in self.variables:
            if var['name'] == name:
                # A setting that carries a baseline can have it corrected:
                # it is what every formulation already made is read at, so
                # the encoded history moves with it. And it has to stay
                # inside the allowed amounts either way — a baseline outside
                # them is an amount the history encodes at and the setting
                # says it cannot take.
                stored = var.get('_absent_value')
                carried = (float(baseline) if baseline is not None
                           and stored is not None else stored)
                # FIXING a setting is the one case where the baseline is
                # allowed to sit outside: the range is then a decision about
                # the next round, while the baseline is a fact about bakes
                # already done at another setting. "Baseline 175 must be
                # between 190 and 190" refused a thing the user is entitled
                # to ask for, in a sentence that reads as a fault.
                #
                # "No baseline was passed" is not the test — the editor
                # prefilled the stored one and the grid sends it straight
                # back, so the screen never took this door. The test is
                # whether the baseline is being MOVED.
                fixing = min_val == max_val and (
                    baseline is None or stored is None
                    or float(baseline) == float(stored))
                if (carried is not None and not fixing
                        and not (min_val <= float(carried) <= max_val)):
                    raise ValueError(_baseline_outside_message(
                        carried, min_val, max_val))
                self._check_fixed_feasible(name, min_val, max_val, 'process')
                self._write_bounds(var, min_val, max_val)
                var['unit'] = unit
                var['step'] = None if step is None else float(step)
                if carried is not None and float(carried) != float(stored):
                    var['_absent_value'] = float(carried)
                    self._reencode_history()
                self._drop_pending_batch()
                self.save()
                return
        self._check_fixed_feasible(name, min_val, max_val, 'process')
        var = {
            'name': name,
            'type': 'continuous',
            'bounds': (min_val, max_val),
            'category': 'process',
            'unit': unit,
            'step': None if step is None else float(step),
        }
        if self.X_history:
            if len(self.recipe_history) != len(self.X_history):
                raise ValueError(wording.CANNOT_ADD_WITHOUT_AMOUNTS)
            if baseline is None:
                raise ValueError(wording.BASELINE_REQUIRED_FOR_A_SETTING)
            baseline = float(baseline)
            if not (min_val <= baseline <= max_val):
                raise ValueError(_baseline_outside_message(
                    baseline, min_val, max_val))
            var['_absent_value'] = baseline
        self.variables.append(var)
        if self.X_history:
            self._reencode_history()
        self._drop_pending_batch()
        self.save()

    def remove_process_parameter(self, name, force=False):
        """Remove a process parameter by name.

        Refused while another row's formula reads it: a cook temperature
        can be half of what a row is worked out from, and deleting it would
        leave that formula naming nothing. Refused too, unless forced, when
        it took more than one value across the recorded formulations:
        formulations that differed only in it would become identical model
        inputs, and what was learned about it is lost. Fixing it
        (Lowest = Highest) keeps the data."""
        trouble = self._setting_remove_refusal(name, force)
        if trouble:
            raise ValueError(trouble)
        self.variables = [
            v for v in self.variables
            if not (v['name'] == name and v.get('category') == 'process')
        ]
        self._reencode_history()
        self._drop_pending_batch()
        self.save()

    def _setting_remove_refusal(self, name, force):
        """Why this process setting cannot be removed, or None: a rule
        reads it, or (unless forced) it took more than one value."""
        var = next((v for v in self.variables if v['name'] == name
                    and v.get('category') == 'process'), None)
        if var is None:
            return None
        trouble = self._formula_reads_refusal(name)
        if trouble:
            return trouble
        if force:
            return None
        # A categorical is one-hot columns, so what it took is the option
        # chosen (a missing key reads its baseline if it has one, else None).
        continuous = var['type'] == 'continuous'
        absent = var.get('_absent_value', 0.0 if continuous else None)
        seen = []
        for r in self.recipe_history:
            if continuous:
                # Tolerant, as the amounts are read: an older file's blank
                # or text cell is not a traceback.
                value = _amount_of(r, name, absent)
                new = not any(abs(value - s) <= self.REPEAT_TOLERANCE
                              for s in seen)
            else:
                value = r.get(name, absent)
                new = value not in seen
            if new:
                seen.append(value)
        if len(seen) > 1:
            return wording.setting_took_several_values(name, len(seen))
        return None

    def load_screening_model(self, model_obj):
        self.screening_model = model_obj

    # ------------------------------------------------------------------ #
    #  Setup: Objectives
    # ------------------------------------------------------------------ #

    def add_objective(self, name, weight, goal='max', target=None,
                      min_val=None, max_val=None, unit=""):
        """Add or replace an objective. Returns True if an objective of the
        same name was replaced. Stored scores are recomputed either way so the
        history and the model never disagree with the current weights."""
        name = str(name).strip()
        if not name:
            raise ValueError(wording.MEASUREMENT_NAME_REQUIRED)
        if any(name.lower() == v['name'].lower() for v in self.variables):
            raise ValueError(wording.name_is_a_variable(name))
        # Exact name replaces (this method is add-or-replace); a second
        # spelling of it would be a second measurement with one name.
        if any(obj['name'] != name and obj['name'].lower() == name.lower()
               for obj in self.objectives):
            raise ValueError(wording.MEASUREMENT_EXISTS_ERROR)
        if is_reserved_name(name):
            raise ValueError(wording.reserved_name_short(name))
        weight = float(weight)
        if weight <= 0:
            raise ValueError(wording.SHARE_REQUIRED_ERROR)
        min_val = float(min_val) if min_val is not None else 0.0
        max_val = float(max_val) if max_val is not None else 10.0
        if min_val >= max_val:
            raise ValueError(wording.scale_ends_error(min_val, max_val))
        if goal == 'target':
            if target is None:
                raise ValueError(TARGET_REQUIRED_ERROR)
            target = float(target)
            if not (min_val <= target <= max_val):
                raise ValueError(_target_outside_message(target, min_val,
                                                         max_val))
        else:
            target = None
        old = next((obj for obj in self.objectives if obj['name'] == name),
                   None)
        replaced = old is not None
        # Which formulations this measurement does NOT apply to: the ones
        # already recorded when it was added — they could never have been
        # measured for it. A replace is the same measurement and keeps its
        # list; a new name (a delete then a re-add included) starts from the
        # history as it is now. Open-round rows not yet recorded and Not
        # scored rows are not in the history, so it applies to them.
        not_for = (list(old.get('not_for') or []) if replaced
                   else sorted({int(n) for n in self.formulation_ids}))
        self.objectives = [obj for obj in self.objectives if obj['name'] != name]
        self.objectives.append({
            'name': name, 'weight': weight, 'goal': goal,
            'target': target, 'min_val': min_val, 'max_val': max_val,
            'unit': str(unit or "").strip(), 'not_for': not_for,
        })
        self._recompute_utilities()
        self.save()
        return replaced

    def _check_rename_objective(self, name, new_name):
        """The stripped name `rename_objective` would give this measurement,
        or a ValueError saying why it cannot have it. Separate from the
        rename itself so a grid Save can refuse the whole thing before it
        writes a word."""
        obj = next((o for o in self.objectives if o['name'] == name), None)
        if obj is None:
            raise ValueError(wording.no_measurement_named(name))
        new_name = str(new_name).strip()
        if not new_name:
            raise ValueError(wording.NAME_REQUIRED_ERROR)
        if new_name == name:
            return name
        if is_reserved_name(new_name):
            raise ValueError(_reserved_name_message(new_name))
        # A measurement heads a column of the same tables an ingredient
        # does, so it is refused for the same clashes in the same words.
        self._name_is_free(new_name, skip=obj)
        return new_name

    def rename_objective(self, name, new_name):
        """Give one measurement a different name, keeping every result
        recorded under the old one.

        A measurement's name is a KEY: every row of results_history is a
        dict filed under it, and the utility of every formulation is worked
        out by looking it up. So the rename moves the objective and every
        one of those keys together, and the scores do not move at all —
        which is why nothing is recalculated here and no copy is kept.

        Where the targets came from is a note about the project, not about
        this measurement, and is left exactly as it was.
        """
        obj = next((o for o in self.objectives if o['name'] == name), None)
        new_name = self._check_rename_objective(name, new_name)
        if new_name == name:
            return
        obj['name'] = new_name
        for results in self.results_history:
            if name in results:
                results[new_name] = results.pop(name)
        for draft in self.result_drafts.values():
            results = draft['results']
            if name in results:
                results[new_name] = results.pop(name)
        self.save()

    def remove_objective(self, name):
        """Remove an objective and recalculate stored utility scores. What
        is left shares the whole 100 between them."""
        self.objectives = [obj for obj in self.objectives if obj['name'] != name]
        for draft in self.result_drafts.values():
            draft['results'].pop(name, None)
        self._shares_to_100()
        self._recompute_utilities()
        self.save()

    def set_amount_unit(self, unit):
        """The default unit a new ingredient starts in — 'g', '%', 'ml'. It is
        also the unit every ingredient without one of its own is written in,
        which is what makes it the one place a 0.2.x project (whose
        ingredients predate per-ingredient units) can be corrected in one
        move — and what lets it split an amount limit's ingredients apart, so
        it prunes them like every other unit change and returns what went."""
        self.amount_unit = str(unit or "").strip()
        self.amount_unit_backfilled = False
        removed = self.prune_amount_limits()
        self.save()
        return removed

    def prune_amount_limits(self):
        """Drop every limit that has stopped meaning anything, and return what
        was dropped so the screen can name it.

        A limit is arithmetic, not a label: an amount limit holds the next
        batch to the SUM of some ingredients, and a property limit to their
        mass-weighted AVERAGE. Three edits can leave either meaningless — a
        unit set on one ingredient, a new default unit (every ingredient
        without one of its own follows it), and a reloaded ingredient file,
        which can do both at once and drop ingredients outright. All three
        call this, so a limit that survives one edit is one that still means
        something.

        An amount-limit entry is {'ingredients', 'min', 'max', 'reason'} with
        reason 'missing' (it names an ingredient this project no longer has,
        listed in 'missing') or 'unit' (its ingredients no longer share one);
        a property-limit entry carries 'metric' instead of 'ingredients', and
        only ever the 'unit' reason. Formulations already made are
        untouched."""
        names = {v['name'] for v in self.variables
                 if v.get('category', 'ingredient') == 'ingredient'}
        kept, removed = [], []
        for qc in self.quantity_constraints:
            if qc.get('source') == 'formulation_total':
                # Not pruned like the others: the total's limit is over every
                # ingredient by definition, so it is kept here and rewritten
                # (or dropped, once, with its own reason) below.
                kept.append(qc)
                continue
            gone = [n for n in qc['ingredients'] if n not in names]
            if gone:
                removed.append(dict(qc, reason='missing', missing=gone))
            elif len({self.unit_of(n) for n in qc['ingredients']}) > 1:
                removed.append(dict(qc, reason='unit'))
            else:
                kept.append(qc)
        self.quantity_constraints = kept
        # A property limit is read per 100 g of the finished formulation —
        # an average over the same amounts — so it needs one unit just as a
        # sum does, and there is no per-limit question to ask: once the
        # ingredients differ, every one of them has stopped meaning anything.
        if self.constraints and len(self.ingredient_units()) > 1:
            removed += [dict(c, reason='unit') for c in self.constraints]
            self.constraints = []
        # The Total of each formulation limit is not pruned like the others:
        # it is over every ingredient by definition, so the same edits that
        # empty a chosen-ingredients limit of meaning simply move it. It is
        # rewritten over the list as it now stands, or it goes and says why.
        removed += self._sync_formulation_total()
        return removed

    def set_variable_unit(self, name, unit):
        """The unit one row of What you can vary is written in, whichever kind
        it is. A process setting carries its own unit — a cook temperature is
        in °C — and is part of no sum and no average, so setting one can break
        no limit; an ingredient's goes the long way round, through the pruning
        every unit change owes the limits."""
        var = next((v for v in self.variables if v['name'] == name), None)
        if var is None:
            raise ValueError(wording.no_variable_named(name))
        if var.get('category', 'ingredient') == 'ingredient':
            return self.set_ingredient_unit(name, unit)
        var['unit'] = str(unit or "").strip()
        self.save()
        return []

    def set_ingredient_unit(self, name, unit):
        """The unit one ingredient's amounts are written in. Nothing is
        rescored and the open batch stands: a unit is how a number is
        written, not the number. Returns the amount limits this change
        emptied of meaning (see prune_amount_limits)."""
        var = next((v for v in self.variables
                    if v['name'] == name
                    and v.get('category', 'ingredient') == 'ingredient'), None)
        if var is None:
            raise ValueError(wording.no_ingredient_named(name))
        var['unit'] = str(unit or "").strip()
        removed = self.prune_amount_limits()
        self.save()
        return removed

    def unit_of(self, name):
        """The unit one variable's amount is written in. Every screen that
        prints an amount asks here, so the batch table, the printable sheets,
        the amounts table and the CSV always agree."""
        return self._unit_of(next((v for v in self.variables
                                   if v['name'] == name), None))

    def _unit_of(self, var):
        """The same answer for a variable dict. A process setting has its own
        unit or none — a cook temperature is never 200 g. An ingredient with
        no unit of its own follows the project's default: that is how a 0.2.x
        project's ingredients (and a blank Unit cell in a CSV) behave."""
        if var is None:
            return ""
        if var.get('category', 'ingredient') == 'process':
            return str(var.get('unit', "") or "")
        unit = var.get('unit')
        return str(self.amount_unit or "") if unit is None else str(unit or "")

    def properties(self):
        """Every property this project knows, in order: the ones named in the
        app first, then any column an ingredient file brought in.

        A property is an attribute of an ingredient — Sodium per 100 g, Cost —
        that a limit on the finished formulation is written against. It used
        to arrive only as an extra column in an ingredient CSV; it can now be
        named on the Limits section and given a value per ingredient, which is
        why this is the one list the screen reads."""
        names, seen = [], set()
        for name in (getattr(self, 'property_names', None) or []):
            key = str(name).strip().lower()
            if key and key not in seen:
                seen.add(key)
                names.append(str(name).strip())
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            for prop in (self.ingredient_properties.get(var['name']) or {}):
                key = str(prop).strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    names.append(str(prop).strip())
        return names

    def grid_properties(self):
        """`properties()`, minus the properties grid's own row-column name.

        A property called "Ingredient" can only ever have arrived as a
        column of an old ingredient file (`add_property` refuses the name,
        it being reserved) and cannot be drawn as a column of a grid whose
        row column already carries it — so it is kept out of the grid, the
        limit picker built from it, and the values `Add a property` writes,
        while `properties()` itself keeps naming it so it can still be
        found and deleted.
        """
        return [p for p in self.properties() if p != wording.PROPERTIES_ROW_COLUMN]

    def _remember_property(self, name):
        """Record a property name in property_names if it is not there yet."""
        name = str(name).strip()
        if not name:
            return
        stored = getattr(self, 'property_names', None) or []
        if any(str(p).strip().lower() == name.lower() for p in stored):
            return
        self.property_names = list(stored) + [name]

    def _known_property(self, metric):
        """The stored spelling of a property, or None. Matching ignores
        capitals, exactly as property_value does."""
        wanted = str(metric).strip().lower()
        return next((p for p in self.properties()
                     if str(p).strip().lower() == wanted), None)

    def add_property(self, name):
        """Name a property in the app, with no ingredient file at all. Returns
        the stored name.

        A property is a column of the app's own tables once it exists, so its
        name is checked against everything else the project names: a property
        called Water beside an ingredient called Water is two things with one
        name on one screen."""
        name = str(name).strip()
        if not name:
            raise ValueError(wording.NAME_REQUIRED_ERROR)
        if is_reserved_name(name):
            raise ValueError(wording.reserved_name_message(name))
        self._name_is_free(name)
        self._remember_property(name)
        self.save()
        return name

    def remove_property(self, name):
        """Remove a property, the values every ingredient holds for it and any
        limit written against it. Returns the limits that went, so the screen
        can name them."""
        stored = self._known_property(name)
        if stored is None:
            raise ValueError(wording.no_property_named(name))
        lowered = stored.lower()
        self.property_names = [
            p for p in (getattr(self, 'property_names', None) or [])
            if str(p).strip().lower() != lowered
        ]
        for props in self.ingredient_properties.values():
            for key in [k for k in list(props or {})
                        if str(k).strip().lower() == lowered]:
                props.pop(key, None)
        removed = [c for c in self.constraints
                   if str(c['metric']).strip().lower() == lowered]
        self.constraints = [c for c in self.constraints
                            if str(c['metric']).strip().lower() != lowered]
        self.save()
        return removed

    def set_property_value(self, ingredient, metric, value):
        """One ingredient's value for one property. `None` clears it, and an
        ingredient with no value counts as 0 in the average — which is what
        the limit line says on screen.

        `ingredient` need not be a row of its own: a part of a portioned
        pre-mix carries a figure the same way and is what the properties
        grid opens a cell on in its place."""
        if ingredient not in self.property_grid_names():
            raise ValueError(wording.no_ingredient_named(ingredient))
        stored = self._known_property(metric)
        if stored is None:
            raise ValueError(wording.no_property_named(metric))
        props = self.ingredient_properties.setdefault(ingredient, {})
        for key in [k for k in list(props)
                    if str(k).strip().lower() == stored.lower()]:
            props.pop(key, None)
        if value is not None:
            props[stored] = float(value)
        self.save()

    def has_property_value(self, name, metric):
        """True when this ingredient has a value for this property. A 0 is a
        value; a blank is not, and the two must not read alike."""
        props = self.ingredient_properties.get(name, {}) or {}
        wanted = str(metric).strip().lower()
        return any(str(key).strip().lower() == wanted for key in props)

    def ingredients_without_property(self, metric):
        """The ingredients that have no value for this property, in order.
        They count as 0 in the per-100 average, and every limit on it says so
        in as many words.

        A portioned pre-mix's own row holds no figure of its own to be
        missing — its number is the parts' roll-up — so it is named here by
        the PARTS that have none, not by itself; a part named by more than
        one pre-mix, or missing from more than one, is named once."""
        names, seen = [], set()
        for v in self.variables:
            if v.get('category', 'ingredient') != 'ingredient':
                continue
            name = v['name']
            premix = self.premixes.get(name)
            if premix and premix.get('mode') == PREMIX_PORTIONED:
                for part in self._property_parts(name):
                    part_name = part['name']
                    if (part_name not in seen
                            and not self.has_property_value(part_name, metric)):
                        seen.add(part_name)
                        names.append(part_name)
                continue
            if name not in seen and not self.has_property_value(name, metric):
                seen.add(name)
                names.append(name)
        return names

    def property_value(self, name, metric):
        """One ingredient's value for a property — 0.0 when it has none.

        Matched without regard to capitalisation: the stored key carries the
        file's own capitalisation ('Fat per 100 g'), while a limit written
        against an older project stored it lower-cased, and both must find
        the same column.

        A portioned pre-mix's own row holds no figure of its own — it IS its
        parts — so its answer is _premix_property_average instead: the
        share-weighted average of the parts, which is what makes this stay
        one lookup for property_per_100 and _property_coeff, in either
        mode."""
        premix = self.premixes.get(name)
        if premix and premix.get('mode') == PREMIX_PORTIONED:
            return self._premix_property_average(name, metric)
        props = self.ingredient_properties.get(name, {}) or {}
        if metric in props:
            return float(props[metric])
        lowered = str(metric).strip().lower()
        for key, value in props.items():
            if str(key).strip().lower() == lowered:
                return float(value)
        return 0.0

    def _property_parts(self, name):
        generating = getattr(self, '_generation_premixes', None)
        if generating is not None:
            return generating.get(name, [])
        return self.premix_parts(name, self.pending_batch_no)

    @contextlib.contextmanager
    def _premixes_for_generation(self, round_no=None):
        """Calculate and stamp one make-up without changing an open round."""
        # A partially recorded round already owns its make-up. Replacing
        # its remaining suggestions must not rewrite the recorded rows.
        if round_no is None:
            round_no = self.pending_batch_no
        recorded = round_no is not None and (
            round_no in self.batch_history
            or any(row.get(ROUND_FIELD) == round_no for row in self.skipped))
        parts = {name: [dict(p) for p in (
                     self.premix_parts(name, round_no) if recorded
                     else group['parts'])]
                 for name, group in self.premixes.items()}
        self._generation_premixes = parts
        try:
            yield parts
        finally:
            del self._generation_premixes

    def _premix_property_average(self, name, metric):
        """A portioned pre-mix's per-100 g figure: the share-weighted
        average of its parts' own values, through the round's make-up when
        one is open (the make-up it was generated with), else today's.

        A part with no figure counts as 0 in the average, exactly as an
        ordinary ingredient with none does — limit_gap_tail says so by
        naming the part, not the pre-mix row that has no figure to give."""
        parts = self._property_parts(name)
        total_share = sum(p['share'] for p in parts)
        if total_share <= 0:
            return 0.0
        weighted = sum(p['share'] * self.property_value(p['name'], metric)
                       for p in parts)
        return weighted / total_share

    def per_amount_text(self):
        """'per 100 g' — how a limit on the finished formulation reads, in the
        unit the ingredients are written in."""
        return wording.per_amount_text(self.one_amount_unit() or "g")

    def property_per_100(self, recipe_dict, metric):
        """One property of a finished formulation, per 100 g of it: the
        mass-weighted average of its ingredients' own per-100 g values. None
        when the formulation weighs nothing, which has no average.

        A process setting is not part of the mass and takes no part. A
        portioned pre-mix's row is one ingredient here, at whatever amount
        the recipe gives it — property_value is where its own figure is
        rolled up from its parts, so this stays linear in the amounts and
        needs no case of its own."""
        total = weighted = 0.0
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            amount = float(recipe_dict.get(var['name'], 0.0) or 0.0)
            total += amount
            weighted += amount * self.property_value(var['name'], metric)
        if total <= 0:
            return None
        return weighted / total

    def _property_coeff(self, metric, limit):
        """The coefficient each variable carries in Σ amount × (property −
        limit): the per-100 g average rearranged so that it stays linear in
        the amounts — ≤ 0 is 'at most the limit', ≥ 0 is 'at least'.

        Linear is what BoTorch can be given, and giving the screen the same
        form is what keeps the two agreeing to the last decimal. A portioned
        pre-mix's row carries property_value's own roll-up as its
        coefficient, one number per row exactly like any other ingredient —
        the search still moves the pre-mix's OWN amount, never its parts."""
        limit = float(limit)
        names = {v['name'] for v in self.variables
                 if v.get('category', 'ingredient') == 'ingredient'}
        return lambda name: ((self.property_value(name, metric) - limit)
                             if name in names else 0.0)

    def _property_residual(self, recipe_dict, metric, limit):
        """Σ amount × (property − limit) for one formulation."""
        coeff = self._property_coeff(metric, limit)
        return sum(coeff(name) * float(amount or 0.0)
                   for name, amount in recipe_dict.items())

    def majority_amount_unit(self, names=None):
        """The unit most of the ingredients are already in — the one the
        refusals ask for the odd ones out to be re-entered in."""
        counted = {}
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            if names is not None and var['name'] not in names:
                continue
            counted.setdefault(self._unit_of(var), []).append(var['name'])
        if not counted:
            return str(self.amount_unit or "")
        order = list(counted)
        return sorted(order, key=lambda u: (-len(counted[u]), u == "",
                                            order.index(u)))[0]

    def unit_fix_sentence(self, names=None):
        """'enter Water in g instead of ml.' — the change that would let a
        limit be written, or '' when the ingredients already share a unit.

        A refusal that only says the units differ leaves the user to work out
        which ingredient is the odd one and what to do about it. `names`
        limits the question to one group of ingredients (an amount limit); the
        default asks it of every ingredient (a property limit)."""
        counted = {}
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            if names is not None and var['name'] not in names:
                continue
            counted.setdefault(self._unit_of(var), []).append(var['name'])
        if len(counted) <= 1:
            return ""
        order = list(counted)
        # The unit most of them are already in, preferring a real unit to a
        # blank one and, on a tie, the one that appears first.
        target = self.majority_amount_unit(names)
        odd = [name for unit in order if unit != target
               for name in counted[unit]]
        others = [unit for unit in order if unit != target]
        return wording.enter_in_this_unit(
            number_list(odd), target or wording.NO_UNIT,
            instead_of=(others[0] or wording.NO_UNIT
                        if len(others) == 1 else None))

    def ingredient_units(self):
        """Every unit the ingredients are written in, in ingredient order."""
        units = []
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            unit = self._unit_of(var)
            if unit not in units:
                units.append(unit)
        return units

    def one_amount_unit(self):
        """The unit every ingredient shares, or None when they differ. What
        the screen asks before offering to scale a batch to a total, and what
        an amount limit needs: adding 25 g of powder to 40 ml of water gives
        a number of nothing."""
        units = self.ingredient_units()
        if not units:
            return str(self.amount_unit or "")
        return units[0] if len(units) == 1 else None

    def unit_totals(self, recipe):
        """The formulation total per unit: [(unit, total), ...] in ingredient order.
        A total that added grams to millilitres was a number of nothing."""
        totals, order = {}, []
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            unit = self._unit_of(var)
            if unit not in totals:
                totals[unit] = 0.0
                order.append(unit)
            totals[unit] += float(recipe.get(var['name'], 0.0))
        return [(unit, totals[unit]) for unit in order]

    def total_text(self, recipe):
        """'340.00 g · 60.00 ml' — the total of a formulation whose
        ingredients are not all in one unit, written as one cell. A unit that
        adds up to nothing is left out; two decimals, as every other amount."""
        groups = self.unit_totals(recipe)
        shown = [(u, t) for u, t in groups if round(float(t), 2) != 0] or groups[:1]
        return " · ".join(join_unit(wording.num(float(t), 2), u) for u, t in shown)

    def batch_total_text(self, total):
        """'150 g' — the total a batch is made to, written out. Tab 2's
        caption under the downloads and tab 3's `Amounts to make it` heading
        name the same number, so it is written in one place. Blank for a
        batch made as generated, which has no total to name."""
        if total is None:
            return ""
        return join_unit(wording.num(float(total)), self.one_amount_unit() or "")

    def size_bound_text(self, total, up):
        """'98.69 g' — the smallest (up=True) or largest size a refusal asks
        for, at two decimals and rounded inward, so the number said is one
        the box accepts. Written out whole it read '98.6905 g' (WIN11 smoke
        2026-11-27) beside sizes said to two decimals."""
        cents = float(total) * 100
        near = round(cents)
        if abs(cents - near) < 1e-6:
            cents = near
        else:
            cents = math.ceil(cents) if up else math.floor(cents)
        return self.batch_total_text(cents / 100)

    def has_ingredients(self):
        """True when anything is weighed out. A project of process settings
        alone — incubation temperature, time, culture dose — has no amounts,
        so it has no total to show and nothing to scale to one."""
        return any(v.get('category', 'ingredient') == 'ingredient'
                   for v in self.variables)

    def total_column(self):
        """The header of the total column: 'Total (g)' while every ingredient
        shares one unit, a bare 'Total' when they do not, because the cell
        then carries the units itself. None when nothing is weighed out."""
        if not self.has_ingredients():
            return None
        unit = self.one_amount_unit()
        return wording.total_column("" if unit is None else unit)

    def _total_cell(self, recipe):
        """What goes in that column: a number while there is one unit, the
        written-out per-unit total otherwise.

        Rounded to the two decimals every amount on screen and on paper is
        written to. Left raw it read `250.00000000000003` — a sum of
        rounded-looking numbers that was not the number underneath them."""
        if self.one_amount_unit() is None:
            return self.total_text(recipe)
        return round(float(self.ingredient_total(recipe)), 2)

    def update_objective(self, name, /, **fields):
        """Change a measurement in place. Its name is fixed (renaming would
        orphan every stored result), everything else can change, and every
        stored overall score is recalculated. The open batch is untouched:
        formulations do not depend on measurements."""
        obj = next((o for o in self.objectives if o['name'] == name), None)
        if obj is None:
            raise ValueError(wording.no_measurement_named(name))
        allowed = {'weight', 'goal', 'target', 'min_val', 'max_val', 'unit'}
        unknown = sorted(set(fields) - allowed)
        if unknown:
            raise ValueError(wording.cannot_change(", ".join(unknown)))
        merged = dict(obj)
        merged.update(fields)
        weight = float(merged.get('weight', 1.0))
        if weight <= 0:
            raise ValueError(wording.SHARE_REQUIRED_ERROR)
        min_val = float(merged.get('min_val', 0.0))
        max_val = float(merged.get('max_val', 10.0))
        if min_val >= max_val:
            raise ValueError(wording.scale_ends_error(min_val, max_val))
        goal = merged.get('goal', 'max')
        if goal == 'target':
            if merged.get('target') is None:
                raise ValueError(TARGET_REQUIRED_ERROR)
            target = float(merged['target'])
            if not (min_val <= target <= max_val):
                raise ValueError(_target_outside_message(target, min_val,
                                                         max_val))
        else:
            target = None
        obj.update({
            'weight': weight, 'goal': goal, 'target': target,
            'min_val': min_val, 'max_val': max_val,
            'unit': str(merged.get('unit', "") or "").strip(),
        })
        self._recompute_utilities()
        self.save()
        return obj

    def _shares_to_100(self):
        """Hold the one invariant 0.5.0 rests on: what each measurement is
        worth is its SHARE of the score, and the shares add up to 100.

        Before 0.5.0 an importance was any positive number and the ceiling
        was whatever they summed to — 2.50 for the sample's 1.5 and 1. The
        column on the grid is typed in percent, so there is one scale now
        and everything that can change the set of measurements comes
        through here: adding one, deleting one, typing the column, and
        opening a file written before the rule existed.

        `add_objective` is deliberately NOT one of them. Its `weight` is a
        number on whatever scale the caller is using, and a series of adds
        has no last one the model can recognise; normalizing after each
        would measure the second against a first already rewritten as 100.
        So a project assembled in memory keeps the scale it was assembled
        on, and is brought onto this one the moment it is opened — which is
        how every screen sees it, because every screen reads the project
        back off the file.

        It is a change of units and nothing else: every ratio, every
        closeness and therefore the ORDER of every formulation is untouched,
        and the score each one reads moves by the same factor. Idempotent,
        so a project already at 100 is left alone and its mtime with it.
        """
        total = sum(float(o['weight']) for o in self.objectives)
        if not self.objectives or total <= 0 or abs(total - 100.0) <= 1e-9:
            return
        for obj in self.objectives:
            obj['weight'] = float(obj['weight']) * 100.0 / total

    def measurements_by_importance(self):
        """Measurements as every screen orders them: most important first,
        ties in the order they were added."""
        return sorted(self.objectives, key=lambda o: -float(o['weight']))

    def share_of_score(self, name):
        """This measurement's importance as a fraction of the sum, in
        [0, 1]. Reads as the measurement's share of the score, not of a
        target's distance: two of the three goals have no target."""
        obj = next((o for o in self.objectives if o['name'] == name), None)
        if obj is None:
            raise ValueError(wording.no_measurement_named(name))
        total = sum(float(o['weight']) for o in self.objectives)
        return float(obj['weight']) / total if total else 0.0

    def share_percents(self):
        """Every measurement's share of the score in percent, to one
        decimal, adding up to 100, keyed by name.

        One decimal, as stored (0.8.0 e2e fixes D5, review M11; 03 M1):
        whole percents showed 50 / 30 / 20 while 50.4 / 29.6 / 20 was
        stored, and typing 50 over the 50 shown was not seen as a change.

        Largest remainder, not one round() each: three equally important
        measurements are 33.333 % apiece, and rounding them one at a time
        put "33.3 %" three times in a column headed Share of score — a
        column the reader adds up. The odd tenth goes to the measurement
        the screens list first, so the table reads top-heavy rather than
        arbitrarily."""
        ordered = self.measurements_by_importance()
        if not ordered:
            return {}
        exact = [1000 * self.share_of_score(o['name']) for o in ordered]
        # Floor in tenths (every share is >= 0); the 1e-6 keeps 50.4 stored
        # from reading as 503.999… tenths.
        tenths = [int(math.floor(v + 1e-6)) for v in exact]
        left = 1000 - sum(tenths)
        # Biggest fraction first; a tie goes to the one listed first.
        order = sorted(range(len(ordered)),
                       key=lambda i: (-(exact[i] - tenths[i]), i))
        for i in order[:max(0, left)]:
            tenths[i] += 1
        return {o['name']: tenths[i] / 10 for i, o in enumerate(ordered)}

    def share_text(self, name):
        """'60 %', '50.4 %' — this measurement's share of the score as
        stored, to one decimal, a whole share without its '.0'."""
        shares = self.share_percents()
        if name not in shares:
            # Keeps share_of_score's own refusal for an unknown name.
            self.share_of_score(name)
        text = f"{shares[name]:.1f}"
        return join_unit(wording.decimal_mark(
            text[:-2] if text.endswith(".0") else text), "%")

    def score_function_line(self):
        """The one line under the measurements grid that writes the score
        out, in the shares the reader typed and nothing else.

        It used to carry the importance as well — "1.5 (60 %) × Firmness" —
        because the two were different numbers. Since 0.5.0 they are one
        number, so the line says it once."""
        if not self.objectives:
            return ""
        # How closeness is worked out belongs in the expander below this
        # line, per goal: two of the three goals have no target at all, so a
        # sentence about distance from one was wrong on most screens. The
        # sentence itself is in wording, like every other word on a screen;
        # what is assembled here is the list of terms.
        terms = " + ".join(
            wording.score_term(self.share_text(o['name']), o['name'])
            for o in self.measurements_by_importance()
        )
        return wording.score_function_line(terms, self.utility_ceiling())

    def set_targets_source(self, text):
        """Remember where the measurement targets came from. Written only on
        a change: the box posts back on every render while it is open, and a
        save with nothing new would bump the file's mtime and make another
        open window see a false conflict."""
        value = "" if text is None else str(text).strip()
        if value == getattr(self, 'targets_source', ""):
            return
        self.targets_source = value
        self.save()

    def records(self, field):
        """Whether this project records `field` — one of vendor, sku, lot,
        actual."""
        return bool((getattr(self, 'recorded_fields', None) or {}).get(field))

    def set_records(self, field, on):
        """Turn one optional field on or off. Written only on a change, as
        every other box in Preparation and records is.

        Nothing already recorded is thrown away: a vendor typed before the
        box was turned off is still on the row, and turning it back on shows
        it again."""
        if field not in RECORD_FIELDS:
            raise ValueError(wording.no_such_field(field))
        fields = dict(getattr(self, 'recorded_fields', None)
                      or RECORD_FIELDS_OFF)
        if bool(fields.get(field)) == bool(on):
            return False
        fields[field] = bool(on)
        self.recorded_fields = fields
        self.save()
        return True

    def _backfill_recorded_fields(self, state=None):
        """What a project written before the boxes existed records.

        The rule is the reader's own work: a field that HAS something in it
        goes on, so nothing they typed disappears. Lot and Actual leave no
        mark on a project that simply never used them, so a project that has
        recorded a formulation keeps both — its sheets carried them, and a
        round already on a bench must come back the shape it went out.
        """
        if isinstance((state or {}).get('recorded_fields'), dict):
            stored = state['recorded_fields']
            self.recorded_fields = {name: bool(stored.get(name))
                                    for name in RECORD_FIELDS}
            return
        used = (getattr(self, 'recipe_history', None)
                or (state or {}).get('lots') or getattr(self, 'lots', None))
        self.recorded_fields = {
            'vendor': any(str(v.get('vendor') or "").strip()
                          for v in self.variables + [p for g in self.premixes.values() for p in g['parts']]),
            'sku': any(str(v.get('sku') or "").strip()
                       for v in self.variables + [p for g in self.premixes.values() for p in g['parts']]),
            'lot': bool(used),
            'actual': bool(used),
        }

    def set_method(self, text):
        """Remember how the formulation is made, in the order the bench does
        it. Written only on a change, exactly as the targets note is: the box
        posts back on every render while it is open.

        It is printed on the Round sheet under the title. Three formulations
        that must be made identically except for the amounts went to the
        bench with nothing on paper saying how."""
        value = "" if text is None else str(text).strip()
        if value == getattr(self, 'method', ""):
            return
        self.method = value
        self.save()

    def method_lines(self):
        """The method as the sheet prints it: one row per line the reader
        typed, blank lines dropped. [] when the project has none."""
        text = str(getattr(self, 'method', "") or "").strip()
        return [line.strip() for line in text.splitlines() if line.strip()]

    def closeness_details(self, index):
        """The best-formulation table, most important first: one dict per
        measurement with 'name', 'goal', 'measured' and 'off_by' as the
        strings the screen shows.

        Off by is only meaningful against a target. A 'higher is better'
        measurement has no target, so quoting its distance from the top of the
        range would read a good result as a failure; those rows show '—'.
        No formulation at `index` (None, negative, or past the end) returns
        an empty list rather than wrapping around or raising."""
        if index is None or index < 0:
            return []
        results = self.results_history[index] if index < len(self.results_history) else {}
        rows = []
        for obj in self.measurements_by_importance():
            # A "/10" is written once, on the measurement's own row label;
            # every other unit follows each number. Measured and Off by share
            # one number format, so 5 and 1 never read as 5 and 1.0.
            unit = unit_after_number(obj.get('unit'))
            name = label_with_unit(obj['name'], obj.get('unit'))
            is_target = obj['goal'] == 'target'
            goal = goal_text(obj)
            raw = results.get(obj['name'])
            if raw is None and not self.applies(obj, index):
                # Added after this formulation was recorded: never expected
                # of it, so it is not "not measured" either.
                rows.append({'name': name, 'goal': goal,
                             'measured': "—", 'off_by': "—"})
                continue
            if raw is None:
                # A result still to come reads "waiting"; one that will never
                # come (moved to Not scored) reads "not measured" (spec
                # 2026-09-30 §4).
                word = (wording.NOT_MEASURED if self.is_set_aside(index)
                        else wording.MEASURED_WAITING)
                rows.append({'name': name, 'goal': goal, 'measured': word,
                             'off_by': word if is_target else "—"})
                continue
            val = float(raw)
            measured = join_unit(wording.num(val), unit)
            if not is_target:
                rows.append({'name': name, 'goal': goal,
                             'measured': measured, 'off_by': "—"})
                continue
            delta = val - float(obj['target'])
            if abs(delta) < 1e-9:
                off_by = wording.ON_TARGET
            else:
                size = join_unit(wording.num(abs(delta)), unit)
                off_by = (wording.off_by_high(size) if delta > 0
                          else wording.off_by_low(size))
            rows.append({'name': name, 'goal': goal,
                         'measured': measured, 'off_by': off_by})
        return rows

    def _variable_deltas(self, recipe, ref_recipe, category=None, floor=0.005):
        """Every change from ref_recipe to recipe, as (name, change) pairs,
        the largest share of its own Lowest-Highest span first (0.8.0 e2e
        fixes B2, review M3): amounts and settings ranked together, so a
        Baking temperature +10.7 °C (27 % of its span) comes before Rolled
        oats −0.67 g (03 I6). bo_views._differences ranks the Why fold's
        Largest differences by this same rule.

        Only the varying rows: a held row is at one value in every new
        formulation, so it cannot be a change this Round made, and a
        calculated row (Fill to total among them) is the other rows'
        difference, not a change of its own (02 M7: "Water +0.01 g").
        `category` keeps to the ingredients or to the process settings;
        None takes both. A change smaller than `floor` is left out: below
        one display step it reads "0.00 g" (03 M6).

        A key missing from either side is read as the variable's 'absent'
        value — 0 for an ingredient, its baseline for a process setting —
        which is the rule _encode follows, so a setting added mid-run is not
        reported as having moved by the whole of that baseline. A categorical
        variable has no change to subtract and falls out here.

        Two changes of the same share keep the amounts first — they are
        weighed out before anything is dialled in — then set-up order, so
        they never swap between two runs of the same batch."""
        ranked = []
        for at, var in enumerate(self.varying_variables()):
            if category is not None and \
                    var.get('category', 'ingredient') != category:
                continue
            if var.get('type', 'continuous') != 'continuous':
                continue
            name = var['name']
            absent = var.get('_absent_value', 0.0)
            try:
                delta = (float(recipe.get(name, absent))
                         - float(ref_recipe.get(name, absent)))
            except (TypeError, ValueError):
                continue
            if abs(delta) < floor or abs(delta) < 1e-12:
                continue
            setting = var.get('category', 'ingredient') != 'ingredient'
            ranked.append(((-self._span_share(var, delta), setting, at), name, delta))
        ranked.sort(key=lambda t: t[0])
        return [(name, delta) for _, name, delta in ranked]

    @staticmethod
    def _span_share(var, delta):
        """|delta| as a share of the row's own Lowest-Highest span (0 for a
        row with none): the one footing amounts and settings are ranked on."""
        lo, hi = (float(b) for b in var['bounds'])
        return abs(float(delta)) / (hi - lo) if hi > lo else 0.0

    def best_formulation_no(self):
        """The number of the highest-scoring formulation, or None. Several
        screens name it, and they must all mean the same formulation."""
        i = self.best_index()
        return None if i is None else int(self.formulation_ids[i])

    def _best_recipe_index(self):
        """The best formulation's position while its amounts are on file, so
        that there is something to subtract from. None otherwise."""
        best = self.best_index()
        if best is None or best >= len(self.recipe_history):
            return None
        return best

    def _best_to_compare(self):
        """The best formulation's position while it is what the next batch is
        measured against. During the cold start it is not: those formulations
        are spread across the allowed amounts rather than stepped away from a
        best, so there is a best-so-far but nothing to compare with."""
        if self.complete_count() < COLD_START_RUNS:
            return None
        return self._best_recipe_index()

    def vs_best_text(self, recipe, n=3, scale_to=None, max_changes=None):
        """What this formulation changes from the best one so far: up to `n`
        amounts and up to SETTINGS_SHOWN process settings, the largest share
        of its own span first, amounts and settings ranked together (0.8.0
        e2e fixes B2, review M3: the cell and the Why fold rank alike, by
        _variable_deltas). The settings keep a count of their own, so
        widening the amounts does not also lengthen the list of dials. ''
        while there is no best.

        Each number wears its own variable's unit; an amount is written to
        the two decimals a balance works to and a setting is not, because no
        oven dial reads 180.00 (fmt_setting). A change that would read 0 at
        those decimals is left out.

        The order is read at the Formulation total, where the shares are
        the project's own, and so are the numbers without `scale_to`;
        `scale_to` rewrites this formulation AND the best one to that total
        before the numbers are written, so a change read beside a scaled
        table is the difference between two numbers the screen actually
        shows.

        `max_changes` keeps only the first that many (spec 2026-09-30 §3,
        review M14): the screen's table passes 2; the sheet never passes
        it."""
        import insights     # insights imports this module
        best = self._best_recipe_index()
        if best is None:
            return ""
        here, there = insights.at_total(self, recipe), insights.start_recipe(self, best)
        rank = {name: k for k, (name, _) in enumerate(self._variable_deltas(
            here, there, floor=0.0))}
        if scale_to is None:
            # Both at the Formulation total: a row stored at 500 g read
            # against a best made at 100 g listed five-fold changes (02
            # Round 3, review I3).
            mine, ref = here, there
        else:
            mine = self.scaled_recipe(recipe, scale_to)
            ref = self.scaled_recipe(self.recipe_history[best], scale_to)
        shown = self._variable_deltas(mine, ref)
        # In the order read at the total; a change only the scaled numbers
        # show (two rows of different totals rewritten to one) keeps its
        # place among them as ranked there, after the rest.
        shown.sort(key=lambda kv: rank.get(kv[0], len(rank)))
        variables = self._by_name()
        counts = {'ingredient': n, 'process': SETTINGS_SHOWN}
        parts = []
        for name, delta in shown:
            category = variables[name].get('category', 'ingredient')
            if counts.get(category, 0) <= 0:
                continue
            counts[category] -= 1
            size = (fmt_amount(abs(delta), self.unit_of(name)) if category == 'ingredient'
                    else fmt_setting(abs(delta), self.unit_of(name)))
            parts.append(wording.change_text(name, delta, size))
        if max_changes is not None:
            parts = parts[:max_changes]
        return ", ".join(parts)

    def suggestion_kind(self, recipe):
        """suggestion_role for a row of the open Round (or, with none open,
        of the next one): the first words of its Compared with cell."""
        return self.suggestion_role(recipe)

    def _recorded_before(self, before):
        """Every formulation recorded before Round `before`, at the
        Formulation total: scored, waiting, Not scored (kept in the records
        or never recorded) and the user's own alike. A row with no Round
        (typed in as a past formulation) counts as earlier. `before` None:
        every one on file."""
        import insights     # insights imports this module
        earlier = lambda r: before is None or r is None or int(r) < int(before)
        out = [insights.start_recipe(self, i)
               for i, r in enumerate(self.batch_history[:len(self.X_history)])
               if earlier(r)]
        out += [insights.at_total(self, row['recipe']) for row in self.skipped
                if row.get('recipe') and earlier(row.get(ROUND_FIELD))]
        return out

    def suggestion_role(self, recipe, before=None):
        """What a suggestion does, in one of three words (0.8.0 e2e fixes
        A2, review I3), by a distance rule that never asks the model — so
        it is shown whatever the Prediction check says, and the Compared
        with cell and the Why fold's Role column say the same word:

        - `refines the best`: within CLOSE_TO_THE_BEST of Best so far, or
          of a Repeat of it;
        - `explores`: more than FAR_FROM_TESTED from every formulation
          recorded before its Round (`_recorded_before`);
        - `balanced`: in between.

        The distance is insights.distance: the largest change over the
        varying rows, each as a share of its own Lowest-Highest span,
        calculated and Fill-to-total rows left out. Both sides are taken
        at the Formulation total (insights.at_total), so a Round made at
        500 g is not read at five times the size of a best made at 100 g
        (02 Round 3, review I3). A choice (categorical row) that differs
        is far.

        `before`: the Round the row belongs to; None reads the open Round
        (or, with none open, the next one). Until the cold start is over
        there is nothing to compare with, and every row says so."""
        import insights     # insights imports this module
        best = self._best_to_compare()
        if best is None:
            return wording.SUGGESTION_SPREAD
        if before is None and self.pending_batch:
            before = self.pending_batch_no
        mine = insights.at_total(self, recipe)
        near = lambda d: d is not None and d <= CLOSE_TO_THE_BEST + _ROLE_EPS
        top = insights.start_recipe(self, best)
        # Best so far's Repeats: the scored rows with its make-up.
        refs = [top] + [insights.start_recipe(self, i) for i in self.best_candidates()
                        if i != best and insights._same(
                            self, insights.start_recipe(self, i), top)]
        if any(near(insights.distance(self, mine, ref)) for ref in refs):
            return wording.SUGGESTION_CLOSE
        far = lambda d: d is None or d > FAR_FROM_TESTED + _ROLE_EPS
        if all(far(insights.distance(self, mine, r)) for r in self._recorded_before(before)):
            return wording.SUGGESTION_DIFFERENT
        return wording.SUGGESTION_BALANCED

    def compared_with_column(self):
        """The header of the what-is-it-trying column: the best formulation's
        number, or — while the cold start is still spreading formulations out
        — the allowed amounts they are spread across."""
        if self._best_to_compare() is None:
            return wording.COMPARED_WITH_ALLOWED
        return wording.compared_with_column(self.best_formulation_no())

    def compared_with_text(self, recipe, scale_to=None, own=False, prefix="",
                           max_changes=None, note=None):
        """One cell of the batch table, and the same line on the sheet: what
        kind of formulation this is, and the amounts that carry it.

        During the cold start nothing is listed. There is a best-so-far from
        the very first result, but these formulations were not stepped away
        from it — they are spread across the allowed amounts — so naming the
        amounts they happen to differ by would claim a reason nobody had.

        `own` marks a formulation the user typed. It is not a suggestion, so
        it has no kind: the app describing its own sampling ('spread across
        the allowed amounts') on a row somebody wrote out by hand was the
        app taking credit for their bench standard. The changes from the best
        still follow — those are a fact about the amounts.

        `prefix` (Minor 15, 2026-09-29 review) is text stuck onto the front
        of the cell, screen-only: every caller writing to the workbook (the
        formulation sheet) leaves it at "", so what is printed never carries
        it — only ui_batch's on-screen table passes one, for a suggestion
        near a formulation still waiting for results.

        `max_changes` (screen only, like `prefix`): vs_best_text's."""
        if own:
            # Persona fixes: a row with a note of its own says where it came
            # from ('Pilot batch 6.1 · EGBO'), not "Your own formulation".
            return prefix + wording.compared_with_cell(
                wording.own_source(display_note(note)),
                self.vs_best_text(recipe, scale_to=scale_to, max_changes=max_changes))
        kind = self.suggestion_kind(recipe)
        changes = ("" if kind == wording.SUGGESTION_SPREAD
                   else self.vs_best_text(recipe, scale_to=scale_to,
                                          max_changes=max_changes))
        return prefix + wording.compared_with_cell(kind, changes)

    def ingredient_total(self, recipe):
        """The formulation total: process settings are not amounts and are
        excluded. A formulation made before an ingredient was added counts
        it at its baseline (`_absent_value`), the amount it was made with."""
        return sum(float(recipe.get(v['name'], v.get('_absent_value', 0.0)))
                   for v in self.variables
                   if v.get('category', 'ingredient') == 'ingredient')

    def scaled_recipe(self, recipe, scale_to=None):
        """The same formulation written for a different formulation total. Every
        screen, sheet and download that shows a scaled amount goes through
        this, so what is printed always equals what is displayed.

        A row that is WORKED OUT is not scaled, it is worked out again at
        the new size: multiplying `= 5 + 0.1 × Flour` by two makes 14 where
        the formula says 9, and the row would then be the one thing on the
        sheet that does not do what the Formula cell says. The rows the
        search moves are scaled, `batch size` reads the new size, and the
        formulas are filled in after — which is what puts a balance row
        exactly on the size that was asked for.

        Which means the factor is not the ratio of the two sizes. A
        formula's constant term does not scale — `= 5 + 0.1 × Flour` keeps
        its 5 — so scaling the other rows by size/total lands the round
        NEXT to the size it was asked for, and every row on the sheet then
        wears a caption apologising for it. The factor is solved instead:
        the sum is linear in it, so there is exactly one that puts the
        total on the size, and it is the plain ratio whenever no formula
        holds a constant.
        """
        if scale_to is None:
            return dict(recipe)
        total = self.ingredient_total(recipe)
        if total <= 0:
            return dict(recipe)
        factor = self._scale_factor(recipe, float(scale_to), total)
        out = dict(recipe)
        for var in self.variables:
            if self.has_formula(var):
                continue
            ingredient = var.get('category', 'ingredient') == 'ingredient'
            # An ingredient this formulation predates was in it at its
            # baseline, and scales with the rest.
            value = float(recipe.get(var['name'],
                                     var.get('_absent_value', 0.0)
                                     if ingredient else 0.0))
            out[var['name']] = value * factor if ingredient else value
        return self.fill_formulas(out, batch=scale_to)

    def _scale_factor(self, recipe, scale_to, total):
        """What to multiply the rows the search moves by, so that the
        formulation adds up to `scale_to` once the formulas are worked out
        again at that size.

        The sum is linear in the factor: each row the search moves is worth
        its own gram plus whatever every formula reads it at, and what a
        formula holds that does NOT move with the rows — its constant, its
        `batch size` term, a process setting it reads — is the same number
        whatever the factor is. So one division answers it. The plain ratio
        comes back when nothing holds a constant, which is every project
        without a formula and every proportional formula there is.
        """
        names = {v['name'] for v in self.variables
                 if v.get('category', 'ingredient') == 'ingredient'}
        try:
            form = self._weighted_form(
                lambda name: 1.0 if name in names else 0.0)
        except (FormulaError, ValueError):
            return scale_to / total
        fixed_part = form.const + form.batch * scale_to
        moving = 0.0
        by_name = self._by_name()
        for name, coeff in form.terms.items():
            var = by_name.get(name)
            value = (_amount(recipe[name]) if name in recipe
                     else self._absent_amount(name))
            if var is not None and var.get('category',
                                           'ingredient') != 'ingredient':
                # A cook temperature is not an amount of anything and is
                # not scaled, so a formula reading one reads the same
                # number whatever the factor is.
                fixed_part += coeff * value
            else:
                moving += coeff * value
        if abs(moving) <= 1e-12:
            # Nothing the factor touches reaches the total — a balance row
            # makes every factor land on the size — so the rows keep the
            # proportions they came with.
            return scale_to / total
        factor = (scale_to - fixed_part) / moving
        return factor if factor > 0 else scale_to / total

    def _rewrites_amounts(self, own=False):
        """Whether a row is rewritten for a size on the way to the screen.

        Under a PROJECT default every suggestion is BUILT to the size — the
        cold start projects onto it and a warm round is snapped onto it — so
        there is nothing to rewrite, and a row that could not be snapped
        without breaking a limit stands at the band edge and says so. A
        formulation of the user's own is never rewritten either: the sheet
        told the bench to weigh out 20.62 g while the model learned the
        20.00 g that was typed, and the two disagreed about what was made.

        For the round on the bench this is now a NO-OP, and deliberately
        left standing rather than deleted. Until 0.5.0 the Batch size box
        scaled the picture and the stored rows kept the amounts the model
        proposed; `scale_round` moves the amounts themselves, so a sized
        round already sums to its size and rescaling it to that size is the
        identity (TestTheDisplayRescaleIsOnlyForOlderRounds pins it). What
        still needs the rescale is a round RECORDED before 0.5.0: its rows
        are as generated and its stored size is what its sheet was printed
        to, and tab 3 hands back what the bench weighed out.
        """
        return not own and not self.has_formulation_total()

    def shown_recipe(self, row, total):
        """(amounts, basis) — what one row of a batch is SHOWN and PRINTED
        at, and the total its `%` column is a share of.

        One accessor for the table, the summary sheet and the formulation
        sheets, so the paper in the technician's hand can never carry
        different numbers from the screen it was downloaded from. `basis` is
        None for a row shown at its own sum: each share is then of that
        formulation's own total, and the column still adds to 100.
        """
        recipe = row['recipe'] if isinstance(row, dict) and 'recipe' in row else row
        own = bool(isinstance(row, dict) and row.get('note'))
        if total is not None and self._rewrites_amounts(own):
            return self.scaled_recipe(recipe, total), float(total)
        return dict(recipe), None

    def total_mismatch(self, number, recipe, total):
        """'Formulation 4 adds up to 97.00 g, not the 100 g total.', or ''
        when it lands on it.

        Nothing is rescaled to hide the difference, so this line is the only
        thing that says it — under the batch table, and on the row's own
        sheet."""
        if total is None or self.one_amount_unit() is None:
            return ""
        made = self.ingredient_total(recipe)
        if round(made, 2) == round(float(total), 2):
            return ""
        return wording.total_mismatch_caption(
            number, join_unit(wording.num(made, 2), self.one_amount_unit() or ""),
            self.batch_total_text(total))

    def total_mismatch_lines(self, rows, total):
        """One line per row of a batch that does not add up to the total, in
        the order the table shows them."""
        lines = [self.total_mismatch(row['formulation'],
                                     self.shown_recipe(row, total)[0], total)
                 for row in self._batch_rows(rows)]
        return [line for line in lines if line]

    def _recompute_utilities(self):
        for i, results_dict in enumerate(self.results_history):
            if i < len(self.Y_history):
                self.Y_history[i] = self._compute_utility(
                    results_dict, self._number_at(i))

    def utility_ceiling(self):
        """The overall score a formulation that hits every goal would get:
        the sum of the shares, which is 100 for any project saved since
        0.5.0 (see set_shares and _rescale_shares_to_100)."""
        return float(sum(obj['weight'] for obj in self.objectives))

    def _results_at(self, index):
        return (self.results_history[index]
                if index < len(self.results_history) else {})

    def _number_at(self, index):
        return (int(self.formulation_ids[index])
                if index < len(self.formulation_ids) else None)

    @staticmethod
    def _applies_to(obj, formulation_no, results):
        """A measurement applies to a formulation unless it was added after
        that formulation was recorded (its number is in `not_for`) — and a
        value entered anyway makes it apply: a value only adds information.
        No number (None) means every measurement applies."""
        if results.get(obj['name']) is not None:
            return True
        return (formulation_no is None
                or int(formulation_no) not in (obj.get('not_for') or ()))

    def applies(self, obj, index):
        return self._applies_to(obj, self._number_at(index),
                                self._results_at(index))

    def waiting_on(self, index):
        """The measurements this formulation still needs, most important
        first: the ones that apply to it and have no value yet."""
        results = self._results_at(index)
        return [o['name'] for o in self.measurements_by_importance()
                if results.get(o['name']) is None and self.applies(o, index)]

    def not_expected(self, index):
        """The measurements added after this formulation was recorded and
        never entered on it: shown as a dash, never as not measured."""
        results = self._results_at(index)
        return [o['name'] for o in self.measurements_by_importance()
                if results.get(o['name']) is None
                and not self.applies(o, index)]

    def fully_measured(self, index):
        """True when every measurement that applies to this formulation has
        a number on its row. Only such a formulation teaches the suggestion
        model, competes for Best so far and trains Insights' Overall-score
        model: a missing measurement counts as zero in the score, so a
        formulation nobody finished measuring would be taught as a bad one.

        A row with no value for any current measurement (every one it was
        measured on has since been deleted) has nothing to be scored on and
        is never fully measured. With no measurements at all every row is,
        as it always was."""
        if not self.objectives:
            return True
        results = self._results_at(index)
        if not any(results.get(o['name']) is not None
                   for o in self.objectives):
            return False
        return not self.waiting_on(index)

    def waiting_rows(self):
        """Positions of the scored formulations still waiting for results."""
        return [i for i in range(len(self.Y_history))
                if not self.fully_measured(i)]

    def complete_count(self):
        """How many formulations have all their results: what the cold start
        counts towards COLD_START_RUNS."""
        return len(self.Y_history) - len(self.waiting_rows())

    def is_set_aside(self, index):
        """True when this recorded formulation was moved to Not scored while
        it waited for results (set_aside_formulation). It keeps its row, its
        Round and its partial values, and is left out exactly like a waiting
        one: no suggestion model, no Best so far, nothing on Insights. Once
        it has all its results — the value was entered, or the measurement
        it lacked was deleted — it is an ordinary formulation again."""
        no = self._number_at(index)
        return (no is not None and int(no) in self.set_aside
                and not self.fully_measured(index))

    def awaited_rows(self):
        """Positions of the formulations still waiting for results: the
        rows waiting_rows() leaves out of the model, minus the ones moved to
        Not scored. What every "waiting for" count on screen counts."""
        return [i for i in self.waiting_rows() if not self.is_set_aside(i)]

    def set_aside_formulation(self, formulation_no):
        """Move a recorded formulation that waits for results to Not scored:
        the sample is gone, or the value will never come. Nothing about the
        suggestions changes — a waiting row was never in the model — and
        entering the missing value, or wait_again(), undoes it."""
        index = self.index_of_formulation(formulation_no)
        if index is None:
            raise IndexError("There is no formulation at that position.")
        if self.fully_measured(index):
            raise ValueError(wording.formulation_has_all_results(formulation_no))
        self.set_aside = sorted(set(self.set_aside) | {int(formulation_no)})
        self.save()

    def wait_again(self, formulation_no):
        """Undo set_aside_formulation: the formulation waits for its results
        again."""
        self.set_aside = [n for n in self.set_aside if n != int(formulation_no)]
        self.save()

    def _live_set_aside(self):
        """set_aside with only the numbers that still mean something: a
        formulation on file that is still short of a result. Everything
        that takes a row away or completes it — the value entered, the
        measurement it lacked deleted, the row, its Round or a rewind —
        reaches save(), which prunes through this; left in, a stale number
        brought the flag back on a later edit (Task 3 review, M-1)."""
        live = []
        for n in self.set_aside:
            index = self.index_of_formulation(n)
            if index is not None and not self.fully_measured(index):
                live.append(int(n))
        return sorted(set(live))

    def has_every_measurement(self, index):
        """True when this formulation has a value for every current
        measurement: fully measured and scored without none of them."""
        return self.fully_measured(index) and not self.not_expected(index)

    def best_candidates(self):
        """Positions that may be Best so far, in history order: the
        formulations with a value for every current measurement. A
        formulation scored without one (recorded before it was added, or
        imported without it) keeps its rescaled score and still teaches the
        suggestions, but its score leaves out a measurement the others were
        judged on, so it is not compared with them (0.8.0 review: 97.47
        without Cook loss took the star from 90.50 with it).

        When no formulation has every measurement yet — a measurement was
        just added — the formulations with all the results that apply to
        them are compared instead, so the project keeps a Best so far; the
        screens then say what it is scored without."""
        full = [i for i in range(len(self.Y_history)) if self.fully_measured(i)]
        every = [i for i in full if not self.not_expected(i)]
        return every or full

    def best_index(self):
        """0-based index of the highest-scoring formulation among
        best_candidates(), or None.

        Only formulations with all their results are compared: a 6.2/7.1
        against targets of 6/7 scored 78.75 and a 5.4/6.2 scored 90.10 and
        took the star, because nobody had measured its cook loss yet. With
        none of them finished there is no best (0.8.0): the star, the Best
        so far heading and the Insights facts all used to land on a row
        whose score reads "waiting for results"."""
        pool = self.best_candidates()
        if not pool:
            return None
        return int(max(pool, key=lambda i: self.Y_history[i]))

    def predicted_utilities(self):
        """The model's (mean, sd) of the Overall score at every recorded
        formulation, in history order, on the score scale; None when it
        cannot be fitted: fewer than COLD_START_RUNS formulations with all
        their results, or a fit that fails (stable 940a0ce, A7).

        An observed score carries the panel's noise, so the highest one
        may be a lucky session; the model's mean pools the evidence of
        similar formulations. It trains on the rows _ask_optimize does,
        and runs on a forked RNG: it never moves the global torch state,
        and nothing in ask() reads it."""
        waiting = set(self.waiting_rows())
        keep = [i for i in range(len(self.X_history)) if i not in waiting]
        if len(keep) < COLD_START_RUNS:
            return None
        try:
            with torch.random.fork_rng():
                torch.manual_seed(0)
                bounds_tensor = self._get_bounds()
                dim = bounds_tensor.shape[1]
                train_X_norm = normalize(
                    torch.tensor(self.model_X(keep), dtype=torch.double),
                    bounds_tensor)
                train_Y = torch.tensor([self.Y_history[i] for i in keep],
                                       dtype=torch.double).unsqueeze(-1)
                input_tf = (Warp(d=dim, indices=list(range(dim)))
                            if self.robust else None)
                gp = self._build_gp(train_X_norm, train_Y, dim, input_tf)
                fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
                X = normalize(
                    torch.tensor(self.model_X(range(len(self.X_history))),
                                 dtype=torch.double), bounds_tensor)
                with torch.no_grad():
                    post = gp.posterior(X)
                mean = post.mean.squeeze(-1).tolist()
                sd = post.variance.clamp_min(0).sqrt().squeeze(-1).tolist()
            return [(float(m), float(d)) for m, d in zip(mean, sd)]
        except Exception:  # never block the kitchen on a model fit
            return None

    def finalists(self, k=3):
        """0-based positions of the k formulations the model predicts
        highest, among those with all their results and not set aside.
        Ties, and a project the model cannot be fitted on, fall back to the
        observed score. best_index() is unchanged: it stays observed."""
        pool = [i for i in range(len(self.Y_history))
                if self.fully_measured(i) and not self.is_set_aside(i)]
        pred = self.predicted_utilities()
        if pred is None:
            key = lambda i: (self.Y_history[i],)
        else:
            key = lambda i: (pred[i][0], self.Y_history[i])
        return sorted(pool, key=key, reverse=True)[:k]

    def best_scored_without(self):
        """The measurements Best so far is scored without: [] unless no
        formulation has every measurement yet (see best_candidates)."""
        best = self.best_index()
        return [] if best is None else self.not_expected(best)

    def best_so_far(self):
        """Running maximum of the Overall score over best_candidates(), one
        value per formulation: any other formulation repeats the value before
        it (None before the first)."""
        pool = set(self.best_candidates())
        out, cur = [], None
        for i, y in enumerate(self.Y_history):
            if i in pool:
                cur = float(y) if cur is None else max(cur, float(y))
            out.append(cur)
        return out

    def _measurement_column(self, obj):
        unit = str(obj.get('unit', "") or "")
        return f"{obj['name']} ({unit})" if unit else obj['name']

    def _amount_column(self, name, mark=False):
        """The table header for one variable, carrying that variable's own
        unit: `Water (ml)` beside `Pea protein (g)`, and a process setting
        with its own unit or none — a cook temperature must never read
        "Cook temperature (g)".

        `mark` adds the worked-out mark the printed sheets already carry:
        `Water · worked out (g)`. The mark lived only where the reader
        could not ask a question about it — on paper — and was missing from
        the one screen a click from Set up, so the round table and the
        sheets printed different names for the same row."""
        shown = (wording.worked_out_label(name)
                 if mark and self.has_formula(self._by_name().get(name, {}))
                 else name)
        unit = self.unit_of(name)
        return f"{shown} ({unit})" if unit else shown

    def _recorded_recipe(self, index):
        """What formulation `index` was actually made to.

        A formula row has no column in the encoded history — it left the
        search vector — so decoding alone would work it out AGAIN, from
        today's formula and today's batch size. That is what the NEXT
        formulation will hold, not what the bench weighed out last week.
        recipe_history keeps the amounts as they were recorded, so they are
        the truth wherever it has them and the decode fills in only the
        rest."""
        recipe = self._decode(self.X_history[index])
        recorded = (self.recipe_history[index]
                    if index < len(self.recipe_history) else {})
        for var in self._formula_rows():
            if var['name'] in recorded:
                recipe[var['name']] = recorded[var['name']]
        return recipe

    def _premix_totals(self, recipe):
        return {wording.premix_group_total_line(name):
                round(sum(float(recipe.get(p['name'], 0) or 0) for p in group['parts']), 2)
                for name, group in self.premixes.items() if group['mode'] == PREMIX_WEIGHED}

    def _amount_columns(self, recipe):
        amounts = {self._amount_column(v['name']):
                   (None if recipe.get(v['name']) is None else round(float(recipe[v['name']]), 2))
                   for v in self.variables}
        amounts.update(self._premix_totals(recipe))
        return amounts

    def history_frame(self, order=wording.SORT_BEST_FIRST,
                      include_amounts=False):
        """Every formulation — scored and left out — as the All formulations
        table shows them. `order` is 'Best first', 'Newest first' or
        wording.SORT_BATCH_ORDER's value. Round is a string in every row: a
        project that predates batches has blanks, and a mixed int/blank
        column renders inconsistently."""
        objs = self.measurements_by_importance()
        best_i = self.best_index()
        every = {i for i in range(len(self.X_history)) if self.has_every_measurement(i)}
        rows = []
        for i in range(len(self.X_history)):
            results = self.results_history[i] if i < len(self.results_history) else {}
            complete = self.fully_measured(i)
            ts = self.timestamps_history[i] if i < len(self.timestamps_history) else None
            batch = self.batch_history[i] if i < len(self.batch_history) else None
            row = {
                wording.BEST_SO_FAR_COLUMN: "★" if i == best_i else "",
                wording.ROUND_CAP: "" if batch is None else str(int(batch)),
                wording.FORMULATION_CAP: int(self.formulation_ids[i]),
                # Every measurement, then scored without one, then waiting
                # for results, then Not scored: a rescaled score sorted
                # among the full ones put an unstarred 97.47 above the star.
                "_rank": ((0 if i in every else 1) if complete
                          else 3 if self.is_set_aside(i) else 2),
                "_score": float(self.Y_history[i]),
                "_seq": i,
                "_batch": 0 if batch is None else int(batch),
            }
            for obj in objs:
                # A blank stays a number (NaN), so the column sorts as
                # numbers on screen. A measurement that does not apply to
                # this row is drawn as a dash by the Results table's own
                # formatting (ui_results), not written into the cell.
                row[self._measurement_column(obj)] = results.get(obj['name'])
            # A formulation still waiting shows what it waits for, never the
            # lowered number: a missing measurement counts as zero in it.
            row[wording.OVERALL_SCORE_COLUMN] = (
                wording.score_shown(self.Y_history[i]) if complete
                else wording.not_scored_missing(number_list(self.waiting_on(i)))
                if self.is_set_aside(i)
                else wording.waiting_for(number_list(self.waiting_on(i))))
            row[wording.DATE_RECORDED_COLUMN] = local_date(ts)
            row[self._sheet_column_word("NOTE")] = display_note(self.notes_history[i]) if i < len(self.notes_history) else ""
            if include_amounts:
                row.update(self._amount_columns(self._recorded_recipe(i)))
            rows.append(row)
        for k, s in enumerate(self.skipped):
            batch = s.get(ROUND_FIELD)
            row = {
                # Best is a star or nothing. "Not scored" belongs in the
                # Note column, which already carries it, and a Best column
                # with words in it read as a third kind of score.
                wording.BEST_SO_FAR_COLUMN: "",
                wording.ROUND_CAP: "" if batch is None else str(int(batch)),
                wording.FORMULATION_CAP: int(s['formulation']),
                "_rank": 3,
                "_score": float('-inf'),
                "_seq": len(self.X_history) + k,
                "_batch": 0 if batch is None else int(batch),
            }
            for obj in objs:
                row[self._measurement_column(obj)] = None
            row[wording.OVERALL_SCORE_COLUMN] = ""
            row[wording.DATE_RECORDED_COLUMN] = ""
            row[self._sheet_column_word("NOTE")] = display_note(s.get('note')) or wording.NOT_SCORED
            if include_amounts:
                row.update(self._amount_columns(s.get('recipe', {})))
            rows.append(row)
        columns = ([wording.BEST_SO_FAR_COLUMN, wording.ROUND_CAP,
                    wording.FORMULATION_CAP]
                   + [self._measurement_column(o) for o in objs]
                   + [wording.OVERALL_SCORE_COLUMN, wording.DATE_RECORDED_COLUMN,
                      self._sheet_column_word("NOTE")])
        if include_amounts:
            columns += [self._amount_column(v['name']) for v in self.variables]
            columns += list(self._premix_totals({}))
        if not rows:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(rows)
        for obj in objs:
            # A column with no value yet came out `object` (every cell None).
            column = self._measurement_column(obj)
            df[column] = df[column].astype(float)
        if order == wording.SORT_NEWEST_FIRST:
            df = df.sort_values("_seq", ascending=False)
        elif order == wording.SORT_BATCH_ORDER:
            df = df.sort_values(["_batch", wording.FORMULATION_CAP], ascending=[True, True])
        else:
            # Every measurement, scored without one, waiting, Not scored.
            df = df.sort_values(["_rank", "_score", "_seq"],
                                ascending=[True, False, True])
        return df[columns].reset_index(drop=True)

    def batch_frame(self, batch, scale_to=None, near_copies=None, max_changes=None):
        """The open batch as the make-these table: one row per formulation, one
        column per ingredient and setting carrying its own unit, and the total
        of the ingredients — one number while they share a unit, `340.00 g ·
        60.00 ml` when they do not. `scale_to` rewrites it for a different
        formulation total — display only, the stored row never changes.

        `near_copies` (Minor 15, 2026-09-29 review) is {formulation number:
        prefix text}, off by default: nothing here writes to the workbook,
        so a caller that never passes it — every one but ui_batch's own
        on-screen table — gets exactly today's cell, unchanged.
        `max_changes` is the same kind of argument: the on-screen table's
        Compared with names at most that many changes (spec 2026-09-30 §3)."""
        total_col = self.total_column()
        # The total closes the amounts you weigh out, so it sits with them,
        # before the settings you dial in — the order the sheet is filled in.
        ingredients = [v for v in self.variables
                       if v.get('category', 'ingredient') == 'ingredient']
        process = [v for v in self.variables if v.get('category') == 'process']
        rows = []
        read = self._batch_rows(batch)
        noted = any(r.get('note') for r in read)
        # What each formulation is trying, last: it is the only column of
        # words among the numbers, and it reads as the answer to the row
        # rather than another figure to weigh out.
        #
        # During the cold start there is nothing to compare with, and a
        # column headed 'Compared with the allowed amounts' whose every cell
        # repeated it word for word said one thing twice and told the reader
        # nothing about the row. The caption under the table says the first
        # five are spread out; the column comes back when it has a
        # formulation to name.
        trying = self.compared_with_column()
        if trying == wording.COMPARED_WITH_ALLOWED:
            trying = None
        for row in read:
            own = bool(row.get('note'))
            recipe, _ = self.shown_recipe(row, scale_to)
            item = {wording.FORMULATION_CAP: int(row['formulation'])}
            # Rounded in the FRAME, not only in the formatting: the reader
            # met 18.11529942207362 and a Total (g) of 250.00000000000003 on
            # the screen the bench weighs from, and a balance reads to two
            # decimals. A process setting is dialled in, not weighed, but
            # no dial reads 141.4638215303421 °C either (03 M3, 02 M2): at
            # most two decimals, the ones fmt_setting writes.
            for var in ingredients:
                item[self._amount_column(var['name'], mark=True)] = round(
                    float(recipe.get(var['name'], 0.0)), 2)
            item.update(self._premix_totals(recipe))
            if total_col is not None:
                item[total_col] = self._total_cell(recipe)
            for var in process:
                item[self._amount_column(var['name'])] = round(float(
                    recipe.get(var['name'], 0.0)), 2)
            if noted:
                item[wording.NOTE] = display_note(row.get('note', ""))
            if trying is not None:
                # The stored amounts, with the table's own total handed on:
                # the changes are then between two numbers the screen shows.
                prefix = ("" if own or not near_copies
                          else near_copies.get(row['formulation'], ""))
                item[trying] = self.compared_with_text(
                    row['recipe'], scale_to=scale_to, own=own, prefix=prefix,
                    max_changes=max_changes, note=row.get('note'))
            rows.append(item)
        columns = ([wording.FORMULATION_CAP]
                   + [self._amount_column(v['name'], mark=True)
                      for v in ingredients]
                   + ([total_col] if total_col is not None else [])
                   + [self._amount_column(v['name']) for v in process]
                   + ([wording.NOTE] if noted else [])
                   + ([trying] if trying is not None else []))
        return pd.DataFrame(rows, columns=columns)

    def recipe_lines(self, recipe, limit=None):
        """Ingredient/setting amounts for display: largest first, zero amounts
        omitted, as (name, amount) pairs. `limit` keeps the first N (the rest are
        summarised by the caller)."""
        pairs = []
        for k, v in recipe.items():
            try:
                amount = float(v)
            except (TypeError, ValueError):
                continue
            if amount != amount or amount == 0.0:   # NaN or exactly zero: not shown
                continue
            pairs.append((k, amount))
        items = sorted(pairs, key=lambda kv: kv[1], reverse=True)
        return items if limit is None else items[:limit]

    def parse_batch_results(self, df, batch, with_skipped=False, weighed=None):
        """Match an uploaded results sheet to the open batch.

        The sheet needs a Formulation column holding the global numbers from
        the downloaded workbook (results_from_workbook transposes the summary
        sheet into exactly this shape). `Recipe` and `Experiment` are
        accepted as legacy headers and read as 1-based positions in the
        batch. Every measurement needs its own column — an absent column is
        refused outright (a typo'd header would otherwise silently drop that
        measurement from every row). A blank cell in a column that IS present
        means that one result could not be scored, so the row is stored as a
        partial result; a row with nothing filled in is refused.

        A `Not scored` column is the sheet's own tick box: a row marked there
        is not a row missing its numbers, it is a formulation nobody scored,
        and it is kept apart rather than refused. Returns [(formulation
        number, {measurement: value}, note), ...], or that and the not-scored
        rows as [(number, note), ...] when `with_skipped` is set.

        `weighed` is what an uploaded workbook's Actual cells said, keyed by
        formulation number (UploadedWorkbook.actual). A row that has any is
        a row whose amounts are no longer the ones the app suggested, and
        its note says so in front of whatever the bench wrote.
        """
        rows = self._batch_rows(batch)
        numbers = [r['formulation'] for r in rows]
        norm = {str(c).strip().lower(): c for c in df.columns}
        # The Formulation column as either language heads it.
        headed = next((norm[w.lower()] for w in ("formulation",
                                                 *wording.accepted("FORMULATION_CAP"))
                       if w.lower() in norm), None)
        if headed is not None:
            key_col, legacy = headed, False
        elif "recipe" in norm:
            key_col, legacy = norm["recipe"], True
        elif "experiment" in norm:
            key_col, legacy = norm["experiment"], True
        else:
            raise ValueError(wording.SHEET_NEEDS_A_FORMULATION_COLUMN)
        col_for, missing = {}, []
        for obj in self.objectives:
            key = obj['name'].strip().lower()
            if key in norm:
                col_for[obj['name']] = norm[key]
            else:
                missing.append(obj['name'])
        if missing:
            raise ValueError(wording.sheet_missing_columns(
                number_list(missing), len(missing)))
        # A column headed with a measurement's name is that measurement, in
        # either language: a measurement called "Nota" is never the Note.
        note_col, skipped_col = (
            next((norm[w.lower()] for w in self._sheet_column_words(name)
                  if w.lower() in norm), None)
            for name in ("NOTE", "NOT_SCORED"))
        if len(df) == 0:
            raise ValueError(wording.SHEET_HAS_NO_ROWS)
        in_batch = number_list(numbers)
        # Which formulations came back with amounts of their own.
        weighed = {int(k): v for k, v in (weighed or {}).items()}
        parsed, skipped, seen = [], [], set()
        for _, sheet_row in df.iterrows():
            raw_no = sheet_row[key_col]
            try:
                as_float = float(raw_no)
            except (TypeError, ValueError):
                raise ValueError(
                    wording.formulation_number_not_whole(raw_no))
            if not as_float.is_integer():
                raise ValueError(
                    wording.formulation_number_not_whole(raw_no))
            number = int(as_float)
            if legacy:
                if not (1 <= number <= len(rows)):
                    raise ValueError(wording.formulation_not_in_round(
                        number, self.pending_batch_no, in_batch))
                number = numbers[number - 1]
            elif number not in numbers:
                raise ValueError(wording.formulation_not_in_round(
                    number, self.pending_batch_no, in_batch))
            if number in seen:
                raise ValueError(
                    wording.formulation_twice_in_the_sheet(number))
            seen.add(number)
            note = ""
            if note_col is not None:
                raw_note = sheet_row[note_col]
                if raw_note is not None and not (isinstance(raw_note, float)
                                                 and np.isnan(raw_note)):
                    note = str(raw_note).strip()
            if int(number) in weighed:
                note = wording.amounts_as_weighed_note(note)
            # As a project keeps it: the app's own words in English.
            note = stored_note(note)
            if skipped_col is not None and _is_ticked(sheet_row[skipped_col]):
                # The box was ticked on the sheet: no result to read, and
                # nothing wrong with the row.
                skipped.append((number, note))
                continue
            results = {}
            for name, col in col_for.items():
                val = sheet_row[col]
                if (val is None
                        or (isinstance(val, float) and np.isnan(val))
                        or str(val).strip() == ""):
                    continue
                try:
                    val = file_number(val)
                except (TypeError, ValueError):
                    raise ValueError(
                        wording.formulation_value_not_a_number(number, name,
                                                               val))
                obj = next(o for o in self.objectives if o['name'] == name)
                if not (obj['min_val'] <= val <= obj['max_val']):
                    # The same sentence the results grid refuses with.
                    raise ValueError(scale_outside_message(
                        wording.formulation_measurement(number, name), val,
                        obj['min_val'], obj['max_val'], obj.get('unit')))
                results[name] = val
            if not results:
                raise ValueError(
                    wording.formulation_has_no_measurements(number))
            parsed.append((number, results, note))
        return (parsed, skipped) if with_skipped else parsed

    def history_csv(self):
        """Every formulation the project holds as CSV — the ones with results
        and the not-scored ones — with the identity columns (Formulation,
        Round, Recorded, Overall score) and the Note.

        The download is a workbook now (all_formulations_workbook), and both
        write the one table history_export_frame builds. This is still the
        shape `Record a formulation you already made` accepts from a bench
        that keeps its own spreadsheet, and what those tests hand it.

        Amount and measurement columns carry their own units, exactly as the
        All formulations table and the batch sheets write them: a file whose
        "Water" column meant millilitres while the screen said "Water (ml)"
        was the one place in the app an amount had no unit on it. Measurements
        run by importance, as they do on every screen.

        A not-scored formulation is here too, with its amounts, its note and
        blank measurement cells: it has a number and it is part of the record,
        and leaving it out made the file disagree with the table it was
        downloaded from.

        Amount columns come from the re-encoded history (as history_frame
        does), not raw recipe_history: an ingredient added mid-project is
        backfilled to 0 in X_history for earlier rows, while recipe_history is
        never backfilled and would export a blank there.
        """
        frame = self.history_export_frame().copy()
        for column in frame.columns:
            frame[column] = frame[column].map(_escape_csv_text)
        # A header is a cell too: an ingredient named "=1+1" heads "=1+1 (g)".
        frame.columns = [_escape_csv_text(c) for c in frame.columns]
        return frame.to_csv(index=False)

    # ------------------------------------------------------------------ #
    #  The workbook
    # ------------------------------------------------------------------ #

    def _ingredients(self):
        return [v for v in self.variables
                if v.get('category', 'ingredient') == 'ingredient']

    def ingredient_names(self):
        """Every ingredient's name, in set-up order.

        The screens ask this twice over — the amount-limit picker and tab
        3's "not used" line — and each had written the category filter out
        again beside an accessor that already knew it. The properties grid
        has its own, property_grid_names: an amount limit and the "not
        used" line are both about rows the search moves, and a portioned
        pre-mix's row is one of those; the properties grid is about names
        that carry a figure, and that row is not one."""
        return [v['name'] for v in self._ingredients()]

    def property_grid_names(self):
        """The rows the properties grid holds: every ingredient, with a
        portioned pre-mix's own row replaced by its parts.

        The pre-mix's row holds no figure of its own — it IS its parts,
        rolled up by share (property_value) — so there is nothing for the
        grid to open a cell on there; the parts are names that do carry
        one. A weighed pre-mix's parts are already rows and need no such
        swap. A part named by more than one portioned pre-mix, or one that
        is also a row of its own because it is part of a weighed group too,
        is named once."""
        names, seen = [], set()
        for var in self._ingredients():
            name = var['name']
            premix = self.premixes.get(name)
            if premix and premix.get('mode') == PREMIX_PORTIONED:
                for part in premix['parts']:
                    if part['name'] not in seen:
                        seen.add(part['name'])
                        names.append(part['name'])
                continue
            if name not in seen:
                seen.add(name)
                names.append(name)
        return names

    def _process_settings(self):
        return [v for v in self.variables if v.get('category') == 'process']

    def _percent_of(self, recipe, var, total):
        """`%` — one amount as a share of the formulation total, to one
        decimal. The share is of the total the sheet was written to, so the
        column adds up to 100 for the numbers printed beside it. Where the
        ingredients are in more than one unit there is no one total to be a
        share of, so each amount is a share of its own unit's total."""
        amount = float(recipe.get(var['name'], 0.0))
        if total is not None and self.one_amount_unit() is not None:
            base = float(total)
        else:
            base = dict(self.unit_totals(recipe)).get(self.unit_of(var['name']), 0.0)
        if not base:
            return None
        return round(amount / float(base) * 100.0, 1)

    def _measurement_sheet_label(self, obj):
        """'Firmness, target 6 N' — how a measurement heads its row on the
        summary sheet and its line on a formulation's own sheet. An uploaded
        workbook is matched back on this exact text."""
        return wording.sheet_measurement_label(
            entry_label(obj['name'], obj.get('unit')), goal_line(obj))

    def workbook_bytes(self, batch, total=None, sized=False, print_pack=True):
        """The open round as one Excel file: a summary sheet the whole round
        is weighed out from, and one sheet per formulation to carry, tick and
        write on.

        `total` is the batch size every formulation is made to — the
        project's default, or the one typed on the round screen — and the
        amounts are written for it, so the file and the screen can never show
        different numbers. With no size the amounts are as generated and each
        `%` is a share of that formulation's own sum. `sized` says the box
        has already moved these rows onto `total` (see _rewritten); it only
        decides which cautions the sheets carry.

        The file comes back the same way: the summary sheet's Measured cells
        are read straight back off it by results_from_workbook.
        """
        rows = self._batch_rows(batch)
        book = Workbook()
        summary = book.active
        summary.title = wording.batch_sheet_name(self.pending_batch_no)
        self._write_summary_sheet(summary, rows, total, sized)
        for row in rows:
            self._write_formulation_sheet(
                book.create_sheet(
                    wording.formulation_sheet_name(row['formulation'])),
                row, total, sized)
        for index, (name, title) in enumerate(self._premix_sheet_names(
                [row['formulation'] for row in rows]).items()):
            self._write_premix_sheet(book.create_sheet(title, index), name, rows, total)
        import workbook_flow
        workbook_flow.stamp(book, self, rows, total)
        if not print_pack:
            book = workbook_flow.compact(
                book, self, rows,
                note=self.scaled_amounts_note(rows, total, sized))
        custom_records.append_workbook(book, self, rows, print_pack)
        workbook_flow.hide_metadata(book)
        book.active = 0
        _keep_text_cells(book)
        buffer = io.BytesIO()
        book.save(buffer)
        return buffer.getvalue()

    def _premix_sheet_names(self, numbers, summary_name=None, prefix=None):
        """{pre-mix: its sheet name}. `prefix` names them as another
        language does (workbook_flow.in_this_language); else this run's."""
        reserved = {str(summary_name or wording.batch_sheet_name(
            self.pending_batch_no)).lower()}
        reserved.update(wording.formulation_sheet_name(n).lower() for n in numbers)
        names = {}
        for name in self.premix_grid_order():
            if self.premixes[name]['mode'] != PREMIX_PORTIONED:
                continue
            base = re.sub(r'[\\/*?:\[\]]', '-', wording.premix_sheet_name(name)
                          if prefix is None else prefix + name)
            base = base.strip("'")[:31].rstrip("'")
            title, suffix = base, 1
            while title.lower() in reserved:
                suffix += 1
                tail = f" ({suffix})"
                title = base[:31 - len(tail)] + tail
            reserved.add(title.lower())
            names[name] = title
        return names

    def _write_premix_sheet(self, sheet, name, rows, total):
        need = sum(round(float(self.shown_recipe(row, total)[0].get(name, 0)
                               or 0.0), 2) for row in rows)
        amount = self.premix_make_quantity(need, name)
        unit = self.unit_of(name) or self.amount_unit
        # The make quantity is a round number by construction (the next 5 g
        # up), so it is written as one: `make 100 g`, not `make 100.00 g`.
        # The need beside it is an amount and keeps the two decimals.
        title = _write_cell(sheet, 1, 1, wording.premix_sheet_title(
            name, join_unit(wording.num(amount), unit),
            join_unit(wording.num(need, 2), unit)))
        title.font = _TITLE_FONT
        # Part, Amount, % of pre-mix, and then only the columns this
        # project asks for. Vendor and SKU printed empty on every page of
        # every round wasted 44 characters of width on a sheet that already
        # runs to six columns.
        headers = [wording.PART_LABEL, f"{wording.AMOUNT_COLUMN} ({unit})",
                   wording.PREMIX_SHARE_LABEL]
        # What was really weighed into the bowl. The bench could record that
        # it scooped 70.2 g of Dry blend and not that it weighed 140.0 g of
        # pea protein into it.
        actual_at = len(headers) + 1 if self.records('actual') else None
        if actual_at:
            headers.append(self._actual_column_head())
        lot_at = len(headers) + 1 if self.records('lot') else None
        if lot_at:
            headers.append(wording.LOT_COLUMN)
        vendor_at = len(headers) + 1 if self.records('vendor') else None
        if vendor_at:
            headers.append(wording.VENDOR_LABEL)
        sku_at = len(headers) + 1 if self.records('sku') else None
        if sku_at:
            headers.append(wording.SKU_LABEL)
        # Written after the headers, because it names them: a line about
        # cells the page does not carry sends the reader hunting.
        _write_banner(sheet, 2, 1, wording.premix_write_in_note(
            self._actual_column_head() if actual_at else None,
            lot=bool(lot_at)), len(headers))
        for c, header in enumerate(headers, 1):
            _write_cell(sheet, 3, c, header, bold=True)
        parts = self.premix_parts(name, self.pending_batch_no)
        shares = sum(p['share'] for p in parts) or 100.0
        lots = self.lots.get(self.pending_batch_no, {})
        r = 4
        printed = 0.0
        for part in parts:
            # The parts are scaled to what is MADE, not to what the round
            # takes out of it, and the Total adds the printed numbers: a
            # bench that checks its arithmetic must not chase a gram that
            # rounding put there.
            weighed = round(amount * part['share'] / shares, 2)
            printed += weighed
            _write_cell(sheet, r, 1, part['name'])
            _write_cell(sheet, r, 2, weighed, number_format=_TWO_DP)
            _write_cell(sheet, r, 3, round(part['share'] * 100 / shares, 2),
                        number_format=_TWO_DP)
            if actual_at:
                _write_in_cell(sheet, r, actual_at)
            if lot_at:
                _write_in_cell(sheet, r, lot_at, lots.get(part['name'])).data_type = 's'
            if vendor_at:
                _write_cell(sheet, r, vendor_at, part.get('vendor') or None)
            if sku_at:
                _write_cell(sheet, r, sku_at, part.get('sku') or None)
            r += 1
        _write_cell(sheet, r, 1, wording.TOTAL_LABEL, bold=True)
        _write_cell(sheet, r, 2, round(printed, 2), bold=True,
                    number_format=_TWO_DP)
        _write_cell(sheet, r, 3, 100.0, bold=True, number_format=_TWO_DP)
        r += 2
        # The pre-mix's own lot. The Round sheet has a Lot box against this
        # pre-mix's row — a thing the bench made itself, which has no lot
        # until somebody writes one here.
        for label in (([wording.PREMIX_LOT_LABEL] if self.records("lot") else [])
                      + [wording.PREMIX_BLENDED_BY_LABEL, wording.PREMIX_BLENDED_ON_LABEL,
                         wording.PREMIX_BLEND_TIME_LABEL]):
            _write_cell(sheet, r, 1, label, bold=True)
            _write_in_cell(sheet, r, 2, lots.get(name) if label == wording.PREMIX_LOT_LABEL else None).data_type = 's'
            r += 1
        _set_widths(sheet, [34, 20, 18] + [18, 18, 24, 20][:len(headers) - 3])
        sheet.freeze_panes = "B4"
        sheet.print_title_rows = "$1:$3"
        _fit_to_page(sheet, r, len(headers))
        _protect(sheet)

    def _sheet_date(self):
        """The date the sheets are for: when the batch was generated, when
        its first formulation was recorded if it has been closed since, and
        today for a batch with neither. It is on the summary's title line
        because two printouts of Round 2 cannot otherwise be told apart."""
        created = getattr(self, 'pending_batch_created', None)
        if created:
            # Stored as an ISO date; written in this language's form.
            try:
                return wording.date_shown(date.fromisoformat(str(created)))
            except ValueError:
                return str(created)
        for i, batch in enumerate(self.batch_history):
            if (batch == self.pending_batch_no
                    and i < len(self.timestamps_history)):
                return local_date(self.timestamps_history[i])
        return wording.date_shown(datetime.now().astimezone())

    def _shows_shares(self):
        """Whether the sheets carry a `%` column. An amount is a share of the
        formulation total, and a project whose ingredients are in more than
        one unit has no one total to be a share of — its Total cell reads
        '50.00 ml · 25.00 g', and a column of percentages beside it would be
        arithmetic nobody can check."""
        return self.has_ingredients() and self.one_amount_unit() is not None

    def _variable_column_head(self):
        """What heads the column of names on the summary sheet: a project
        with process settings in it has them in that column too, and filing
        a cook temperature under 'Ingredient' made the sheet disagree with
        every screen that names the pair."""
        return (wording.INGREDIENT_OR_SETTING_LABEL
                if self._process_settings() else wording.KIND_INGREDIENT)

    def _sheet_ingredient_label(self, name, mark=False):
        """How an ingredient is named on a sheet. With one unit the column
        header carries it ('Amount (g)') and the row stays bare; with two the
        unit has to ride on every row, or 40 of water and 25 of powder read
        as one column of numbers.

        `mark` adds the worked-out mark, and it goes on the NAME with the
        unit behind it — `Water · worked out (g)` — which is the one shape
        the screen, the round table and every sheet now use. One row wore
        three different labels."""
        if self._shows_shares():
            return wording.worked_out_label(name) if mark else name
        return self._amount_column(name, mark=mark)

    def _actual_column_head(self):
        """'Actual (g)' — the header of the column the bench writes what it
        really weighed into, carrying the unit the Amount column beside it
        carries. Over the settings block it is a bare 'Actual': a cook
        temperature and a proving time share no unit, and each setting's
        row says its own."""
        unit = self.one_amount_unit()
        return (f"{wording.ACTUAL_COLUMN} ({unit})" if unit
                else wording.ACTUAL_COLUMN)

    def _vendor_line(self, var):
        """'Acme · PP-80' — where an ingredient was bought, printed under
        its name on the page the bench carries. Blank when the project
        never said."""
        return " · ".join(part for part in (str(var.get('vendor') or "").strip() if self.records('vendor') else "",
                                            str(var.get('sku') or "").strip() if self.records('sku') else "")
                          if part)

    def _write_summary_sheet(self, sheet, rows, total, sized=False):
        """One column per formulation, one row per ingredient: the sheet a
        bench weighs a whole batch out from, and the one it writes the
        results back onto.

        Row 1 says which batch of which project this is and when it was
        asked for; row 2 says which cells can be written in; row 3 is the
        header the upload finds the formulations by.

        Beside the amounts sit the Lot cells — one per ingredient, not one
        per formulation: a round is weighed out of the sacks that are open
        that morning — and, where the project says so, the vendor and SKU
        that name what to reach for.
        """
        ingredients, process = self._ingredients(), self._process_settings()
        objs = self.measurements_by_importance()
        # What each column is weighed out at, and the total its % is a share
        # of. A row shown at its own sum has no total to be a share of, so
        # its column is a share of that formulation instead.
        shown = [self.shown_recipe(row, total) for row in rows]
        recipes = [recipe for recipe, _ in shown]
        bases = [basis for _, basis in shown]
        shares = self._shows_shares()
        stride = 2 if shares else 1

        def column(j, offset=0):
            return 2 + stride * j + offset

        # The write-in columns, after the last formulation: the Lot wherever
        # anything is weighed out, and the vendor and the SKU only where the
        # project holds them. A column of blanks on every sheet is a column
        # nobody reads, and a project of process settings alone weighs
        # nothing out of any sack.
        lot_column = (2 + stride * len(rows)
                      if ingredients and self.records('lot') else None)
        after_lot = lot_column or (2 + stride * len(rows) - 1)
        vendor_column = (after_lot + 1
                         if ingredients and self.records('vendor')
                         and any(str(v.get('vendor') or "").strip()
                                 for v in ingredients) else None)
        sku_column = ((vendor_column or after_lot) + 1
                      if ingredients and self.records('sku')
                      and any(str(v.get('sku') or "").strip()
                              for v in ingredients) else None)
        last_column = (sku_column or vendor_column or lot_column
                       or 1 + stride * len(rows))

        title = _write_cell(sheet, 1, 1, wording.summary_title(
            self.pending_batch_no, self.project_name, self._sheet_date(),
            self.batch_total_text(total)))
        title.font = _TITLE_FONT
        # Under the title, because the Lot cells are up here in the amounts
        # and the Measured cells are pages below: one line about the whole
        # sheet belongs where the sheet starts. It names this sheet's own
        # cells; the Actual cells are named on the pages that carry them.
        # ...and, first, the line that says these numbers are not the ones
        # on the grid. The screen says it the moment the Batch size box
        # moves; the sheets printed from those numbers said it nowhere, so a
        # bench read a method and a set of unfamiliar amounts with nothing
        # reconciling them.
        _write_banner(sheet, 2, 1, " ".join(
            line for line in (self.scaled_amounts_note(rows, total, sized),
                              wording.summary_write_in_note(lot=bool(lot_column)))
            if line), last_column)

        # The first column carries the settings too when the project has
        # any: they were filed silently under "Ingredient".
        _write_cell(sheet, 3, 1, self._variable_column_head(), bold=True)
        for j, row in enumerate(rows):
            _write_cell(sheet, 3, column(j),
                        wording.formulation_sheet_name(row['formulation']),
                        bold=True)
            if shares:
                _write_cell(sheet, 3, column(j, 1), wording.PERCENT_COLUMN,
                            bold=True)
        if lot_column:
            _write_cell(sheet, 3, lot_column, wording.LOT_COLUMN, bold=True)
        if vendor_column:
            _write_cell(sheet, 3, vendor_column, wording.VENDOR_LABEL,
                        bold=True)
        if sku_column:
            _write_cell(sheet, 3, sku_column, wording.SKU_LABEL, bold=True)

        r = 4
        for group, var in self._formulation_ingredient_lines():
            if var is None:
                _write_cell(sheet, r, 1, wording.premix_group_line(group), bold=True)
                r += 1
                continue
            if var == 'total':
                label = wording.premix_group_total_line(group)
                _write_cell(sheet, r, 1, label, bold=True)
                for j, recipe in enumerate(recipes):
                    _write_cell(sheet, r, column(j), self._premix_totals(recipe)[label],
                                bold=True, number_format=_TWO_DP)
                r += 1
                continue
            label = self._amount_column(var['name'],
                                        mark=self.has_formula(var))
            _write_cell(sheet, r, 1, label, bold=True)
            for j, recipe in enumerate(recipes):
                _write_cell(sheet, r, column(j),
                            round(float(recipe.get(var['name'], 0.0)), 2),
                            number_format=_TWO_DP)
                if shares:
                    _write_cell(sheet, r, column(j, 1),
                                self._percent_of(recipe, var, bases[j]),
                                number_format=_ONE_DP)
            # One lot for the round, written once on the row it belongs to
            # — except a portioned pre-mix, which the bench MADE: its lot is
            # written on the page that makes it, and a second box here is a
            # second answer to one question.
            if lot_column:
                if (var['name'] in self.premixes
                        and self.premixes[var['name']]['mode']
                        == PREMIX_PORTIONED):
                    _write_cell(sheet, r, lot_column,
                                wording.PREMIX_LOT_ON_ITS_PAGE)
                elif self.has_formula(var):
                    # Water has no lot number at a bench, and a calculated
                    # row is not weighed from a container with one on it.
                    pass
                else:
                    _write_in_cell(sheet, r, lot_column, self.lots.get(self.pending_batch_no, {}).get(var['name'])).data_type = 's'
            if vendor_column:
                _write_cell(sheet, r, vendor_column,
                            str(var.get('vendor') or "").strip() or None)
            if sku_column:
                _write_cell(sheet, r, sku_column,
                            str(var.get('sku') or "").strip() or None)
            r += 1
        if ingredients:
            _write_cell(sheet, r, 1, self.total_column(), bold=True)
            for j, recipe in enumerate(recipes):
                cell = _write_cell(sheet, r, column(j),
                                   self._total_cell(recipe), bold=True)
                if shares:
                    cell.number_format = _TWO_DP
                    _write_cell(sheet, r, column(j, 1), 100.0, bold=True,
                                number_format=_ONE_DP)
            r += 1
        # The caution belongs with the amounts it is about, directly under
        # them — not at the foot of the sheet, under the signature line. A
        # row that does not add up to the total says so on its own line: the
        # bench weighs out what is printed above, and nothing else on the
        # page would say the column is not the total in the title.
        for line in (self.scaled_caution_lines(rows, total, sized)
                     + self.total_mismatch_lines(rows, total)):
            _write_cell(sheet, r, 1, line)
            r += 1
        # Said once, only when a row on the sheet is one: the rest of a
        # project with no formula has nothing worked out to explain.
        if self._formula_rows():
            _write_cell(sheet, r, 1, self.worked_out_note())
            r += 1
        # The method, once, under the amounts: three formulations that must
        # be made identically except for the amounts went to the bench with
        # nothing on the page saying how.
        method = self.method_lines()
        if method:
            _write_cell(sheet, r, 1, wording.METHOD_SHEET_HEADING, bold=True)
            r += 1
            for line in method:
                _write_banner(sheet, r, 1, line, last_column)
                r += 1
            r += 1
        # The settings are on the sheet too: they are dialled in, not weighed
        # out, so they carry no share of the total and no colour — and they
        # are under a heading of their own, the way each formulation's page
        # already puts them. Directly under `Total (g) 100.00`, with no
        # number format of its own, `109.04` read for a moment as another
        # mass.
        if process:
            _write_cell(sheet, r, 1, wording.SETTINGS_SHEET_HEADING, bold=True)
            for j, row in enumerate(rows):
                _write_cell(sheet, r, column(j),
                            wording.formulation_sheet_name(row['formulation']),
                            bold=True)
            r += 1
            for var in process:
                _write_cell(sheet, r, 1, self._amount_column(var['name']), bold=True)
                for j, recipe in enumerate(recipes):
                    # A setting is dialled in, not weighed: two decimals at
                    # most, as fmt_setting writes it on every screen.
                    _write_cell(sheet, r, column(j),
                                round(float(recipe.get(var['name'], 0.0)), 2))
                r += 1
            step = self.settings_step_note()
            if step:
                _write_banner(sheet, r, 1, step, last_column)
                r += 1
            r += 1

        unit = self.one_amount_unit()
        total_head = (f"{wording.ROUND_TOTAL_COLUMN} ({unit})" if unit
                      else wording.ROUND_TOTAL_COLUMN)
        # Two blocks, because the numbers under them mean two different
        # things. A pre-mix's make quantity IS weighed, once, at the number
        # printed; everything else is three formulations added up and is
        # never weighed at that number anywhere.
        made = self.round_make_quantities(rows, total)
        if made:
            _write_cell(sheet, r, 1, wording.MAKE_FOR_ROUND_HEADING, bold=True)
            r += 1
            _write_cell(sheet, r, 1, wording.PREMIXES_HEADING, bold=True)
            _write_cell(sheet, r, 2, (f"{wording.AMOUNT_COLUMN} ({unit})"
                                      if unit else wording.AMOUNT_COLUMN),
                        bold=True)
            r += 1
            for name, make, need in made:
                _write_cell(sheet, r, 1, wording.premix_sheet_title(
                    name, join_unit(wording.num(make), unit),
                    join_unit(wording.num(need, 2), unit)))
                _write_cell(sheet, r, 2, round(make, 2),
                            number_format=_TWO_DP)
                r += 1
            r += 1
        on_hand = self.round_on_hand_totals(rows, total)
        if on_hand:
            _write_cell(sheet, r, 1, wording.HAVE_ON_HAND_HEADING, bold=True)
            r += 1
            _write_cell(sheet, r, 1, wording.KIND_INGREDIENT, bold=True)
            _write_cell(sheet, r, 2, total_head, bold=True)
            r += 1
            for name, amount in on_hand:
                _write_cell(sheet, r, 1, name)
                _write_cell(sheet, r, 2, round(amount, 2), number_format=_TWO_DP)
                r += 1
            _write_banner(sheet, r, 1, wording.HAVE_ON_HAND_CAPTION,
                          last_column)
            r += 2

        # The block is headed in the word the app uses for it everywhere
        # else — the same heading the formulation pages give it — so
        # "write in the Measured cells" names something the reader can see
        # on the sheet, and the line under it says what mark the app will
        # read, which is the one thing the paper cannot be asked.
        _write_cell(sheet, r, 1, wording.MEASUREMENTS_SHEET_HEADING,
                    bold=True)
        r += 1
        _write_banner(sheet, r, 1, wording.SHEET_WRITE_IN_NOTE, last_column)
        r += 1
        # The formulation names again, directly above the cells they are
        # the heading for. They are otherwise seven rows up with a % column
        # in between, and the bench had to count columns back up the page
        # to know which formulation a firmness belonged to.
        _write_cell(sheet, r, 1, wording.MEASUREMENT_COLUMN, bold=True)
        for j, row in enumerate(rows):
            _write_cell(sheet, r, column(j),
                        wording.formulation_sheet_name(row['formulation']),
                        bold=True)
        r += 1
        for obj in objs:
            _write_cell(sheet, r, 1, self._measurement_sheet_label(obj))
            for j in range(len(rows)):
                _write_in_cell(sheet, r, column(j))
            r += 1
        # The label is the words; the BOX is in the cell the pen can reach.
        # Printed into the locked label, the one thing the instruction asked
        # the reader to mark was the one cell the sheet would not take a
        # mark in.
        _write_cell(sheet, r, 1, wording.NOT_SCORED_CHECKBOX_SHEET)
        for j in range(len(rows)):
            _write_in_cell(sheet, r, column(j), wording.TICK_BOX)
        r += 1
        _write_cell(sheet, r, 1, wording.NOTE)
        for j, row in enumerate(rows):
            _write_in_cell(sheet, r, column(j), display_note(row.get('note')) or None,
                           wrap=True)
        r += 1
        _write_cell(sheet, r, 1, wording.SUMMARY_TICK_NOTE)
        r += 2
        # This is the page the whole round is weighed out from and the page
        # the Lot numbers are written on, and it came back from the bench
        # with nothing on it to say whose work it was.
        _write_in_cell(sheet, r, 1, wording.MADE_BY_FOOTER)

        # The Lot is written in, so it gets a hand's width; the vendor and
        # the SKU are printed, so they get the width of what they say —
        # capped, because one long supplier name must not push the sheet
        # onto a second page.
        def printed_width(key):
            longest = max([len(str(v.get(key) or "").strip())
                           for v in ingredients] or [0])
            return min(30, max(12, longest + 4))

        extra = []
        if lot_column:
            extra.append(14)
        if vendor_column:
            extra.append(printed_width('vendor'))
        if sku_column:
            extra.append(printed_width('sku'))
        _set_widths(sheet, [34] + ([14, 7] if shares else [18])
                    * max(1, len(rows)) + extra)
        sheet.freeze_panes = "B4"
        # The title and the header ride on every printed page: page two of a
        # wide batch is a grid of numbers with nothing to read it by.
        sheet.print_title_rows = "$1:$3"
        # A batch of six formulations is twelve columns wide; portrait would
        # print it in slices.
        _fit_to_page(sheet, r, last_column, landscape=len(rows) > 2)
        _protect(sheet)

    def _formulation_ingredient_lines(self):
        """Group weighed parts without ever printing their mass twice.

        The make-up is the ROUND's, not today's — every other sheet writer
        reads `premix_parts(name, self.pending_batch_no)`, and a part added
        after the round was generated would otherwise print under the group
        on a sheet for a round it was never in."""
        by_name = self._by_name()
        for line in self.grid_lines():
            group = line['premix']
            if group and self.premixes[group]['mode'] == PREMIX_WEIGHED:
                yield group, None
                for part in self.premix_parts(group, self.pending_batch_no):
                    if part['name'] in by_name:
                        yield group, by_name[part['name']]
                yield group, 'total'
            elif line['var'].get('category', 'ingredient') == 'ingredient':
                yield None, line['var']

    def _write_formulation_sheet(self, sheet, row, total, sized=False):
        """One formulation, as the page a technician carries to the bench:
        what it is trying, what to weigh out in the order it is set up, what
        to dial in, what to measure, and room to sign it."""
        recipe, basis = self.shown_recipe(row, total)
        ingredients, process = self._ingredients(), self._process_settings()
        unit = self.one_amount_unit()
        shares = self._shows_shares()
        # What was really weighed, beside what was asked for — off until the
        # project asks to record it.
        actual = self.records('actual')
        # Tick, name, amount and Actual, with the share behind them where
        # the project has one: what the page is printed to, and what an
        # instruction line is merged across.
        page_width = max(4, 3 + int(actual) + int(shares))
        # Which column each of the last two is in. With Actual off the share
        # moves up into its place rather than leaving a blank column down
        # the middle of the page.
        actual_at = 4 if actual else None
        percent_at = (5 if actual else 4) if shares else None

        title = _write_cell(sheet, 1, 1,
                            wording.sheet_title(row['formulation'],
                                                self.pending_batch_no,
                                                self.project_name))
        title.font = _TITLE_FONT
        # What this formulation is trying. During the cold start the column
        # header and the cell say the same thing, and "Compared with the
        # allowed amounts: Spread across the allowed amounts" is that
        # sentence twice.
        own = bool(row.get('note'))
        column_head = self.compared_with_column()
        cell_text = self.compared_with_text(row['recipe'], scale_to=total,
                                            own=own, note=row.get('note'))
        # `Spread across the allowed amounts` is the round's search
        # strategy, stated once on the Round sheet; on a formulation page it
        # is a line the operator reads and then has to discard. What belongs
        # here is the line that says the amounts below were re-sized.
        _write_cell(sheet, 2, 1, " ".join(line for line in (
            self.scaled_amounts_note([row], total, sized),
            cell_text if own
            else ("" if column_head == wording.COMPARED_WITH_ALLOWED
                  else wording.compared_with_line(column_head, cell_text)))
            if line))
        # The page is protected, so it says up front which cells still take
        # a number — the Actual cells are in the table below, a long way
        # from the Measured ones. Across the page, because a sentence left
        # in the first column is cut off where the printed page ends.
        _write_banner(sheet, 3, 1,
                      wording.sheet_write_in_note(
                          self._actual_column_head()
                          if ingredients and actual else None,
                          weighs=bool(ingredients)),
                      page_width)

        r = 5
        if ingredients:
            amount_header = (f"{wording.AMOUNT_COLUMN} ({unit})" if unit
                             else wording.AMOUNT_COLUMN)
            # Actual sits directly beside Amount, because that is the
            # comparison the balance makes: read the printed number, write
            # what the pan said. The share is arithmetic about the printed
            # number and follows behind them both.
            headers = [wording.TICK_COLUMN, wording.KIND_INGREDIENT,
                       amount_header]
            if actual:
                headers.append(self._actual_column_head())
            if shares:
                headers.append(wording.PERCENT_COLUMN)
            for c, name in enumerate(headers, start=1):
                _write_cell(sheet, r, c, name, bold=True)
            r += 1
            for group, var in self._formulation_ingredient_lines():
                if var is None:
                    _write_cell(sheet, r, 2, wording.premix_group_line(group), bold=True)
                    r += 1
                    continue
                if var == 'total':
                    amount = sum(float(recipe.get(p['name'], 0))
                                 for p in self.premix_parts(
                                     group, self.pending_batch_no))
                    _write_cell(sheet, r, 2, wording.premix_group_total_line(group), bold=True)
                    _write_cell(sheet, r, 3, round(amount, 2), bold=True,
                                number_format=_TWO_DP)
                    r += 1
                    continue
                _write_in_cell(sheet, r, 1, wording.TICK_BOX)
                label = self._sheet_ingredient_label(
                    var['name'], mark=self.has_formula(var))
                cell = _write_cell(sheet, r, 2, label, bold=True)
                if group:
                    cell.alignment = Alignment(indent=1)
                _write_cell(sheet, r, 3,
                            round(float(recipe.get(var['name'], 0.0)), 2),
                            number_format=_TWO_DP)
                if actual_at:
                    _write_in_cell(sheet, r, actual_at)
                if percent_at:
                    _write_cell(sheet, r, percent_at,
                                self._percent_of(recipe, var, basis),
                                number_format=_ONE_DP)
                r += 1
                # Where it was bought, under the name and in grey: a column
                # for it would push a page that already gained Actual into
                # landscape, and the vendor is read once, at the shelf.
                if var['name'] in self.premixes and self.premixes[var['name']]['mode'] == PREMIX_PORTIONED:
                    _write_cell(sheet, r, 2, wording.premix_page_pointer(var['name']))
                    r += 1
                bought = self._vendor_line(var)
                if bought and (self.records('vendor') or self.records('sku')):
                    _write_cell(sheet, r, 2, bought).font = _QUIET_FONT
                    r += 1
            _write_cell(sheet, r, 2, wording.TOTAL_LABEL, bold=True)
            cell = _write_cell(sheet, r, 3, self._total_cell(recipe), bold=True)
            # The most useful check on the page: a patty that came off the
            # bench at 97.4 g is a fact the model needs, and every row above
            # had an Actual cell while the line they add up to had none.
            # The GROUP total keeps none: its two parts each have one, and
            # a third box over the same mass is a second answer.
            if actual_at:
                _write_in_cell(sheet, r, actual_at)
            if percent_at:
                cell.number_format = _TWO_DP
                _write_cell(sheet, r, percent_at, 100.0, bold=True,
                            number_format=_ONE_DP)
            r += 1
            # Directly under the amounts it is about: the bench reads down
            # the table and stops at the line that says these numbers are
            # outside what the project allows, or that they do not add up to
            # the total the title names.
            for line in (self.scaled_caution_lines([row], total, sized)
                         + self.total_mismatch_lines([row], total)):
                _write_cell(sheet, r, 2, line)
                r += 1
            if self._formula_rows():
                _write_cell(sheet, r, 2, self.worked_out_note())
                r += 1
            r += 1

        if process:
            _write_cell(sheet, r, 2, wording.SETTINGS_SHEET_HEADING, bold=True)
            if actual:
                _write_cell(sheet, r, 4, wording.ACTUAL_COLUMN, bold=True)
            r += 1
            for var in process:
                _write_cell(sheet, r, 2, self._amount_column(var['name']))
                _write_cell(sheet, r, 3,
                            round(float(recipe.get(var['name'], 0.0)), 2))
                # A setting is dialled in, and the dial lands where it
                # lands: 188 °C for the 188.49 the sheet asked for is the
                # same correction as a gram weighed heavy.
                if actual:
                    _write_in_cell(sheet, r, 4)
                r += 1
            r += 1

        _write_cell(sheet, r, 2, wording.MEASUREMENTS_SHEET_HEADING, bold=True)
        r += 1
        # What mark the app will read, said on the page that asks for it:
        # the summary sheet carried this and the pages the bench actually
        # writes on carried nothing.
        _write_banner(sheet, r, 2, wording.SHEET_WRITE_IN_NOTE, page_width)
        r += 1
        _write_cell(sheet, r, 2, wording.MEASUREMENT_COLUMN, bold=True)
        # Goal for the words, Target for the number: this column holds
        # "higher is better" as often as it holds a 6, and "Target: higher
        # is better" was printed on every sheet.
        _write_cell(sheet, r, 3, wording.GOAL_LABEL, bold=True)
        _write_cell(sheet, r, 4, wording.MEASURED_COLUMN, bold=True)
        r += 1
        for obj in self.measurements_by_importance():
            _write_cell(sheet, r, 2, entry_label(obj['name'], obj.get('unit')))
            _write_cell(sheet, r, 3, goal_line(obj))
            _write_in_cell(sheet, r, 4)
            r += 1
        r += 1
        _write_cell(sheet, r, 2, wording.NOT_SCORED_CHECKBOX_SHEET)
        # The box is in the cell a pen can reach, not in the locked label
        # beside it. This is also what the upload reads when the summary
        # sheet was left empty.
        _write_in_cell(sheet, r, 4, wording.TICK_BOX)
        r += 1
        _write_cell(sheet, r, 2, wording.NOTE)
        note = display_note(str(row.get('note') or "").strip())
        # ONE box, merged across the columns beside the label and two lines
        # high. Two unmerged cells side by side asked the bench which of
        # them to write in, and neither was wide enough for a sentence.
        _write_in_cell(sheet, r, 3, note or None, wrap=True)
        _write_in_cell(sheet, r, 4)
        # ONE box for the bench's own note, two lines high: the two write-in
        # cells side by side asked which of them to write in, and neither
        # was wide enough for a sentence. The merge starts at the bench's
        # cell — the app reads that one back, and a merge over it would make
        # it unwritable — and runs to the end of the page.
        if page_width > 4:
            sheet.merge_cells(start_row=r, start_column=4,
                              end_row=r, end_column=page_width)
            # AFTER the merge, which throws the tail cells' styling away:
            # the rest of the box wears the same shade, the same border and
            # the same unlocking, so it reads as ONE box rather than a box
            # with a pale tail, and the sheet's own "shaded means writable"
            # rule holds cell by cell.
            for c in range(5, page_width + 1):
                tail = sheet.cell(row=r, column=c)
                tail.fill = _WRITE_IN_FILL
                tail.border = _WRITE_IN
                tail.protection = _UNLOCKED
        sheet.row_dimensions[r].height = 30
        r += 2
        # One lot per ingredient for the whole round, so it is recorded
        # once, on the round's own sheet. The page says where rather than
        # leaving the bench to discover that this one has no such column.
        if ingredients and self.records('lot'):
            _write_cell(sheet, r, 2, wording.lots_are_on_the_round_sheet(
                self.pending_batch_no))
            r += 1
        # The sheet leaves the app and comes back days later: without these
        # two blanks nothing on the page says whose work it was.
        _write_in_cell(sheet, r, 2, wording.MADE_BY_FOOTER)
        # Five columns whatever the amounts table holds: the measurements
        # below it are Measurement, Target and Measured, beside the tick,
        # and the share rides at the end of the amounts table alone.
        _set_widths(sheet, [6, 34, 14, 14] + ([7] if shares else []))
        _fit_to_page(sheet, r, page_width)
        _protect(sheet)

    def results_from_workbook(self, source, batch_no=None):
        """A filled-in workbook read back as one row per formulation, in the
        shape parse_batch_results reads.

        The summary sheet is a column per formulation — that is what a bench
        can write on — and the parser wants a row per formulation, so it is
        transposed here. The sheet is found by the batch's own name: last
        week's workbook, downloaded twice, is the mistake this catches. A
        workbook whose summary sheet was left empty is read off the
        formulation sheets instead, because a bench that prints one sheet
        per bowl writes on the sheet in its hand.
        """
        wanted = wording.batch_sheet_name(
            self.pending_batch_no if batch_no is None else batch_no)
        # The uploaded file's own name, for the refusal that says it is not
        # a workbook at all.
        file_name = str(getattr(source, 'name', '') or '')
        import workbook_flow
        try:
            extra_records = custom_records.read_workbook(source, self,
                self.pending_batch_no if batch_no is None else batch_no)
            # The file as it arrived, for the provenance: every record says
            # which of ITS sheets and which of its cells a value was in.
            as_uploaded = workbook_flow.uploaded_book(source)
            source = workbook_flow.prepare_import(source, self,
                self.pending_batch_no if batch_no is None else batch_no)
        except ValueError:
            raise
        except Exception:
            raise ValueError(wording.workbook_unreadable(file_name))
        # Where the bench wrote its results: the Results sheet of the
        # workbook the app hands out, or the Round sheet of a printed pack.
        # `wanted` is the sheet the reader below is handed, which for the
        # Results layout is one the uploaded file does not have.
        compact = any(title in as_uploaded.sheetnames
                      for title in wording.accepted("OVERVIEW_SHEET"))
        written_on = wording.RESULTS_SHEET if compact else wanted
        try:
            book = pd.ExcelFile(source)
        except Exception:
            raise ValueError(wording.workbook_unreadable(file_name))
        with book:
            if wanted not in book.sheet_names:
                raise ValueError(wording.workbook_sheet_missing(wanted))
            summary = book.parse(wanted, header=None)
            rows, numbers = self._transpose_batch_sheet(summary, wanted)
            if not numbers:
                raise ValueError(wording.workbook_no_formulations(
                    wording.OVERVIEW_SHEET if compact else wanted))
            page_rows = self._read_formulation_sheets(book, numbers)
            merged = {row['Formulation']: dict(row) for row in rows}
            for item in page_rows:
                number = item['Formulation']
                if number not in merged:
                    merged[number] = item
                    continue
                for key, value in item.items():
                    previous = merged[number].get(key)
                    blank = value is None or str(value).strip() in ('', wording.TICK_BOX)
                    was_blank = previous is None or str(previous).strip() in ('', wording.TICK_BOX)
                    if blank:
                        continue
                    if not was_blank and str(previous).strip() != str(value).strip():
                        try:
                            same = file_number(previous) == file_number(value)
                        except (TypeError, ValueError):
                            same = False
                        if not same:
                            raise ValueError(wording.workbook_result_conflict(number, key))
                    merged[number][key] = value
            rows = list(merged.values())
            lots = self._lots_from_summary(summary)
            for group, title in self._premix_sheet_names(numbers, wanted).items():
                if title not in book.sheet_names:
                    continue
                grid = book.parse(title, header=None).values.tolist()
                header = next((i for i, row in enumerate(grid)
                               if row and str(row[0]).strip() in wording.accepted("PART_LABEL")), None)
                if header is None:
                    continue
                column = next((c for c, value in enumerate(grid[header])
                               if str(value).strip() in wording.accepted("LOT_COLUMN")), None)
                if column is None:
                    continue
                known = {p['name'] for p in self.premix_parts(group, self.pending_batch_no)}
                for row in grid[header + 1:]:
                    name = str(row[0]).strip() if row else ""
                    lot = self._cell(row, column)
                    if name in known and lot is not None:
                        lot = str(lot).strip()
                        if name in lots and lots[name] != lot:
                            raise ValueError(wording.workbook_lot_conflict(name))
                        lots[name] = lot
            actual = self._actual_from_sheets(book, numbers)
            bench_records = self._read_bench_records(as_uploaded)
            # The pre-mix lots are looked for in the expanded layout, where
            # each pre-mix has a page of its own however the file was
            # printed; what is SHOWN to the reader is the line above.
            expanded = self._read_bench_records(book.book)
            for group, title in self._premix_sheet_names(numbers, wanted).items():
                for record in expanded:
                    if record['sheet'] == title and record['label'] == wording.PREMIX_LOT_LABEL:
                        lots[group] = record['value']
        if not rows and not extra_records:
            raise ValueError(wording.workbook_nothing_filled_in(written_on))
        columns_out = (["Formulation"] + [o['name'] for o in self.objectives]
                       + [self._sheet_column_word("NOT_SCORED"), self._sheet_column_word("NOTE")])
        # The rows, and beside them the two things the sheet says that are
        # not results. See UploadedWorkbook: they travel in the open, named
        # in the signature, rather than smuggled on the frame.
        return UploadedWorkbook(pd.DataFrame(rows, columns=columns_out),
                                actual, lots, bench_records, extra_records)

    @staticmethod
    def _read_bench_records(book):
        """Keep the filled write-in cells, including preparation-page notes.

        Amounts used by the search are parsed separately. These records keep
        preparation weights and provenance without rewriting future make-up.

        `book` is an openpyxl workbook. Which one matters: a record's whole
        job is to say where a number came from, so the provenance is read
        off the file the bench uploaded, not off the layout the app expands
        it into — `Round 1 | B54` named a sheet that file does not have.
        """
        records = []
        for sheet in book.worksheets:
            for cells in sheet.iter_rows():
                for cell in cells:
                    if cell.value is None or cell.protection.locked:
                        continue
                    value = str(cell.value).strip()
                    if not value or value in (wording.TICK_BOX, *wording.accepted("MADE_BY_FOOTER")):
                        continue
                    label = next((str(c.value).strip() for c in cells[:cell.column - 1]
                                  if c.value is not None), cell.coordinate)
                    records.append({'sheet': sheet.title, 'cell': cell.coordinate,
                                    'label': label, 'value': value})
        return records

    def store_bench_records(self, batch_no, records):
        if not records:
            return
        stored = getattr(self, 'bench_records', {})
        previous = {(r['sheet'], r['cell']): dict(r)
                    for r in stored.get(str(batch_no), [])}
        previous.update({(r['sheet'], r['cell']): dict(r) for r in records})
        stored[str(batch_no)] = list(previous.values())
        self.bench_records = stored
        self.save()

    def _lots_from_summary(self, frame):
        """{ingredient: lot} off the summary sheet's Lot column.

        One lot per ingredient for the whole round — a round is weighed out
        of the sacks that are open that morning — so the column is one cell
        wide and sits beside the amounts. A workbook written before the
        column existed has no such header and answers with nothing.
        """
        grid = frame.values.tolist()
        header = next((i for i, row in enumerate(grid)
                       if any(self._formulation_column_number(cell) is not None
                              for cell in row[1:])), None)
        if header is None:
            return {}
        column = next((c for c, cell in enumerate(grid[header])
                       if str(cell).strip() in wording.accepted("LOT_COLUMN")), None)
        if column is None:
            return {}
        wanted = {}
        for var in self._ingredients():
            labels = [self._amount_column(var['name']), var['name']]
            if self.has_formula(var):
                # A worked-out row's printed name carries the mark the
                # summary sheet wrote it with — the same name it would
                # otherwise never match.
                labels.append(self._amount_column(var['name'], mark=True))
                # The shape the sheets were printed with before the three
                # labels were made one: a workbook downloaded then still
                # reads back.
                labels.append(wording.worked_out_label(
                    self._amount_column(var['name'])))
            labels += [label.replace(f" · {wording.WORKED_OUT}", f" · {wording.OLD_CALCULATED_LABEL}") for label in labels]
            for label in labels:
                wanted[str(label).strip().lower()] = var['name']
        lots = {}
        for row in grid[header + 1:]:
            label = (str(row[0]).strip().lower()
                     if row and row[0] is not None else "")
            name = wanted.get(label)
            value = self._cell(row, column)
            if name is not None and value is not None:
                # A portioned pre-mix's Lot cell is a pointer at the page
                # that makes it, printed by the app and locked; it is not a
                # lot somebody wrote down.
                if str(value).strip() in (*wording.accepted("PREMIX_LOT_ON_ITS_PAGE"),
                                          *wording.accepted("PREMIX_LOT_ON_PREPARATION"),
                                          "see its page"):
                    continue
                lots[name] = str(value).strip()
        return lots

    def _actual_from_sheets(self, book, numbers):
        """{formulation number: {name: what was weighed}} off the Actual
        column of each formulation's own page.

        A blank Actual cell means "as printed", so only the cells somebody
        wrote in come back; a page with none of them filled in is not in the
        answer at all. Something that is not a weight is refused rather than
        dropped: the whole point of the column is that what was made is not
        what was printed.
        """
        labels = self._variable_labels()
        # 'Actual (g)', or bare: as either language heads the column.
        unit = self.one_amount_unit()
        headers = {self._actual_column_head().strip().lower()}
        for word in wording.accepted("ACTUAL_COLUMN"):
            headers.add(word.strip().lower())
            if unit:
                headers.add(f"{word} ({unit})".strip().lower())
        out = {}
        for number in numbers:
            name = wording.formulation_sheet_name(number)
            if name not in book.sheet_names:
                continue
            grid = book.parse(name, header=None).values.tolist()
            column = next((c for row in grid for c, cell in enumerate(row)
                           if str(cell).strip().lower() in headers), None)
            if column is None:
                continue        # a workbook written before the column
            weighed, seen = {}, set()
            for row in grid:
                label = (str(row[1]).strip().lower()
                         if len(row) > 1 and row[1] is not None else "")
                variable = labels.get(label)
                if variable is None or variable in seen:
                    # A second row of an ingredient's name is the app's own
                    # (an ingredient named "Nota" above the Note row).
                    continue
                seen.add(variable)
                value = self._cell(row, column)
                if value is None:
                    continue
                try:
                    amount = file_number(value)
                except (TypeError, ValueError):
                    raise ValueError(wording.workbook_actual_not_a_number(
                        number, variable))
                if not math.isfinite(amount):
                    raise ValueError(wording.workbook_actual_not_a_number(number, variable))
                if amount < 0:
                    raise ValueError(wording.workbook_actual_below_zero(
                        number, variable))
                weighed[variable] = amount
            if weighed:
                out[int(number)] = weighed
        return out

    def _variable_row_labels(self):
        """Every label a variable's own row wears on a sheet, lower-cased."""
        return set(self._variable_labels())

    def _variable_labels(self):
        """{label lower-cased: variable name} for every way a sheet names a
        variable's row: bare, with its unit, with the worked-out mark."""
        labels = {}
        for var in self.variables:
            name_labels = [self._sheet_ingredient_label(var['name']),
                          self._amount_column(var['name']), var['name']]
            if self.has_formula(var):
                # The formulation page prints this row's name with the
                # worked-out mark on it; without this alternative that
                # printed name never matches and the Actual it carries is
                # dropped with no error.
                name_labels.append(self._sheet_ingredient_label(
                    var['name'], mark=True))
                name_labels.append(self._amount_column(var['name'], mark=True))
                name_labels.append(wording.worked_out_label(
                    self._sheet_ingredient_label(var['name'])))
            name_labels += [label.replace(f" · {wording.WORKED_OUT}", f" · {wording.OLD_CALCULATED_LABEL}") for label in name_labels]
            for label in name_labels:
                labels[str(label).strip().lower()] = var['name']
        return labels

    @staticmethod
    def amounts_as_weighed(recipe, weighed=None):
        """What to record as one formulation's amounts: what the bench wrote
        in the Actual cells, over the amounts it was given, or the amounts
        unchanged where nothing was written.

        Only the cells somebody filled in move — a blank Actual cell means
        the printed amount was weighed out — and the sheets print the stored
        amounts, so what comes back sits on the basis the model reads.
        """
        out = dict(recipe)
        out.update(weighed or {})
        return out

    def store_lots(self, batch_no, lots):
        """Keep the lot numbers an uploaded workbook came back with against
        the round they were weighed for. They are never read by the model:
        they are what a formulation is traced back through six months
        later."""
        if not lots or batch_no is None:
            return {}
        if not isinstance(getattr(self, 'lots', None), dict):
            self.lots = {}
        kept = dict(self.lots.get(int(batch_no)) or {})
        kept.update({str(k): str(v) for k, v in lots.items()})
        self.lots[int(batch_no)] = kept
        self.save()
        return kept

    def _result_item(self, number, measured, ticked, note, prefill=None):
        """One formulation's row of an uploaded sheet, in the shape
        parse_batch_results reads, or None when nothing was written on it —
        half a batch measured today and the rest tomorrow is how a bench
        works, so an untouched formulation is left where it is.

        `prefill` is the note the app itself printed on that sheet. The
        write-in cell wins over it: the app's note says what the formulation
        was FOR, and a technician who writes beside it is saying what
        happened.

        A note and nothing else is refused, in workbook_note_without_numbers.
        Somebody wrote on that column — it is not an untouched formulation —
        and importing it as a blank would file the one sentence anybody wrote
        about the bowl under a formulation with no result to hold it.
        """
        written = None if note is None else str(note).strip()
        if written and stored_note(written) == stored_note(str(prefill or "").strip()):
            written = ""        # the app's own note, printed and handed back
        if all(value is None for value in measured.values()) and not _is_ticked(ticked):
            if written:
                raise ValueError(
                    wording.workbook_note_without_numbers(number))
            return None
        item = {"Formulation": number}
        item.update(measured)
        item[self._sheet_column_word("NOT_SCORED")] = "" if ticked is None else str(ticked)
        item[self._sheet_column_word("NOTE")] = written or str(prefill or "").strip()
        return item

    def _sheet_column_words(self, name):
        """The words a results sheet may head its Note or Not scored column
        with (`name` is NOTE or NOT_SCORED), in either language, less any
        that is one of this project's measurement names: that column is the
        measurement's."""
        taken = {str(o['name']).strip().casefold() for o in self.objectives}
        return [word for word in (*wording.accepted(name),
                                  *wording.accepted(f"{name}_APP_COLUMN"))
                if word.strip().casefold() not in taken]

    def _sheet_column_word(self, name):
        """The header a table of this project carries for the Note or Not
        scored column: this run's word, or — when a measurement already has
        that name — this run's 'Note (app)' (wording.NOTE_APP_COLUMN), so the
        table never heads two columns alike nor one in the other
        language."""
        taken = {str(o['name']).strip().casefold() for o in self.objectives}
        for word in (getattr(wording, name), getattr(wording, f"{name}_APP_COLUMN")):
            if word.strip().casefold() not in taken:
                return word
        words = self._sheet_column_words(name)
        return words[0] if words else f"_{name.lower()}"

    @staticmethod
    def _cell(values, index):
        """One cell of an uploaded sheet, with a blank of any spelling read
        as nothing at all."""
        if index is None or index < 0 or index >= len(values):
            return None
        value = values[index]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def _write_in_block(self, rows, label_column):
        """(first measurement row, Not scored row, Note row) of a sheet's
        write-in block, as positions in `rows` (the sheet's rows, labels in
        `label_column`); None for each one the sheet does not have.

        Every row is told by its label AND by what stands beside it, so a
        measurement named like any of the block's own rows (Measurements,
        Medición, Nota, …: names a project saved before they were reserved
        may hold) is never taken for one, nor one for it:
        - the heading is the last row whose label is a heading word
          (`Measurements` now, on both kinds of sheet, or `Measured`, what
          the summary sheet said before the two were brought into line) and
          that has nothing else on it. A measurement row never stands alone:
          on a formulation page its goal is beside it, on the round sheet in
          its label ("Taste · Target 5");
        - after it, once each and in this order, the line of instruction
          ("Write what you measured…") and the row that heads the block's
          columns, which is the Measurement word with the columns' own
          headers beside it (Goal and Measured, or the formulation names).
          A sheet written before either row existed has neither, so each is
          skipped only when it is there. A fallback that counted from the
          heading landed rows too high — rename Juiciness's label and its
          8.0 came back as Firmness's 5.5, silently;
        - the Not scored row is the first one with that label AFTER the
          block of measurement rows (one per measurement), and the Note row
          the first Note after it: by position, so a measurement called
          "Nota" or "Note" is never the Note row. A row a technician
          inserted in the block only moves them down."""
        def label(i):
            row = rows[i]
            value = row[label_column] if len(row) > label_column else None
            return "" if self._cell([value], 0) is None else str(value).strip().lower()

        def others(i):
            return [str(v).strip() for c, v in enumerate(rows[i])
                    if c != label_column and self._cell(rows[i], c) is not None]

        def words(*names):
            return {w.lower() for name in names for w in wording.accepted(name)}

        lowered = [label(i) for i in range(len(rows))]
        headings = words("MEASUREMENTS_SHEET_HEADING", "MEASURED_COLUMN")
        heading = next((i for i in range(len(rows) - 1, -1, -1)
                        if lowered[i] in headings and not others(i)), None)
        if heading is None:
            # A sheet whose heading row carries more than its word (an old
            # layout): the last one that is not a measurement's own label.
            names = {n.lower() for obj in self.objectives
                     for n in (str(obj['name']).strip(),
                               entry_label(obj['name'], obj.get('unit')),
                               label_with_unit(obj['name'], obj.get('unit')))}
            heading = next((i for i in range(len(rows) - 1, -1, -1)
                            if lowered[i] in headings and lowered[i] not in names), None)
        if heading is None:
            return None, None, None
        first = heading + 1
        if first < len(rows) and lowered[first] in words("SHEET_WRITE_IN_NOTE"):
            first += 1
        column_heads = words("GOAL_LABEL", "MEASURED_COLUMN")
        if (first < len(rows) and lowered[first] in words("MEASUREMENT_COLUMN")
                and any(text.lower() in column_heads
                        or self._formulation_column_number(text) is not None
                        for text in others(first))):
            first += 1
        ticks = {word.lower() for name in ("NOT_SCORED_CHECKBOX_SHEET", "NOT_SCORED")
                 for word in wording.accepted(name)}
        notes = {word.lower() for word in wording.accepted("NOTE")}
        # After the measurements; a sheet that has fewer rows than the
        # project has measurements (one was added since) from its top.
        tick = next((i for start in (first + len(self.objectives), first)
                     for i in range(start, len(lowered)) if lowered[i] in ticks), None)
        if tick is None:
            return first, None, None
        note = next((i for i in range(tick + 1, len(lowered)) if lowered[i] in notes), None)
        return first, tick, note

    def _transpose_batch_sheet(self, frame, sheet_name=""):
        """The summary sheet's columns turned back into rows, as (rows,
        formulation numbers).

        The sheet is read with no header row of its own: it opens with a
        title line, and a workbook written before that line existed opens
        with the header. Whichever it is, the header is the row carrying the
        `Formulation N` cells, and everything below it is the labels in the
        first column.

        The tick and the note rows are found by position under the
        Measurements heading (_write_in_block): the first Not scored row
        after the block of measurement rows, and the Note row after it. The
        measurement rows are found by their labels, last match first, above
        that Not scored row only, so a measurement called "Nota" or "Note"
        is never the Note row and the Note row never that measurement. A
        sheet with no heading (written before it existed) finds the tick and
        the note by their labels among the rows BELOW the last measurement,
        falling back to the positions the app writes them at: an ingredient
        named `Not scored` would otherwise hijack the tick row.
        """
        grid = frame.values.tolist()
        header = next((i for i, row in enumerate(grid)
                       if any(self._formulation_column_number(cell) is not None
                              for cell in row[1:])), None)
        if header is None:
            return [], []
        labels = [str(row[0]).strip() if row and row[0] is not None else ""
                  for row in grid[header + 1:]]
        lowered = [label.lower() for label in labels]

        by_measurement, last_row, guessed = {}, -1, {}
        first_measurement, block_tick, block_note = self._write_in_block(grid[header + 1:], 0)
        # With a block, measurement labels are looked for inside it only:
        # under the heading and its two header rows, above the Not scored
        # row. The Note row is never a measurement, nor the heading or the
        # column header, even for a measurement called "Nota", "Measurements"
        # or "Measurement".
        end = block_tick if block_tick is not None else len(lowered)
        start = (first_measurement if block_tick is not None
                 and first_measurement is not None else 0)
        ordered = self.measurements_by_importance()
        found = {}
        for obj in ordered:
            names = {self._measurement_sheet_label(obj).lower(),
                     self._measurement_sheet_label(obj).replace(obj['name'],
                         f"{obj['name']} ({obj.get('unit')})", 1).lower(),
                     label_with_unit(obj['name'], obj.get('unit')).lower(),
                     entry_label(obj['name'], obj.get('unit')).lower(),
                     str(obj['name']).strip().lower()}
            index = next((i for i in range(end - 1, start - 1, -1)
                          if lowered[i] in names), None)
            if index is None and first_measurement is not None:
                # Written in the other language: the measurement's own label,
                # then the goal in that language's words ('Firmness (N) ·
                # Target 6 N'). Inside the write-in block only.
                index = next((i for i in range(end - 1, first_measurement - 1, -1)
                              if lowered[i].split(wording.SHEET_GOAL_SEPARATOR.lower())[0]
                              in names), None)
            if index is not None:
                found[obj['name']] = index
        # Every row found by its label is that measurement's; a guess may
        # take only a row of the block nobody else's label is on.
        claimed = set(found.values())
        unplaced = []
        for position, obj in enumerate(ordered):
            index = found.get(obj['name'])
            if index is None and first_measurement is not None:
                # The label was retyped on the sheet; inside the write-in
                # block the measurements are still in importance order.
                # A guess, and recorded as one: if nothing was written where
                # it points while the block holds numbers elsewhere, it is
                # pointing at somebody else's row and the sheet is refused.
                # Never at or below the Not scored row, nor on another
                # measurement's row: a row deleted from the block is a
                # measurement the sheet no longer has, refused the same way.
                guess = first_measurement + position
                if guess < end and guess not in claimed:
                    index = guess
                    guessed[obj['name']] = index
                else:
                    unplaced.append(obj['name'])
            if index is not None and index < len(labels):
                by_measurement[obj['name']] = index
                last_row = max(last_row, index)

        columns = []
        for c, cell in enumerate(grid[header]):
            if c == 0:
                continue
            number = self._formulation_column_number(cell)
            if number is not None:
                columns.append((number, c))
        numbers = [number for number, _ in columns]
        if not by_measurement:
            # Not one measurement row was found, so there is no block to read
            # the tick and the note from the foot of. Counting positions from
            # nowhere would have read the first ingredient's amount as a
            # ticked box and lost the whole batch to it.
            return [], numbers

        def under_the_measurements(label_texts, fallback):
            """The row carrying one of these labels somewhere BELOW the last
            measurement, or the position the app writes it at.

            By label, so a row inserted into the block — a second note line,
            a blank line a technician left — does not shift the tick onto
            the note. Below the measurements, so an ingredient row of the
            same name on a sheet written before that name was reserved still
            cannot hijack it. Several spellings, because the tick row is
            'Not scored ☐' on a sheet this version wrote and a bare 'Not
            scored' on one written before the box was drawn into the label.
            """
            wanted = {text.lower() for text in label_texts}
            for i in range(last_row + 1, len(lowered)):
                if lowered[i] in wanted:
                    return i
            return fallback

        if block_tick is not None:
            # Found by position: the rows after the block of measurements.
            not_scored_row = block_tick
            note_row = block_note if block_note is not None else block_tick + 1
        else:
            not_scored_row = under_the_measurements(
                (*wording.accepted("NOT_SCORED_CHECKBOX_SHEET"),
                 *wording.accepted("NOT_SCORED")), last_row + 1)
            note_row = under_the_measurements(wording.accepted("NOTE"), last_row + 2)

        # What the app printed in each Note cell, so a sheet handed straight
        # back is not read as a technician's own note.
        prefills = {int(r['formulation']): str(r.get('note') or "").strip()
                    for r in self._batch_rows(self.pending_batch or [])}
        rows = []
        for number, c in columns:
            values = [row[c] if c < len(row) else None
                      for row in grid[header + 1:]]
            measured = {name: self._cell(values, index)
                        for name, index in by_measurement.items()}
            if any(value is not None for value in measured.values()):
                for name, index in guessed.items():
                    if self._cell(values, index) is None:
                        raise ValueError(
                            wording.workbook_measurement_missing(
                                name, sheet_name))
                if unplaced:
                    raise ValueError(wording.workbook_measurement_missing(
                        unplaced[0], sheet_name))
            item = self._result_item(number, measured,
                                     self._cell(values, not_scored_row),
                                     self._cell(values, note_row),
                                     prefill=prefills.get(number))
            if item is not None:
                rows.append(item)
        return rows, numbers

    def _read_formulation_sheets(self, book, numbers):
        """The per-formulation sheets read for their Measured cells, when the
        summary sheet came back empty. Each sheet is `Ingredient | Amount`
        under a tick column, so a label sits in the second column and what
        was written beside it in the fourth."""
        measurement_names = {}
        for obj in self.objectives:
            # Every spelling the label has worn: the page writes it with
            # its unit now, and a workbook downloaded before it did not.
            for label in (entry_label(obj['name'], obj.get('unit')),
                          label_with_unit(obj['name'], obj.get('unit')),
                          str(obj['name'])):
                measurement_names[label.strip().lower()] = obj['name']
        variable_rows = self._variable_row_labels()
        rows = []
        for number in numbers:
            name = wording.formulation_sheet_name(number)
            if name not in book.sheet_names:
                continue
            grid = book.parse(name, header=None).values.tolist()
            measured = {obj['name']: None for obj in self.objectives}
            ticked, note, prefill = None, None, None
            lowered = [str(row[1]).strip().lower() if len(row) > 1 and row[1] is not None
                       else "" for row in grid]
            first, tick, note_at = self._write_in_block(grid, 1)
            if tick is not None:
                # By position (_write_in_block): measurements above the Not
                # scored row only, then the tick, then the note. A
                # measurement called "Nota" is never the Note row.
                for i in range(first, tick):
                    if lowered[i] in measurement_names:
                        measured[measurement_names[lowered[i]]] = self._cell(grid[i], 3)
                ticked = self._cell(grid[tick], 3)
                if note_at is not None:
                    note, prefill = self._cell(grid[note_at], 3), self._cell(grid[note_at], 2)
                item = self._result_item(number, measured, ticked, note, prefill=prefill)
                if item is not None:
                    rows.append(item)
                continue
            seen = set()
            for row in grid:
                label = str(row[1]).strip().lower() if len(row) > 1 and row[1] is not None else ""
                written = self._cell(row, 3)
                if label in measurement_names:
                    measured[measurement_names[label]] = written
                elif label in variable_rows and label not in seen:
                    # An ingredient's own row, whatever it is called: an
                    # ingredient named "Nota" is not the Note row. The page
                    # lists the ingredients first, so a second row of that
                    # name further down is the app's own.
                    seen.add(label)
                    continue
                elif label in {w.lower() for w in wording.accepted("NOT_SCORED_CHECKBOX_SHEET")}:
                    ticked = written
                elif label in {w.lower() for w in wording.accepted("NOTE")}:
                    # Two cells on this row: the app's own note, printed
                    # beside the label, and the box the bench writes in.
                    # What the bench wrote wins — the printed one says what
                    # the formulation was FOR, and somebody who writes
                    # beside it is saying what happened.
                    note, prefill = written, self._cell(row, 2)
            item = self._result_item(number, measured, ticked, note,
                                     prefill=prefill)
            if item is not None:
                rows.append(item)
        return rows

    @staticmethod
    def _formulation_column_number(column):
        """The number out of a `Formulation 4` column header, or None for
        any other column (the `%` columns pandas names %, %.1, %.2 included)."""
        match = re.fullmatch(
            "(?:" + "|".join(re.escape(w) for w in (*wording.accepted("FORMULATION_CAP"), *wording.accepted("TRIAL_CAP"))) + r")\s+(\d+)(\.\d+)?",
            str(column).strip())
        return int(match.group(1)) if match else None

    def history_export_frame(self):
        """Every formulation the project holds as one table — the download on
        tab 3, whether it leaves as a workbook or as a comma-separated file.
        See history_csv for what each column is. The Total closes the
        amounts, as it does on every other table: the cold read had to sum
        eight columns by hand to find out that three rows were 100.06, 97
        and 102 g. `Not scored` is the tick the screen shows in the Note
        column, as its own column."""
        objs = self.measurements_by_importance()
        total_col = self.total_column()
        rows = []
        for i in range(len(self.X_history)):
            ts = self.timestamps_history[i] if i < len(self.timestamps_history) else None
            batch = self.batch_history[i] if i < len(self.batch_history) else None
            results = self.results_history[i] if i < len(self.results_history) else {}
            row = {
                wording.FORMULATION_CAP: int(self.formulation_ids[i]),
                wording.ROUND_CAP: "" if batch is None else int(batch),
                wording.DATE_RECORDED_COLUMN: local_date(ts),
                # Two decimals: the screen shows one (score_shown), the
                # file keeps the precision. Blank while it waits for
                # results, as a Not scored row's is.
                wording.OVERALL_SCORE_COLUMN: (round(float(self.Y_history[i]), 2)
                                               if self.fully_measured(i) else ""),
            }
            recipe = self._recorded_recipe(i)
            row.update(self._amount_columns(recipe))
            if total_col is not None:
                row[total_col] = self._total_cell(recipe)
            for obj in objs:
                row[self._measurement_column(obj)] = results.get(obj['name'])
            row[self._sheet_column_word("NOT_SCORED")] = wording.TICKED_BOX if self.is_set_aside(i) else ""
            row[self._sheet_column_word("NOTE")] = display_note(self.notes_history[i]) if i < len(self.notes_history) else ""
            rows.append(row)
        for left_out in self.skipped:
            batch = left_out.get(ROUND_FIELD)
            row = {
                wording.FORMULATION_CAP: int(left_out['formulation']),
                wording.ROUND_CAP: "" if batch is None else int(batch),
                wording.DATE_RECORDED_COLUMN: "",
                wording.OVERALL_SCORE_COLUMN: "",
            }
            recipe = left_out.get('recipe', {})
            row.update(self._amount_columns(recipe))
            if total_col is not None:
                row[total_col] = self._total_cell(recipe)
            for obj in objs:
                row[self._measurement_column(obj)] = None
            row[self._sheet_column_word("NOT_SCORED")] = wording.TICKED_BOX
            row[self._sheet_column_word("NOTE")] = display_note(left_out.get('note')) or wording.NOT_SCORED
            rows.append(row)
        columns = ([wording.FORMULATION_CAP, wording.ROUND_CAP,
                    wording.DATE_RECORDED_COLUMN,
                    wording.OVERALL_SCORE_COLUMN]
                   + [self._amount_column(v['name']) for v in self.variables]
                   + list(self._premix_totals({}))
                   + ([total_col] if total_col is not None else [])
                   + [self._measurement_column(o) for o in objs]
                   + [self._sheet_column_word("NOT_SCORED"), self._sheet_column_word("NOTE")])
        return pd.DataFrame(rows, columns=columns)

    def all_formulations_workbook(self):
        """Everything the project holds, in one file to send on: every
        formulation with its amounts and results, and the set-up they were
        made under. A table of numbers with nothing saying what the targets
        were is a table nobody can read six months later."""
        book = Workbook()
        sheet = book.active
        sheet.title = wording.ALL_FORMULATIONS_SHEET
        two_dp = {self._amount_column(v['name'])
                  for v in self._ingredients()}
        if self.total_column() is not None:
            two_dp.add(self.total_column())
        _write_frame(sheet, self.history_export_frame(), two_decimals=two_dp,
                     title=wording.RECORDED_AMOUNTS,
                     note=wording.SHEET_IS_A_RECORD)
        # One row per ingredient per round, on a sheet of its own. A lot
        # belongs to a round, not to a formulation, so a column per
        # ingredient on the table above would say the same thing six times
        # and double its width. The sheet arrives with the first lot
        # anybody wrote down.
        lots = self._lots_frame()
        if lots is not None:
            _write_frame(book.create_sheet(wording.LOTS_SHEET), lots)
        records = [dict({wording.ROUND_CAP: int(number)}, **record)
                   for number, rows in getattr(self, 'bench_records', {}).items()
                   for record in rows]
        if records:
            frame = pd.DataFrame(records).rename(columns=wording.BENCH_RECORD_COLUMNS)
            _write_frame(book.create_sheet(wording.BENCH_RECORDS_SHEET), frame,
                         title=wording.BENCH_RECORDS_SHEET, note=wording.SHEET_IS_A_RECORD)
        extra_frame = custom_records.export_frame(self)
        if not extra_frame.empty:
            extra_sheet = book.create_sheet(wording.CUSTOM_RECORDS_HEADING)
            _write_frame(extra_sheet, extra_frame, title=wording.CUSTOM_RECORDS_HEADING,
                         note=wording.SHEET_IS_A_RECORD)
            for cells in extra_sheet:
                for cell in cells:
                    if isinstance(cell.value, str):
                        cell.data_type = 's'
        self._write_setup_sheet(book.create_sheet(wording.SET_UP_SHEET))
        _keep_text_cells(book)
        buffer = io.BytesIO()
        book.save(buffer)
        return buffer.getvalue()

    def _lots_frame(self):
        """Round, ingredient and lot, in round order and then in set-up
        order: the sheet somebody reads when one round came out wrong and
        the question is which sack it was weighed from. None when the
        project holds no lot at all."""
        stored = getattr(self, 'lots', None) or {}
        order = [v['name'] for v in self.variables]
        rows = []
        for batch_no in sorted(stored, key=lambda k: int(k)):
            written = stored.get(batch_no) or {}
            for name in sorted(written,
                               key=lambda n: (order.index(n) if n in order
                                              else len(order), str(n))):
                rows.append({wording.ROUND_CAP: int(batch_no),
                             wording.KIND_INGREDIENT: str(name),
                             wording.LOT_COLUMN: str(written[name])})
        if not rows:
            return None
        return pd.DataFrame(rows, columns=[wording.ROUND_CAP,
                                           wording.KIND_INGREDIENT,
                                           wording.LOT_COLUMN])

    def _setup_sheet_lines(self):
        """Every line the Set-up sheet's first block writes, with the three
        pre-mix cells beside it.

        The searched list is not the whole project once a pre-mix exists:
        a pre-mix made in one bowl keeps its parts out of the list, and one
        weighed into each formulation keeps its own row out. So each line
        carries the variable it is (or None), the part entry it is (or
        None), and where it belongs. A pre-mix's group is written whole —
        the pre-mix's own line, then its parts — at the point its first row
        would have appeared, so the sheet reads the way the bench works.

        A part of two pre-mixes gets a line under each of them: one name,
        one row of the list, and two places it is used.
        """
        lines, done = [], set()
        by_name = self._by_name()

        def group_lines(group):
            done.add(group)
            premix = self.premixes[group]
            portioned = premix['mode'] == PREMIX_PORTIONED
            lines.append({'var': by_name.get(group) if portioned else None,
                          'part': None, 'name': group, 'group': "",
                          'made_as': PREMIX_MADE_AS[premix['mode']],
                          'share': None})
            for part in premix['parts']:
                lines.append({
                    'var': None if portioned else by_name.get(part['name']),
                    'part': part, 'name': part['name'], 'group': group,
                    'made_as': "",
                    'share': float(part['share']) if portioned else None})

        written = set()
        for var in self.variables:
            name = var['name']
            if name in self.premixes:
                group_lines(name)
                written.add(name)
                continue
            for group in self.premix_of(name):
                if group in done:
                    continue
                group_lines(group)
                written.update(p['name'] for p
                               in self.premixes[group]['parts'])
            if name in written:
                continue
            written.add(name)
            lines.append({'var': var, 'part': None, 'name': name,
                          'group': "", 'made_as': "", 'share': None})
        # A pre-mix with no part in the list yet — one weighed into each
        # formulation before anything was put in it — still belongs on the
        # sheet, or a file written from it would lose the pre-mix itself.
        for group in self.premixes:
            if group not in done:
                group_lines(group)
        return lines

    def _write_setup_sheet(self, sheet):
        """The project as it stands: what can be changed and between which
        amounts, what is measured and what a good number is, the limits, the
        total, and where the targets came from."""
        r = 1
        _write_cell(sheet, r, 1, wording.VARIABLES_HEADER, bold=True)
        # The sheets the app reads back say where to send them; this one is
        # the other kind, and says so rather than leaving a bench to fill it
        # in and wait. Beside the heading, so the header row below it stays
        # the header row.
        _write_cell(sheet, r, 2, wording.SHEET_IS_A_RECORD)
        r += 1
        # The Status column arrives with the first fixed row and not before:
        # a column that says nothing on every row of a project where nothing
        # is fixed is a column of noise. It is what the screen's own Status
        # column used to say, now that the screen reads a fixed row off its
        # one amount instead.
        # A worked-out row counts too now: Status is where the sheet says
        # what a row the search does not move is doing, and it says it of
        # both kinds in the one column.
        any_fixed = bool(self.premixes) or any(self.has_formula(v) or self.is_fixed(v)
                        for v in self.variables)
        # Vendor and SKU are printed so the bench knows what to reach for;
        # like Status, they arrive with the first row that has one.
        any_supplier = any(v.get('vendor') or v.get('sku')
                           for v in self.variables)
        # And a Formula column with the first row that is worked out. The
        # sheet is what the bench reads: a row whose amount is arithmetic
        # over the others has to say so where its two amounts would be.
        any_formula = any(self.has_formula(v) for v in self.variables)
        # And the three pre-mix columns with the first pre-mix. A pre-mix
        # keeps half of itself out of the searched list — its parts, or its
        # own row — so the sheet writes what that list does not, and a bench
        # can bring the whole structure back in one file.
        lines = self._setup_sheet_lines()
        any_premix = bool(self.premixes)
        headers = [wording.NAME_LABEL, wording.TYPE_LABEL,
                   wording.LOWEST_LABEL, wording.HIGHEST_LABEL,
                   wording.UNIT_LABEL, wording.BASELINE_LABEL]
        if any_formula:
            headers.append(wording.FORMULA_LABEL)
        if any_premix:
            # One column, not three. `Made as` and `% of pre-mix` are the
            # Pre-mixes block's own, six rows down the same page, and the
            # two tables printed every part and every share twice. What
            # stays here is the one fact the list itself cannot say: which
            # pre-mix a row belongs to.
            headers.append(wording.PART_OF_LABEL)
        if any_supplier:
            headers += [wording.VENDOR_LABEL, wording.SKU_LABEL]
        if any_fixed:
            headers.append(wording.STATUS_LABEL)
        for c, name in enumerate(headers, start=1):
            _write_cell(sheet, r, c, name, bold=True)
        r += 1
        for line in lines:
            var, part = line['var'], line['part']
            ingredient = (var is None
                          or var.get('category', 'ingredient') == 'ingredient')
            worked_out = var is not None and self.has_formula(var)
            _write_cell(sheet, r, 1, line['name'])
            _write_cell(sheet, r, 2, wording.KIND_INGREDIENT if ingredient
                        else wording.KIND_SETTING)
            # The same two cells the screen shows: the word for a row that
            # is worked out, its own two numbers for every other.
            # A worked-out row's own two cells go BLANK here, not to the
            # word: the Status column below says what the row is doing, in
            # the same column that says it of a fixed row, and a reader
            # scanning Status for the pinned rows found one of the two
            # kinds and an empty cell for the other. A line with no row of
            # its own — a pre-mix's part, or a pre-mix weighed into each
            # formulation — has no two numbers at all.
            if var is not None and var.get('balance'):
                # The Fill to total row's own range is enforced, so the
                # sheet carries it as the grid shows it (blank: no limit),
                # and a file read back from this sheet keeps it.
                fill_low, fill_high = self._fill_limits(var)
                _write_cell(sheet, r, 3, fill_low)
                _write_cell(sheet, r, 4, fill_high)
            else:
                _write_cell(sheet, r, 3, None if worked_out or var is None
                            else float(var['bounds'][0]))
                _write_cell(sheet, r, 4, None if worked_out or var is None
                            else float(var['bounds'][1]))
            unit = (self.unit_of(var['name']) if var is not None
                    else (part or {}).get('unit'))
            _write_cell(sheet, r, 5, unit or None)
            baseline = None if var is None else var.get('_absent_value')
            _write_cell(sheet, r, 6, None if baseline is None else float(baseline))
            c = 7
            if any_formula:
                _write_cell(sheet, r, c,
                            wording.setup_sheet_formula_text(
                                self._shown_formula(var),
                                rest=bool(var.get('balance')))
                            if worked_out else None)
                c += 1
            if any_premix:
                _write_cell(sheet, r, c, line['group'] or None)
                c += 1
            if any_supplier:
                facts = var if var is not None else (part or {})
                _write_cell(sheet, r, c, facts.get('vendor') or None)
                _write_cell(sheet, r, c + 1, facts.get('sku') or None)
                c += 2
            if any_fixed:
                _write_cell(sheet, r, c,
                            wording.WORKED_OUT if worked_out
                            else (wording.fixed_status(self.fixed_at_text(var))
                                  if var is not None and self.is_fixed(var)
                                  else (wording.SUM_OF_ITS_PARTS if var is None and part is None else None)))
            r += 1
        r += 1

        if self.premixes:
            _write_cell(sheet, r, 1, wording.PREMIXES_HEADING, bold=True)
            r += 1
            for name in self.premix_grid_order():
                premix = self.premixes[name]
                _write_cell(sheet, r, 1, name, bold=True)
                _write_cell(sheet, r, 2, PREMIX_MADE_AS[premix['mode']])
                r += 1
                frame = self.premix_grid_frame(name).drop(columns=[GRID_ID])
                for c, label in enumerate(frame.columns, 1):
                    _write_cell(sheet, r, c, label, bold=True)
                r += 1
                for _, part in frame.iterrows():
                    for c, value in enumerate(part, 1):
                        number = _as_number(value)
                        if number is None:
                            _write_cell(sheet, r, c, value)
                        else:
                            _write_cell(sheet, r, c, number,
                                        number_format=_TWO_DP)
                    r += 1
                r += 1

        _write_cell(sheet, r, 1, wording.MEASUREMENTS_HEADER, bold=True)
        r += 1
        # No Importance column: 0.5.0 makes Share of score the number the
        # reader types and the importance behind it derived, so a sheet that
        # printed both printed one fact twice — in two scales.
        # One Goal cell, not a Goal beside a Target: 'Target 6 N' is the
        # one rendering every other surface uses, and the sheet was the odd
        # one out.
        for c, name in enumerate((wording.MEASUREMENT_COLUMN,
                                  wording.GOAL_LABEL,
                                  wording.RANGE_COLUMN,
                                  wording.SHARE_COLUMN), start=1):
            _write_cell(sheet, r, c, name, bold=True)
        r += 1
        for obj in self.measurements_by_importance():
            _write_cell(sheet, r, 1, label_with_unit(obj['name'], obj.get('unit')))
            _write_cell(sheet, r, 2, goal_text(obj))
            _write_cell(sheet, r, 3, measurement_range_text(obj))
            _write_cell(sheet, r, 4, self.share_text(obj['name']))
            r += 1
        r += 1

        # Two blocks, as the screen has two: the amount limits (and the
        # default batch size, which is written as one) under Limits, and
        # the finished-product limits under the owner's own name for them.
        # One block held both, so on paper "Fat: at most 15" and "Water +
        # Oil: at most 40 g" read as one kind of rule; they are per 100 g
        # of what you make and a weight in the bowl.
        _write_cell(sheet, r, 1, wording.LIMITS_SHEET_HEADING, bold=True)
        r += 1
        amounts = [self.limit_text(qc)
                   for qc in getattr(self, "quantity_constraints", [])]
        for line in amounts or [wording.SHEET_NONE]:
            _write_cell(sheet, r, 1, line)
            r += 1
        if self.formulation_total is None:
            _write_cell(sheet, r, 1, wording.FORMULATION_TOTAL_NAME)
            _write_cell(sheet, r, 2, wording.SHEET_NONE)
            r += 1
        r += 1

        _write_cell(sheet, r, 1, wording.PROPERTY_LIMITS_SHEET_HEADING,
                    bold=True)
        r += 1
        _write_cell(sheet, r, 1, self.per_amount_text())
        r += 1
        for line in ([self.property_limit_text(c) for c in self.constraints]
                     or [wording.SHEET_NONE]):
            _write_cell(sheet, r, 1, line)
            r += 1
        r += 1

        _write_cell(sheet, r, 1, wording.TARGETS_SOURCE_LABEL, bold=True)
        r += 1
        _write_cell(sheet, r, 1,
                    getattr(self, "targets_source", "") or wording.SHEET_NONE,
                    wrap=True)
        _set_widths(sheet, [34, 18, 12, 12, 10, 12, 14, 18, 24, 14, 14, 14, 14])
        _fit_to_page(sheet, r, max(9, len(headers)))

    def limit_label(self, qc):
        """How one ingredient limit is named — 'Total of each formulation',
        'All ingredients' or 'Water + Oil'. The list under Limits, the line
        that reports a limit removed and the workbook's Set-up sheet all read
        from here, so they name it alike.

        The total's own limit is named for the box that wrote it, not for the
        ingredients it happens to cover: it is over all of them by
        definition, and 'All ingredients' would read as something the user
        typed into the picker below."""
        if qc.get('source') == 'formulation_total':
            return wording.FORMULATION_TOTAL_NAME
        # A limit written with a name of its own (add_quantity_constraint's
        # `name`) is called by it: a limit worked out from a project's past
        # rounds says so where it is listed, not as "All ingredients".
        if isinstance(qc.get('name'), str) and qc['name'].strip():
            return qc['name'].strip()
        # A limit on a pre-mix weighed into each formulation is written
        # over its PARTS — they are the rows the search moves — and named
        # for the pre-mix, which is the thing the reader limited.
        premix = premix_named_by(qc.get('source'))
        if premix and premix in self.premixes:
            # ...while it is still a pre-mix. A limit outlives the pre-mix
            # that tagged it — the rows it names may be somebody else's
            # now — and a label naming something the project no longer has
            # is a line the reader cannot act on.
            return premix
        names = [v['name'] for v in self._ingredients()]
        if names and set(qc['ingredients']) == set(names):
            return wording.ALL_INGREDIENTS_LABEL
        return " + ".join(qc['ingredients'])

    @staticmethod
    def _bound_words(min_v, max_v, unit):
        """'at least 10 g and at most 40 g' — the two bound words a range
        limit reads as, in the unit it is written in, joined the way every
        limit line joins them. Each number as limit_number writes it: short
        only where the short number still meets the limit."""
        bounds = ([join_unit(wording.at_least(limit_number(min_v)), unit)]
                  if min_v is not None else [])
        bounds += ([join_unit(wording.at_most(limit_number(max_v)), unit)]
                   if max_v is not None else [])
        return wording.AND_JOIN.join(bounds)

    @staticmethod
    def _bound_amounts(min_v, max_v, unit):
        """'10 g and 40 g' — the same two numbers with no bound word, for
        the grams a percent limit's read-back names beside the percent."""
        amounts = ([join_unit(wording.num(min_v), unit)] if min_v is not None else [])
        amounts += ([join_unit(wording.num(max_v), unit)] if max_v is not None else [])
        return wording.AND_JOIN.join(amounts)

    @staticmethod
    def _range_amounts(min_v, max_v, unit):
        """'30 to 40 g' — the same two numbers joined the way a pre-mix's
        own percent limit reads its grams, one number alone when only one
        bound is set."""
        if min_v is not None and max_v is not None:
            return join_unit(wording.range_text(min_v, max_v), unit)
        value = min_v if min_v is not None else max_v
        return join_unit(wording.num(value), unit)

    def limit_text(self, qc):
        """One limit as one line: 'Water + Oil: at least 10 g and at most
        40 g'; an Exactly limit as the number typed, not the band it is
        enforced as ('Water + Oil: exactly 50 g'); a percent limit in both
        the percent it is written as and the grams it means today ('Water +
        Oil: at most 30 % of batch size (30 g today)'); a weighed pre-mix's
        own percent limit in wave 2's unit words but the group's own
        sentence ('Dry blend is 30 to 40 % of the default batch size (30 to
        40 g at the default 100 g)'); or the total written as the one
        number the user typed."""
        if qc.get('source') == 'formulation_total':
            return wording.formulation_total_row(
                self.batch_total_text(self.formulation_total))
        limited = {self.unit_of(n) for n in qc['ingredients']}
        unit = limited.pop() if len(limited) == 1 else ""
        who = self.limit_label(qc)
        percent = qc.get('percent')
        if percent:
            if percent.get('exactly') is not None:
                percent_text = join_unit(wording.exactly(percent['exactly']), '%')
                grams_text = join_unit(wording.num(qc['exactly']), unit)
                return wording.limit_percent_row(
                    who, percent_text, grams_text,
                    self.batch_total_text(self.formulation_total))
            # A limit tagged for a WEIGHED pre-mix reads in the group's own
            # sentence — "is 30 to 40 %", not "at least ... and at most ..."
            # — because the group is a share of the batch, not an
            # ingredient with a floor and a ceiling. A portioned group's
            # limit is over its own one row and stays the ordinary sentence.
            group = premix_named_by(qc.get('source'))
            if group and self.premixes.get(group, {}).get('mode') == PREMIX_WEIGHED:
                return wording.premix_limit_row(
                    who, percent['min'], percent['max'],
                    self._range_amounts(qc['min'], qc['max'], unit),
                    self.batch_total_text(self.formulation_total))
            percent_text = self._bound_words(percent['min'], percent['max'], '%')
            grams_text = self._bound_amounts(qc['min'], qc['max'], unit)
            return wording.limit_percent_row(
                who, percent_text, grams_text,
                self.batch_total_text(self.formulation_total))
        if qc.get('exactly') is not None:
            return wording.limit_exactly_row(
                who, join_unit(wording.num(qc['exactly']), unit))
        return f"{who}: {self._bound_words(qc['min'], qc['max'], unit)}"

    def property_limit_text(self, constraint):
        """A property limit, per 100 of the amount unit, as one line."""
        # With the unit the ingredients are weighed in: a property is a
        # figure per 100 g of what you make, and "at most 16" named no
        # quantity at all.
        unit = self.one_amount_unit()
        bounds = ([wording.at_least(constraint['min'], unit)]
                  if constraint.get('min') is not None else [])
        bounds += ([wording.at_most(constraint['max'], unit)]
                   if constraint.get('max') is not None else [])
        return f"{constraint['metric']}: {wording.AND_JOIN.join(bounds)}"

    def amount_scale(self, total):
        """How much bigger than a formulation this batch size is — 2.5 for a
        250 g round of a project whose formulations are 100 g.

        The allowed amounts are per formulation. A bench making a bigger lot
        of the same formula multiplies every one of them, which is ordinary
        work — and the app called all five of them mistakes, on screen, on
        every formulation page and on the Round sheet. 1.0 whenever there is
        no size to read the round against.
        """
        base = getattr(self, 'formulation_total', None)
        if not base or total is None:
            return 1.0
        try:
            base, total = float(base), float(total)
        except (TypeError, ValueError):
            return 1.0
        return total / base if base > 0 else 1.0

    def recipe_scale(self, recipe):
        """The same answer for one formulation, read off what it adds up
        to: the size it was made to."""
        if not recipe or not getattr(self, 'formulation_total', None):
            return 1.0
        return self.amount_scale(self.ingredient_total(recipe)) or 1.0

    def bounds_caution(self, name, value, scale=1.0):
        """The line for an amount outside what the project allows, or '' when
        it fits.

        `scale` is how big this batch is against one formulation: the
        allowed amounts are per formulation, so at 250 g of a 100 g
        formulation they are compared 2.5 × larger. Like against like.
        """
        var = next((v for v in self.variables if v['name'] == name), None)
        if var is None or value is None:
            return ""
        try:
            scale = float(scale) or 1.0
        except (TypeError, ValueError):
            scale = 1.0
        if var.get('category', 'ingredient') == 'process':
            scale = 1.0
        low, high = (float(b) * scale for b in var['bounds'])
        if var.get('balance'):
            # The Fill to total row is held to the range it is enforced at
            # (_held_range). One that never had a range of its own, (0, 0),
            # has nothing for an amount to be outside of: "outside its
            # allowed amounts of 0 g" was said of every amount it filled to.
            floor, top = self._held_range(var)
            if floor <= 0.0 and top is None:
                return ""
            low = floor * scale
            high = float('inf') if top is None else top * scale
        # The same relative slack _check_constraints allows a sum reached
        # the long way round. A row fixed at 2.2 g per 100 g is 5.5 g in a
        # 250 g round, and scale_round reaches it as 5.499999999999999: one
        # unit in the last place turned ordinary bench work into "Seasoning
        # blend 5.5 g is outside its allowed amounts of 5.5 g".
        value = float(value)
        if (low - 1e-6 * (1.0 + abs(low)) <= value
                <= high + 1e-6 * (1.0 + abs(high))):
            return ""
        return outside_message(name, value, low, high, self.unit_of(name),
                               wording.ALLOWED_AMOUNTS)

    def scaled_caution(self, recipes, total, sized=False):
        """The one line for the ingredients whose amounts fall outside what
        the project allows once these formulations are made to `total`, or ""
        when they all fit. Up to three it names them; above that it counts
        them.

        The stored amounts were chosen inside the project's own Lowest and
        Highest; a batch size they were never chosen for moves them past it,
        and the sheets are made from those numbers — so the bench weighs out
        an amount the project says it does not allow. The round screen's box,
        tab 3's amounts table and the workbook's own sheets all say so in
        these words, from here, so the three can never drift apart.

        `recipes` may be plain amounts or whole rows. `sized` is the caller
        saying these rows are an open round scale_round has already made to
        `total` — see _rewritten.
        """
        scaled = self._rewritten(recipes, total, sized)
        if not scaled:
            return ""
        # A worked-out row takes no part. Its Lowest and Highest are
        # dormant (the Fill to total row's are enforced at generation, and
        # scale with the round, so it lands inside them here too) — the rule
        # decides the amount, and the grid shows the word
        # where those two numbers were — so a caution telling the bench to
        # widen them names two numbers that are not on the screen and are
        # not what is being enforced. The rule's own caption under the grid
        # is where that row's range is said.
        ingredients = [var['name'] for var in self._ingredients()
                       if not self.has_formula(var)]
        # The allowed amounts, at the size these rows were made to: a
        # seasoning pinned at 2.50 g per 100 g is 6.25 g in a 250 g round,
        # and that is the amount the sheet correctly prints.
        scale = self.amount_scale(total)
        names = [name for name in ingredients
                 if any(self.bounds_caution(name, recipe.get(name), scale)
                        for recipe in scaled)]
        if not names:
            return ""
        return wording.scaled_amounts_caution(
            self.batch_total_text(total),
            names_text=number_list(names) if len(names) <= 3 else "",
            n_outside=len(names), n_total=len(ingredients))

    def _rewritten(self, recipes, total, sized=False):
        """The amounts a batch size actually put where the model did not
        choose them, ready to be checked against the project's own rules.
        Empty when nothing was moved.

        Two ways an amount gets here. A round SHOWN at a size it was not
        built to is rewritten on the way to the screen, and shown_recipe says
        so by handing back a basis. And since 0.5.0 the Batch size box moves
        the stored amounts themselves — every row of the open round, the
        bench's own rows included, and whether or not the project has a
        default — so once that round has a size of its own every one of its
        rows is checked, however it is displayed.

        `sized` is that second case, and it is the CALLER's to answer: only
        the round screen and the workbook it prints know that these rows are
        the open round and that scale_round has been over them. Working it
        out here meant matching formulation numbers against pending_batch,
        which guessed at what the caller already knew.
        """
        if total is None:
            return []
        out = []
        for row in recipes:
            recipe, basis = self.shown_recipe(row, total)
            if basis is not None or sized:
                out.append(recipe)
        return out

    def scaled_limit_caution(self, recipes, total, sized=False):
        """The line for a limit the batch size broke on its way past it, or ""
        when they all hold.

        An amount still inside its own Lowest and Highest can carry a limit
        over — 'Pea protein isolate + Wheat gluten at most 20 g' became
        20.32 g when the round was printed at 150 g — and a limit is
        documented as a hard rule. One line, naming the first limit that does
        not hold, in the words the Limits list writes it in."""
        broken = self._scaled_broken_limit(recipes, total, sized)
        if not broken:
            return ""
        return wording.scaled_limit_caution(self.batch_total_text(total),
                                            broken)

    def _scaled_broken_limit(self, recipes, total, sized=False):
        """The first limit these rows break at `total`, in the words the
        Limits list writes it in, or "" when they all hold."""
        # A limit is written per formulation, exactly as the allowed amounts
        # are, so a bigger lot of the same formula is read against a bigger
        # limit: 36-43 g of solids in a 100 g patty is 90-107.5 g in a 250 g
        # round, and the round the box just made is not a broken limit.
        scale = self.amount_scale(total)
        for recipe in self._rewritten(recipes, total, sized):
            for qc in getattr(self, 'quantity_constraints', []):
                if qc.get('source') == 'formulation_total':
                    continue     # the total is the thing being asked about
                value = sum(float(recipe.get(n, 0.0))
                            for n in qc['ingredients'])
                slack = limit_slack(value)
                low = None if qc['min'] is None else qc['min'] * scale
                high = None if qc['max'] is None else qc['max'] * scale
                if ((low is not None and value < low - slack)
                        or (high is not None and value > high + slack)):
                    return self.limit_text(qc)
            for constraint in self.constraints:
                if not self._property_limit_holds(recipe, constraint):
                    return self.property_limit_text(constraint)
        return ""

    def _property_limit_holds(self, recipe, constraint):
        """One property limit, read the way _check_constraints reads it."""
        metric = constraint['metric']
        if (constraint['min'] is not None or constraint['max'] is not None) and self.ingredients_without_property(metric):
            return False
        if (constraint['min'] is not None
                and self._property_residual(recipe, metric,
                                            constraint['min']) < -1e-9):
            return False
        if (constraint['max'] is not None
                and self._property_residual(recipe, metric,
                                            constraint['max']) > 1e-9):
            return False
        return True

    def settings_step_note(self):
        """'Settings are set to the nearest 5 s.', or "" when no setting has
        a step. The sheet says what the dial can be set to, once, under the
        block that asks for it."""
        steps = [(var, var.get('step')) for var in self._process_settings()
                 if var.get('step')]
        if not steps:
            return ""
        return wording.settings_step_note(number_list(sorted({
            join_unit(wording.num(float(step)), var.get('unit') or "")
            for var, step in steps})))

    def scaled_caution_lines(self, recipes, total, sized=False):
        """Every caution a re-sized round owes the bench, WITHOUT the note
        that says it was re-sized: the sheets print that under their own
        title, where the numbers it is about begin."""
        return [line
                for line in (self.scaled_caution(recipes, total, sized),
                             self.scaled_limit_caution(recipes, total, sized))
                if line]

    def scaled_cautions(self, recipes, total, sized=False):
        """Every line a re-sized round owes the bench: the amounts pushed past
        what the project allows, and the limit the size broke. Callers draw
        them in order — the screen as captions, the sheets as rows — so one
        list is the whole answer. `sized` is passed straight through to
        _rewritten, which says what it means."""
        lines = self.scaled_caution_lines(recipes, total, sized)
        note = self.scaled_amounts_note(recipes, total, sized)
        return ([note] + lines) if note else lines

    def scaled_amounts_note(self, recipes, total, sized=False):
        """'Made to 250 g — every amount is 2.5 × the amounts you set per
        100 g.', or "" when this round IS one formulation.

        Said wherever the cautions are said, and before them: the reader who
        typed 250 into the Batch size box wants to know the sheets followed,
        and the numbers they are about to read are not the ones on the grid.
        """
        if not self._rewritten(recipes, total, sized):
            return ""
        scale = self.amount_scale(total)
        if scale == 1.0:
            return ""
        return wording.scaled_amounts_note(
            self.batch_total_text(total), wording.num(scale),
            self.batch_total_text(self.formulation_total))

    # ------------------------------------------------------------------ #
    #  Setup: Constraints
    # ------------------------------------------------------------------ #

    def add_constraint(self, metric, min_val=None, max_val=None):
        """A limit on the finished formulation: one property per 100 g of what
        you make, worked out as the mass-weighted average of the ingredients'
        own values. Replaces any existing limit on the same property.

        Per 100 g of formulation, not as a total: a total grew with the batch,
        so the same formulation passed at 100 g and failed at 1 kg."""
        if min_val is not None and max_val is not None and float(min_val) >= float(max_val):
            raise ValueError(wording.limit_bounds_order(min_val, max_val))
        # An average over the amounts, so the amounts must be in one unit:
        # 25 g of powder and 40 ml of water share no 100 g to be measured per.
        units = self.ingredient_units()
        if len(units) > 1:
            raise ValueError(wording.property_limits_need_a_mass_unit(
                self.majority_amount_unit() or "g",
                self.unit_fix_sentence()))
        # Same property, whatever its capitalisation: two limits on 'Fat' and
        # 'fat' would both be enforced against the same column.
        self.constraints = [c for c in self.constraints
                            if str(c['metric']).strip().lower()
                            != str(metric).strip().lower()]
        kept = list(self.constraints)
        entry = {
            'metric': metric,
            'min': float(min_val) if min_val is not None else None,
            'max': float(max_val) if max_val is not None else None,
            # What this limit was written to mean. A limit from an older file
            # has no basis at all, and the screen says once that it is now
            # read per 100 g.
            'basis': 'per_100',
        }
        self.constraints.append(entry)
        self._refuse_limit_the_fixed_rows_break(
            metric, self._property_limit_refusal(entry), None,
            lambda: setattr(self, 'constraints', kept))
        self.save()

    def remove_constraint(self, index):
        """Remove a property constraint by index."""
        if 0 <= index < len(self.constraints):
            self.constraints.pop(index)
            self.save()

    def quantity_limit_choices(self):
        """Ingredients and weighed pre-mixes that can own an amount limit,
        in the order the ingredients grid reads down.

        Appended at the end, a weighed pre-mix sat BELOW its own parts, so
        the one list the reader picks from was neither the grid's rows nor
        anything else they had seen. A pre-mix comes first and its parts
        follow it, exactly as the grid draws them."""
        weighed = {name for name, group in self.premixes.items()
                   if group['mode'] == PREMIX_WEIGHED}
        rows = set(self.ingredient_names())
        choices = []
        for line in self.grid_lines():
            if line['premix'] in weighed:
                choices.append(line['premix'])
                choices += [p['name']
                            for p in self.premixes[line['premix']]['parts']
                            if p['name'] in rows]
            elif line['name'] in rows:
                choices.append(line['name'])
        return choices

    def add_chosen_quantity_constraint(self, chosen, **bounds):
        """Keep a selected group's identity as its parts change later."""
        groups = [n for n in chosen if n in self.premixes
                  and self.premixes[n]['mode'] == PREMIX_WEIGHED]
        if groups:
            if len(chosen) != 1:
                raise ValueError(wording.premix_limit_on_its_own(groups[0]))
            group = groups[0]
            parts = [p['name'] for p in self.premixes[group]['parts']]
            if not parts:
                raise ValueError(wording.premix_has_no_parts(group))
            return self.add_quantity_constraint(
                parts, source=premix_limit_source(group), **bounds)
        return self.add_quantity_constraint(chosen, **bounds)

    def add_quantity_constraint(self, ingredients, min_val=None, max_val=None,
                                source=None, exactly=None, percent=None,
                                name=None):
        """Add a constraint on the sum of selected ingredient quantities.
        Replaces any existing constraint on the same set of ingredients that
        was written the same way.

        Args:
            ingredients: List of ingredient names whose quantities to sum.
            min_val: Minimum allowed sum (or None for no lower bound).
            max_val: Maximum allowed sum (or None for no upper bound).
            source: What wrote it. None is a limit the user typed into the
                Limits section; 'formulation_total' is the one the Total of
                each formulation box owns, which is why replacement matches
                on the source as well as on the ingredients: a user who
                limits every ingredient by hand must not silently take the
                total's limit away, and both then hold.
            exactly: A single number instead of a range — the typed amount
                (or, with `percent`, the typed percent). Stored as the
                number itself and enforced as that number's own band, the
                same answer this file already gives the total of each
                formulation, and for the same reason: a continuous search
                cannot be held to a point. Refused together with min_val or
                max_val (one idea, one control) and over a single
                ingredient (its own Lowest and Highest already say that).
            percent: True when min_val, max_val and exactly are percentages
                of the default batch size rather than an amount. The typed
                percentages are kept as `entry['percent']` alongside the
                grams they come to today, so a later change of default can
                rewrite the grams without losing what was actually asked
                for.
            name: What the limit is called where it is listed, in place of
                the ingredients it sums — e.g. a limit inferred from a
                project's past rounds. None names it by its ingredients.
        """
        # No refusal for Exactly-and-a-range: the Kind picker on screen is
        # one control for one idea and cannot produce the combination, and
        # a caller that sends both gets the well-defined answer below —
        # Exactly wins and writes its own band.
        if (exactly is not None and len(ingredients) == 1
                and premix_named_by(source) is None):
            raise ValueError(wording.exactly_one_ingredient(
                list(ingredients)[0]))
        # A limit can only change what the search moves. Every row of this
        # one worked out from a rule means the limit has nothing to act on:
        # it was accepted, listed, and then quietly contradicted by the
        # rules that fix those rows.
        if source is None and ingredients and all(
                self.has_formula(self._var_by_name(name))
                for name in ingredients):
            raise ValueError(wording.limit_on_worked_out_rows(
                number_list(list(ingredients)),
                many=len(ingredients) != 1))
        if min_val is not None and max_val is not None and float(min_val) >= float(max_val):
            raise ValueError(wording.limit_bounds_order(min_val, max_val))
        # A limit is a sum, and a sum across units is a number of nothing:
        # 25 g of powder plus 40 ml of water is neither 65 g nor 65 ml.
        if len({self.unit_of(name) for name in ingredients}) > 1:
            raise ValueError(wording.limit_needs_one_unit(
                self.unit_fix_sentence(list(ingredients))))
        ingredient_set = set(ingredients)
        kept = list(self.quantity_constraints)
        self.quantity_constraints = [
            qc for qc in self.quantity_constraints
            if set(qc['ingredients']) != ingredient_set
            or qc.get('source') != source
        ]
        percent_block = None
        if percent:
            # Offered on screen only while there is a default to be a
            # percent OF. A caller reaching this without one is refused in
            # the LIMIT form's own words: the Rule cell's sentence names
            # writing the amounts instead, which is an act on another
            # screen with nothing to do with what this reader was doing.
            total = getattr(self, 'formulation_total', None)
            if total is None:
                raise ValueError(wording.PERCENT_NEEDS_BATCH_SIZE)
            percent_block = {
                'min': float(min_val) if min_val is not None else None,
                'max': float(max_val) if max_val is not None else None,
                'exactly': float(exactly) if exactly is not None else None,
            }
            to_grams = lambda p: None if p is None else p / 100.0 * total
            min_val = to_grams(percent_block['min'])
            max_val = to_grams(percent_block['max'])
            exactly = to_grams(percent_block['exactly'])
        entry = {'ingredients': list(ingredients)}
        if exactly is not None:
            entry['exactly'] = float(exactly)
            entry['min'], entry['max'] = self._formulation_total_bounds(exactly)
        else:
            entry['min'] = float(min_val) if min_val is not None else None
            entry['max'] = float(max_val) if max_val is not None else None
        if percent_block is not None:
            entry['percent'] = percent_block
        if source is not None:
            entry['source'] = source
        if name is not None and str(name).strip():
            entry['name'] = str(name).strip()
        self.quantity_constraints.append(entry)
        if source is None:
            # The batch size's own limit is exempt: set_formulation_total
            # asks the reach question first, in the two numbers the box was
            # typed into, and its answer is the better one.
            self._refuse_limit_the_fixed_rows_break(
                " + ".join(ingredients), self._quantity_limit_refusal(entry),
                ingredients,
                lambda: setattr(self, 'quantity_constraints', kept))
        self.save()

    def add_total_mass_constraint(self, min_val=None, max_val=None,
                                  source=None, name=None):
        """The limit over every ingredient — what the Total of each
        formulation box writes (tagged 'formulation_total'), and what a
        project saved before 0.4.0 may already hold untagged from the days
        when the Limits picker's empty state meant all of them.

        Refused in the same words as any other such limit while the
        ingredients are not all in one unit: the refusal names the ingredient
        to re-enter and the unit to enter it in, which is the same answer
        whether the group is two ingredients or all of them."""
        all_ingredients = [
            v['name'] for v in self.variables
            if v.get('category', 'ingredient') == 'ingredient'
        ]
        self.add_quantity_constraint(all_ingredients, min_val, max_val,
                                     source=source, name=name)

    def remove_quantity_constraint(self, index):
        """Remove a quantity constraint by index. Taking out the one the
        Total of each formulation box owns takes the total with it: the
        number on tab 1 says the suggestions add up to it, and a number
        nothing enforces would be a lie.

        And every limit written as a % of the default batch size goes with
        it, one line each — there is nothing left for one to be a percent
        OF. The third door onto that, beside clear_formulation_total and
        _sync_formulation_total; what comes back is the notice the screen
        prints, in the shape both of them hand it."""
        if 0 <= index < len(self.quantity_constraints):
            gone = self.quantity_constraints.pop(index)
            if gone.get('source') == 'formulation_total':
                self.formulation_total = None
                removed = self._drop_percent_limits()
                self.save()
                return self.limit_removed_messages(
                    [dict(qc, reason='no_default') for qc in removed])
            self.save()
        return []

    # ------------------------------------------------------------------ #
    #  Total of each formulation
    # ------------------------------------------------------------------ #

    def fixed_ingredient_total(self):
        """What the ingredients add up to when every one of them is fixed,
        or None while any of them can still move.

        The one number a project with nothing to vary in the bowl can be
        refused in: there is no range to widen and no amount to move, so
        the refusal names what the amounts make and what was asked for."""
        total = 0.0
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            # A row worked out from the others is not pinned at anything,
            # and the sum of the pinned rows would leave it out: there is
            # no one number to name.
            if self.has_formula(var) or not self.is_fixed(var):
                return None
            total += self._fixed_value(var)
        return total

    def total_reach(self):
        """(lowest, highest) — the totals the allowed amounts can add up to.

        The sum of every ingredient's Lowest and the sum of every ingredient's
        Highest. A total outside that pair is not a tight fit, it is
        arithmetic that has no answer, and the refusal says so in those two
        numbers rather than letting the search fail later with nothing to
        show for it.

        A FIXED ingredient needs no special case: its Lowest is its Highest,
        so it adds the same amount at both ends — exactly as _snap_to_total
        takes its amount off the target before moving anything.

        A FORMULA row does need one, and gets it from _achievable_range: the
        sum is read off the rows each formula is worked out FROM, so a
        balance row does not leave the reach reading as the two ends of
        rows that can never both be at them.

        A BALANCE row is the one case with no top at all. It takes whatever
        is left of the batch size, so every formulation adds up to the size
        asked for however large that is: there is no size these ingredients
        cannot make, only a size too small for the other rows to fit
        inside. So the reach is (what the other rows need at least,
        unbounded) — and the low end is refused in the balance's own words,
        not as "the least these ingredients can make". Reading the batch
        size at both ends said the same number was the floor and the
        ceiling, and the box then accepted nothing at all.
        """
        names = {v['name'] for v in self.variables
                 if v.get('category', 'ingredient') == 'ingredient'}
        balance = self._balance_row()
        if balance is not None:
            others = names - {balance['name']}
            least = self._form_reach(
                self._weighted_form(
                    lambda name: 1.0 if name in others else 0.0),
                self._batch_size())[0]
            return (least, float('inf'))
        return self._achievable_range(
            lambda name: 1.0 if name in names else 0.0)

    def limited_total_reach(self, skip_percent=False):
        """(lowest, highest) the ingredients can add up to once the Limits
        hold as well, or None when the limits narrow nothing (and for a
        project with a Fill to total row, whose reach has no top).

        total_reach is the plain sum of Lowests and Highests, and it is
        what the reach is called everywhere a limit is not the question.
        The batch size boxes ask this one second, so that a size the limits
        put out of reach is refused in the limits' own words rather than
        accepted and then cautioned against twice. `skip_percent` leaves
        out the limits written as a % of the default batch size, for the
        question of a NEW default: they move with it.
        """
        if self._balance_row() is not None:
            return None
        names = {v['name'] for v in self.variables
                 if v.get('category', 'ingredient') == 'ingredient'}
        plain = self.total_reach()
        limited = self._limited_total_reach(names, skip_percent)
        if limited is None:
            return None
        # Never wider than the allowed amounts alone: limits only take away.
        low, high = max(plain[0], limited[0]), min(plain[1], limited[1])
        if abs(low - plain[0]) < 1e-9 and abs(high - plain[1]) < 1e-9:
            return None
        return low, high

    def _limited_total_reach(self, names, skip_percent=False):
        """(lowest, highest) the ingredients `names` can add up to once the
        Limits hold as well — amount limits on groups of ingredients and
        property limits — or None when there are none to narrow the plain
        sum of Lowests and Highests, or no formulation meets them all.

        The sum of Highests said 105 g was the most a project could make
        while 'Butter + Sugar at most 45 g' held it to 95 g, and a 100 g
        Round the box had just accepted came back with two cautions. Each
        limit is a linear form over the rows the search moves (a rule row
        is written out over them, and its floor of nothing is kept), so the
        exact answer is one small linear programme each way. The batch
        size's own limit is left out: the total is the thing being asked
        about.
        """
        limits = [qc for qc in getattr(self, 'quantity_constraints', [])
                  if qc.get('source') != 'formulation_total'
                  and not (skip_percent and qc.get('percent'))
                  and (qc.get('min') is not None or qc.get('max') is not None)]
        properties = [c for c in self.constraints
                      if (c.get('min') is not None or c.get('max') is not None)
                      and not self.ingredients_without_property(c['metric'])]
        if not limits and not properties:
            return None
        from scipy.optimize import linprog
        columns = [v for v in self.variables
                   if v['type'] == 'continuous' and not self.has_formula(v)]
        index = {v['name']: i for i, v in enumerate(columns)}
        batch = self._batch_size()

        def row(form):
            coeffs = [0.0] * len(columns)
            for name, coeff in form.terms.items():
                if name in index:
                    coeffs[index[name]] += coeff
            return coeffs, form.const + form.batch * batch

        a_ub, b_ub = [], []

        def at_least(form, value):          # form >= value
            coeffs, const = row(form)
            a_ub.append([-c for c in coeffs])
            b_ub.append(const - float(value))

        def at_most(form, value):           # form <= value
            coeffs, const = row(form)
            a_ub.append(coeffs)
            b_ub.append(float(value) - const)

        for qc in limits:
            members = set(qc['ingredients'])
            form = self._weighted_form(
                lambda name, members=members: 1.0 if name in members else 0.0)
            if qc.get('min') is not None:
                at_least(form, qc['min'])
            if qc.get('max') is not None:
                at_most(form, qc['max'])
        for c in properties:
            if c.get('min') is not None:
                at_least(self._weighted_form(
                    self._property_coeff(c['metric'], c['min'])), 0.0)
            if c.get('max') is not None:
                at_most(self._weighted_form(
                    self._property_coeff(c['metric'], c['max'])), 0.0)
        for name, form in self._resolved_forms().items():
            low, high = self._held_range(self._var_by_name(name))
            at_least(form, low)
            if high is not None:
                at_most(form, high)
        objective, const = row(self._weighted_form(
            lambda name: 1.0 if name in names else 0.0))
        bounds = [(float(v['bounds'][0]), float(v['bounds'][1]))
                  for v in columns]
        ends = []
        for sign in (1.0, -1.0):
            try:
                answer = linprog([sign * c for c in objective],
                                 A_ub=a_ub or None, b_ub=b_ub or None,
                                 bounds=bounds, method='highs')
            except ValueError:
                return None
            if answer.status != 0:
                return None
            # To the nanogram: a solver's 94.99999999999 refused a typed 95.
            ends.append(round(const + sign * float(answer.fun), 9))
        return ends[0], ends[1]

    def _formulation_total_index(self):
        """Where the Total of each formulation box's own limit sits in
        quantity_constraints, or None. It is found by its tag, never by its
        ingredients: a limit the user typed on every ingredient by hand is a
        different limit that happens to cover the same names."""
        for i, qc in enumerate(getattr(self, 'quantity_constraints', [])):
            if qc.get('source') == 'formulation_total':
                return i
        return None

    def has_formulation_total(self):
        """True while the project says how big a formulation is. The one
        question four screens ask — tab 1's box, tab 2's hidden box, the
        seed and the store — so it is answered in one place."""
        return getattr(self, 'formulation_total', None) is not None

    def _snap_to_total(self, recipe, total):
        """Move one candidate onto the total, or None if it cannot get
        there, with every rule row at or above nothing.

        The projection itself is _project_onto_total below. What this adds
        is the floor: a rule row is an amount like any other, and no amount
        is weighed out below nothing. A rule with a negative low end — Salt
        = 20 − Pea protein, with Pea protein reaching 25 — let the
        projection land Salt at −5 g on a size total_reach had just called
        reachable, and Generate then handed back a formulation the app's
        own check calls invalid.

        So the answer is read back, and a rule row below its floor is
        PINNED at 0 — which is a statement about the rows it is worked out
        from — while the total is projected again over what is left. Each
        pass freezes at least one more row, so the loop is bounded by the
        rows the search moves.
        """
        held, floor_rows = {}, self._free_ingredients()
        base = recipe
        for _ in range(len(floor_rows) + 1):
            snapped = self._project_onto_total(base, total, held)
            if snapped is None:
                return None
            below = self._rule_row_below_zero(snapped)
            if below is None:
                return snapped
            pinned = self._pin_rule_at_zero(snapped, below, held)
            if pinned is None:
                return None
            held.update(pinned)
            base = snapped
        return None

    def _rule_row_below_zero(self, recipe):
        """The first rule row this formulation puts below nothing, or None
        while every one of them is a real amount. The same question
        _check_constraints asks, asked here so the projection can answer
        it instead of being refused for it."""
        for name, form in self._resolved_forms().items():
            value = self._form_value(form, recipe)
            if value < -1e-9 * (1.0 + abs(value)):
                return name
        return None

    def _pin_rule_at_zero(self, snapped, name, held):
        """Move the rows one rule is worked out from until the rule comes
        out at exactly 0, and hand back what every one of them was moved
        to — or None when they cannot get it there.

        The share-out is the projection's own: each row takes a share of
        the correction in proportion to the room it has left, in what that
        room is WORTH to the rule. Every row the rule names comes back
        held, moved or not, so the rule is a constant from here on and the
        next projection cannot push it under again.
        """
        form = self._resolved_forms()[name]
        free = {v['name']: v for v in self._free_ingredients()}
        rows = [n for n, coeff in form.terms.items()
                if coeff and n in free and n not in held]
        if not rows:
            return None
        need = -self._form_value(form, snapped)
        room, moving = [], []
        for row in rows:
            var = free[row]
            coeff = form.terms[row]
            value = _amount(snapped.get(row))
            # Which way this row raises the rule, and how far it can go
            # before it runs out of its own allowed amounts.
            headroom = (float(var['bounds'][1]) - value if coeff > 0
                        else value - float(var['bounds'][0]))
            room.append(max(0.0, abs(coeff) * headroom))
            moving.append((row, coeff, value))
        gained = _share_to_total([0.0] * len(rows), room, need)
        if abs(sum(gained) - need) > 1e-6 * (1.0 + abs(need)):
            return None
        pinned = {}
        for (row, coeff, value), worth in zip(moving, gained):
            step = worth / abs(coeff)
            pinned[row] = value + (step if coeff > 0 else -step)
        return pinned

    def _project_onto_total(self, recipe, total, held=None):
        """Move one candidate onto the total, or None if it cannot get there.

        A total is an equality on a sum, and rejection sampling is hopeless
        against one: near the ends of what the allowed amounts reach, almost
        no random point lands in the band, and the opening batch failed with
        a sentence about limits being too restrictive. So the space-filling
        point is not tested against the total, it is PROJECTED onto it — the
        part of each amount above its Lowest is rescaled so the sum comes
        out right, clipped back into the allowed amounts, and the leftover
        redistributed among the amounts that still have room. The design
        stays spread out; it now spreads across the face of the box the
        total cuts, which is the only place a valid formulation lives.

        A fixed ingredient takes no part: its Lowest is its Highest, so its
        amount comes off the target first and never moves.

        A formula row takes no part either, but it changes what moving
        another row is WORTH. Each row the search moves carries an effective
        coefficient — 1 for itself, plus whatever every formula reads it at
        — so putting a gram into it may add more than a gram to the total,
        or less, or nothing. The rescaling is done in those coefficients; a
        row worth nothing or less takes no share of a correction. When every
        coefficient is 0, which is exactly what a balance row makes true,
        the total holds wherever the point already is and the candidate
        comes back as it went in, with the formulas written in."""
        held = dict(held or {})
        form = LinearForm()
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            form = form + self._linear_form(var['name'])
        constant = form.const + form.batch * self._batch_size()
        by_name = self._by_name()
        weights = {}
        for name, coeff in form.terms.items():
            var = by_name.get(name)
            if var is None:
                continue
            if name in held:
                # A row pinned by a rule's own floor. It is a number now,
                # not somewhere to put a correction.
                constant += coeff * float(held[name])
            elif self.is_fixed(var):
                constant += coeff * self._fixed_value(var)
            elif var.get('category', 'ingredient') != 'ingredient':
                # A process setting a formula reads. The search moves it,
                # but not onto the total: it is whatever this candidate
                # already says it is.
                constant += coeff * _amount(recipe.get(name))
            else:
                weights[name] = coeff

        names, lows, caps, start = [], [], [], []
        for var in self._free_ingredients():
            if var['name'] in held:
                continue
            low = float(var['bounds'][0])
            high = float(var['bounds'][1])
            value = _amount(recipe.get(var['name']))
            names.append(var['name'])
            lows.append(low)
            caps.append(max(0.0, high - low))
            start.append(min(max(value - low, 0.0), max(0.0, high - low)))
        coeffs = [weights.get(name, 0.0) for name in names]

        base = constant + sum(c * low for c, low in zip(coeffs, lows))
        base += sum(c * s for c, s in zip(coeffs, start) if c <= 0)
        movable = [i for i, c in enumerate(coeffs) if c > 0]
        sinks = [i for i, c in enumerate(coeffs) if c < 0]
        need = float(total) - base
        snapped = dict(recipe)
        snapped.update(held)
        for i, name in enumerate(names):
            snapped[name] = lows[i] + start[i]

        if not movable and not sinks:
            # Nothing the search moves changes the total. Either the point
            # is already on it — every ingredient fixed and adding up, or a
            # balance row making it hold identically — or nothing can put it
            # there. The same slack _check_constraints allows the total's
            # own limit, so the two agree about one candidate.
            if abs(need) > 1e-6 * (1.0 + abs(float(total))):
                return None
            for var in self.variables:
                if (var.get('category', 'ingredient') == 'ingredient'
                        and not self.has_formula(var) and self.is_fixed(var)):
                    snapped[var['name']] = self._fixed_value(var)
            return self.fill_formulas(snapped)

        # Which way each row moves the total, and how far. A row worth more
        # than nothing raises it by rising; a row worth LESS than nothing —
        # one a formula subtracts more of than it adds — raises it by
        # falling, and lowers it by rising. Both are real ways onto the
        # total, and leaving the second out is what made total_reach and
        # this disagree about the same project: the reach counted a row the
        # projection would not move.
        room = sum(coeffs[i] * caps[i] for i in movable)
        lift = sum(-coeffs[i] * start[i] for i in sinks)
        drop = sum(-coeffs[i] * (caps[i] - start[i]) for i in sinks)
        if need < -drop - 1e-9 or need > room + lift + 1e-9:
            return None         # the ingredients that can move cannot reach it
        # The rows worth more than nothing go first, so a point a one-sided
        # projection already handled comes out of this exactly as it did
        # before; what is left over is what the rows worth less than nothing
        # have to answer for.
        up_need = min(max(need, 0.0), room)
        sink_need = need - up_need
        # Worked in what each part of an amount is WORTH to the total, so
        # the share-out below is the one it always was and the coefficients
        # are divided back out at the end.
        free = _share_to_total([coeffs[i] * start[i] for i in movable],
                               [coeffs[i] * caps[i] for i in movable],
                               up_need)
        for k, i in enumerate(movable):
            snapped[names[i]] = lows[i] + free[k] / coeffs[i]
        if sinks:
            # Read from the row's Highest down, so the same share-out reads
            # a rising number as a rising total here too.
            headroom = [-coeffs[i] * (caps[i] - start[i]) for i in sinks]
            fell = _share_to_total(
                headroom, [-coeffs[i] * caps[i] for i in sinks],
                sum(headroom) + sink_need)
            for k, i in enumerate(sinks):
                snapped[names[i]] = (lows[i] + caps[i]
                                     + fell[k] / coeffs[i])
        return self.fill_formulas(snapped)

    def _formulation_total_bounds(self, total):
        """The band a total is enforced as: the total, give or take
        FORMULATION_TOTAL_TOLERANCE."""
        value = float(total)
        return (value * (1.0 - self.FORMULATION_TOTAL_TOLERANCE),
                value * (1.0 + self.FORMULATION_TOTAL_TOLERANCE))

    def set_formulation_total(self, total):
        """Every suggested formulation adds up to `total`.

        Stored as a number in its own right AND written as the limit over
        every ingredient, because the limit is what the cold start and the
        model already obey — there is no second mechanism to keep in step.
        The band never makes a reachable total infeasible: the total itself
        is a point the allowed amounts reach, and the band is centred on it.

        Refused, in the numbers, when the allowed amounts cannot add up to it
        at all, and refused in the usual words while the ingredients are not
        all in one unit — a sum across units is a number of nothing."""
        value = float(total)
        balance = self._balance_row()
        if balance is None:
            lowest, highest = self.total_reach()
            if value > highest:
                raise ValueError(wording.total_not_reachable_at_most(
                    self.batch_total_text(value),
                    self.size_bound_text(highest, up=False)))
            if value < lowest:
                raise ValueError(wording.total_not_reachable_at_least(
                    self.batch_total_text(value),
                    self.size_bound_text(lowest, up=True)))
            # Inside the allowed amounts, and still past what the Limits
            # let them add up to (the limits written as a % of the default
            # move with it, so they are not asked).
            limited = self.limited_total_reach(skip_percent=True)
            if limited is not None:
                if value > limited[1] + 1e-9:
                    raise ValueError(wording.limits_allow_at_most(
                        self.size_bound_text(limited[1], up=False)))
                if value < limited[0] - 1e-9:
                    raise ValueError(wording.limits_allow_at_least(
                        self.size_bound_text(limited[0], up=True)))
        else:
            # With a balance row every formulation adds up to the batch size
            # by construction, so the reach is that number at both ends and
            # the two sentences above would compare it with itself. The
            # question that is left is whether there is anything for the
            # balance to be: the other ingredients have a lowest sum, and a
            # batch size under it leaves the balance below nothing.
            others = {v['name'] for v in self.variables
                      if v.get('category', 'ingredient') == 'ingredient'
                      and v['name'] != balance['name']}
            least = self._form_reach(
                self._weighted_form(
                    lambda name: 1.0 if name in others else 0.0), value)[0]
            # The balance's own Lowest is enforced (_held_range), so the
            # size has to leave it at least that. Its Highest is not asked
            # here: a rest row still has no largest batch size the box
            # refuses — a size past what the other rows can take up is
            # refused by Generate, and said under the grid, in the row's
            # own name and range (_fill_range_refusal).
            floor, _top = self._held_range(balance)
            unit = self._unit_of(balance)
            if value < least + floor - 1e-9:
                raise ValueError(wording.balance_would_go_negative(
                    balance['name'], self.batch_total_text(value),
                    self.size_bound_text(least + floor, up=True), unit=unit,
                    floor_text=(join_unit(_fmt_g(floor), unit) if floor > 0
                                else None)))
        # A project every one of whose amounts can be 0 reaches 0, so the
        # sentence above lets a total of nothing through. It is refused in
        # the same shape rather than as the band's own "At least must be less
        # than At most", which named two boxes the user never saw.
        if value <= 0:
            raise ValueError(wording.total_not_reachable_at_all(
                self.batch_total_text(value)))
        low, high = self._formulation_total_bounds(value)
        index = self._formulation_total_index()
        if (value == getattr(self, 'formulation_total', None)
                and index is not None):
            return                      # a rerun, not a change: no save
        # Written before it is stored: add_total_mass_constraint refuses a
        # set of ingredients that share no unit, and a stored total whose
        # limit was refused would say the suggestions add up to something
        # nothing holds them to.
        previous = (self.quantity_constraints.pop(index)
                    if index is not None else None)
        try:
            self.add_total_mass_constraint(low, high,
                                           source='formulation_total')
        except ValueError:
            # Refused (the ingredients share no unit): the project is left
            # exactly as it was, rather than holding a total nothing enforces.
            if previous is not None:
                self.quantity_constraints.insert(index, previous)
            raise
        self._keep_limit_position(index)
        self.formulation_total = value
        # The open batch was generated under the old answer: its rows were
        # built to a total that no longer holds, and its sheets name it. It
        # goes the way every other set-up change sends it, with the same
        # notice, rather than sitting on screen as a batch nothing on tab 1
        # describes.
        self._drop_pending_batch()
        self.save()
        # Every limit written as a % of batch size is a percent OF this
        # number, so a new one rewrites them all in the one place that
        # knows the new figure.
        return self._resync_percent_limits()

    def _keep_limit_position(self, index):
        """Put the limit just appended back where the old one stood. A limit
        that jumped to the bottom of the Limits list every time the ingredient
        list was touched read as a new limit the user had not written."""
        if index is None or index >= len(self.quantity_constraints) - 1:
            return
        self.quantity_constraints.insert(index, self.quantity_constraints.pop())

    def _drop_percent_limits(self):
        """Every limit written as a % of batch size, taken off the project
        and handed back plain (no 'reason' on it yet). There is nothing
        left for one to be a percent OF the moment the default that wrote
        it is gone — whichever door took the default away: the box
        cleared, a unit split across the ingredients, or amounts that no
        longer reach it."""
        dropped = [qc for qc in self.quantity_constraints if qc.get('percent')]
        if dropped:
            self.quantity_constraints = [
                qc for qc in self.quantity_constraints if not qc.get('percent')]
        return dropped

    def clear_formulation_total(self):
        """Back to "any total the allowed amounts reach": the number goes and
        so does the limit it wrote — and every limit written as a % of
        batch size goes with it, one line each: there is nothing left for
        it to be a percent OF. A no-op when there is nothing to clear, so a
        rerun does not bump the file's mtime.

        Returns the one-line notice for every percent limit taken with it,
        as (kind, message) pairs — the shape every other door onto
        limit_removed_messages hands the screen."""
        index = self._formulation_total_index()
        if index is None and getattr(self, 'formulation_total', None) is None:
            return []
        if index is not None:
            self.quantity_constraints.pop(index)
        removed = self._drop_percent_limits()
        self.formulation_total = None
        self._drop_pending_batch()
        self.save()
        return self.limit_removed_messages(
            [dict(qc, reason='no_default') for qc in removed])

    def _resync_percent_limits(self):
        """Rewrite every limit written as a % of batch size against the
        CURRENT default, and drop the ones the new number leaves nothing
        can meet — named through limit_removed_messages like every other
        limit an edit empties of meaning (reason 'percent_unreachable').

        Runs at the end of set_formulation_total. A percent limit stores
        the percent it was written as, not only the grams it came to that
        day, exactly so a later default can rewrite it here instead of
        stranding it at yesterday's number.

        Returns the (kind, message) pairs the screen owes: one line saying
        the rewrite happened, at all, whenever a percent limit exists to
        rewrite, and then one per limit it had to drop."""
        total = getattr(self, 'formulation_total', None)
        if total is None or not any(
                qc.get('percent') for qc in self.quantity_constraints):
            return []
        to_grams = lambda p: None if p is None else p / 100.0 * total
        kept, removed = [], []
        for qc in self.quantity_constraints:
            percent = qc.get('percent')
            if not percent:
                kept.append(qc)
                continue
            rewritten = dict(qc)
            if percent.get('exactly') is not None:
                rewritten['exactly'] = to_grams(percent['exactly'])
                rewritten['min'], rewritten['max'] = \
                    self._formulation_total_bounds(rewritten['exactly'])
            else:
                rewritten['min'] = to_grams(percent['min'])
                rewritten['max'] = to_grams(percent['max'])
            if self._quantity_limit_refusal(rewritten):
                removed.append(dict(rewritten, reason='percent_unreachable'))
            else:
                kept.append(rewritten)
        self.quantity_constraints = kept
        self.save()
        messages = [("info", wording.percent_limits_rebased(
            self.batch_total_text(total)))]
        messages += self.limit_removed_messages(removed)
        return messages

    def _sync_formulation_total(self):
        """Keep the total's limit true to the ingredient list, and return
        what was dropped so the screen can say so.

        The limit is over EVERY ingredient, so every edit to the list moves
        it: an ingredient added is one more the total has to cover, one
        deleted is one fewer, and a unit set on one of them can leave the sum
        adding grams to millilitres. Three answers, in order — rewrite it,
        drop it because the amounts can no longer reach the total, drop it
        because there is no one unit to add them in.

        Either drop takes every % of batch size limit with it: an edit that
        blanks the default the same way clear_formulation_total's own box
        does must own the same consequence, or a percent limit is left
        naming a batch size that no longer exists — and still enforced at
        yesterday's grams, silently."""
        total = getattr(self, 'formulation_total', None)
        index = self._formulation_total_index()
        if total is None:
            if index is not None:
                self.quantity_constraints.pop(index)
            return []
        if index is not None:
            self.quantity_constraints.pop(index)
        # The unit is carried out with it: by the time the screen names the
        # total that went, the ingredients may share no unit for it to look
        # up, and a bare '100' names no amount at all.
        gone = {'ingredients': [], 'source': 'formulation_total',
                'total': float(total),
                'unit': self.one_amount_unit() or self.majority_amount_unit()}
        if self.has_ingredients() and len(self.ingredient_units()) > 1:
            self.formulation_total = None
            return [dict(gone, reason='unit')] + [
                dict(qc, reason='no_default')
                for qc in self._drop_percent_limits()]
        lowest, highest = self.total_reach()
        # Nothing weighed out reaches (0, 0), so a project whose last
        # ingredient has just gone falls through to the same answer as one
        # whose amounts no longer add up: the total is unreachable.
        if not self.has_ingredients() or not lowest <= float(total) <= highest:
            self.formulation_total = None
            return [dict(gone, reason='unreachable')] + [
                dict(qc, reason='no_default')
                for qc in self._drop_percent_limits()]
        low, high = self._formulation_total_bounds(total)
        self.add_total_mass_constraint(low, high, source='formulation_total')
        self._keep_limit_position(index)
        return []

    def recorded_total(self, batch_no):
        """What batch `batch_no` was actually made to, for a batch already
        recorded: its own stored total, and the project's only for a batch
        made before totals were stored at all.

        The opposite order to open_round_size, and deliberately: a round on
        the bench is being made NOW, to whatever the bench or the project
        says; a round in the records was made once, to a number that cannot
        change afterwards because someone later typed a different default on
        tab 1.

        None means "as generated", whether the batch recorded that answer
        itself or predates the record being kept at all. Falling back to the
        project's current total put a number on a batch nobody made to it.
        """
        stored = self.batch_total(batch_no)
        return None if stored is None else float(stored)

    def open_round_size(self):
        """The batch size the OPEN round is being made to: the size the bench
        typed on the round screen if there is one, else the project's
        default, else None for as generated.

        The round's own answer wins. Until 0.5.0 the project's default hid
        tab 2's box altogether, so one accessor (`sheet_total`) could put the
        project first and be right for the bench as well as for the records;
        now the box is always there, scaling the round is how a bench makes
        one round bigger than the default, and the two questions have
        opposite answers. They are two accessors accordingly: this one for
        the round on the bench, `recorded_total` for a round in the records,
        and nothing has to pick between them.
        """
        stored = getattr(self, 'pending_batch_total', None)
        if stored is not None:
            return float(stored)
        project_total = getattr(self, 'formulation_total', None)
        return None if project_total is None else float(project_total)

    def set_premix_smallest_quantity(self, name, grams):
        """The smallest quantity of one pre-mix that blends evenly, in the
        amount unit. 100 g is the floor every pre-mix carries unless it is
        told otherwise; a blend of five fine powders and coarse salt may
        need more before it is homogeneous, and a page that prints
        `Amount (g)` beside `Composition (%)` at exactly 100 g prints one
        column twice."""
        premix = self._premix_by_name(name)
        value = None if grams is None else float(grams)
        if value is not None and value <= 0:
            raise ValueError(wording.PREMIX_QUANTITY_POSITIVE)
        premix['smallest'] = value
        self.save()
        return value

    def premix_smallest_quantity(self, name):
        """What `name` will not be made less than."""
        premix = (getattr(self, 'premixes', None) or {}).get(name) or {}
        return float(premix.get('smallest') or PREMIX_SMALLEST_QUANTITY)

    def premix_make_quantity(self, need, name=None):
        """How much of a portioned pre-mix to make for a round that takes
        `need` out of it: the larger of the need plus a tenth and the
        smallest quantity that blends evenly, rounded up to the next 5 g.

        `make 85.71 g` asks for a blend dispensed with zero loss — nothing
        in the bowl, nothing on the paddle, nothing on the scoop. And
        `make 7.50 g` of four fine powders and coarse salt cannot be blended
        to any homogeneity nor portioned out of without the salt segregating
        to the bottom, so the third formulation gets a different seasoning
        from the first. A floor and a tenth over fix both.
        """
        floor = (self.premix_smallest_quantity(name) if name
                 else PREMIX_SMALLEST_QUANTITY)
        wanted = max(float(need) * 1.1, floor)
        return math.ceil(wanted / 5.0) * 5.0

    def round_make_quantities(self, batch=None, total=None):
        """[(pre-mix, how much to make, what this round needs)] for every
        portioned pre-mix in the round, in grid order. These numbers ARE
        weighed, once, on the pre-mix's own page."""
        if batch is None:
            batch = self.pending_batch or []
        if total is None:
            total = self.open_round_size()
        rows = self._batch_rows(batch)
        made = []
        for name in self.premix_grid_order():
            if self.premixes[name]['mode'] != PREMIX_PORTIONED:
                continue
            need = sum(round(float(self.shown_recipe(row, total)[0]
                                   .get(name, 0) or 0.0), 2) for row in rows)
            made.append((name, self.premix_make_quantity(need, name), need))
        return made

    def round_on_hand_totals(self, batch=None, total=None):
        """[(name, how much the round needs in all)] for every raw material
        that is NOT weighed together into a pre-mix: the rows of the list,
        a worked-out row included, added across the formulations.

        A portioned pre-mix's parts are on the block above, at the numbers
        they are really weighed at; these are shopping totals and are never
        weighed at the number printed.
        """
        if batch is None:
            batch = self.pending_batch or []
        if total is None:
            total = self.open_round_size()
        inside = {p['name'].lower()
                  for name, premix in self.premixes.items()
                  if premix['mode'] == PREMIX_PORTIONED
                  for p in self.premix_parts(name, self.pending_batch_no)}
        totals, order = {}, []
        for row in self._batch_rows(batch):
            recipe, _ = self.shown_recipe(row, total)
            for var in self._ingredients():
                name = var['name']
                if name in self.premixes:
                    continue      # made on its own page, not bought
                # Two decimals, the printed ones: the three amounts on the
                # page above add to 27.13 and the total said 27.14, and a
                # bench that checks its arithmetic chases a gram that is
                # not there.
                amount = round(float(recipe.get(name, 0.0) or 0.0), 2)
                if name not in totals:
                    totals[name] = 0.0
                    order.append(name)
                totals[name] += amount
        # A part of a portioned pre-mix that is ALSO a row of its own keeps
        # its row's total here; the pre-mix's share of it is on the page
        # that makes the pre-mix.
        return [(name, round(totals[name], 2)) for name in order
                if name.lower() not in inside or name in totals]

    def round_shopping_totals(self, batch=None, total=None):
        """[(name, grams)] — everything the open round needs, added across
        every one of its formulations at the round's own batch size
        (open_round_size): what the summary sheet's shopping-total block
        (Task 5) is made from.

        A weighed pre-mix's parts are already rows, and are added in like
        any other ingredient. A portioned pre-mix's own row is not
        something bought under that name — nobody weighs out '40 g of Dry
        blend' at the shop — so its grams are shared out to its parts, by
        the make-up the round was generated with (premix_parts through
        pending_batch_no), and added under the PARTS' names instead. A part
        named by more than one pre-mix, or one that is also a row of its
        own because it is part of a weighed group as well, is added once
        for every place its mass actually is: its own row (if it has one)
        once, and each portioned pre-mix's share of it once each — never
        twice for the same row, because a portioned pre-mix's row is never
        also counted under its own name."""
        if batch is None:
            batch = self.pending_batch or []
        if total is None:
            # The round's own size, whichever way the batch arrived: a
            # caller handing over the rows and leaving the size out was
            # quietly given the project's default instead.
            total = self.open_round_size()
        totals, order = {}, []

        def add(name, grams):
            if name not in totals:
                totals[name] = 0.0
                order.append(name)
            totals[name] += grams

        for row in self._batch_rows(batch):
            recipe, _ = self.shown_recipe(row, total)
            for var in self._ingredients():
                name = var['name']
                amount = float(recipe.get(name, 0.0) or 0.0)
                premix = self.premixes.get(name)
                if premix and premix.get('mode') == PREMIX_PORTIONED:
                    parts = self.premix_parts(name, self.pending_batch_no)
                    share_total = sum(p['share'] for p in parts) or 100.0
                    for part in parts:
                        add(part['name'], amount * part['share'] / share_total)
                else:
                    add(name, amount)
        return [(name, totals[name]) for name in order]

    # ------------------------------------------------------------------ #
    #  Utility Scoring
    # ------------------------------------------------------------------ #

    def score_parts(self, results_dict, formulation_no=None):
        """Each measurement's part of the Overall score, in self.objectives
        order: {'name', 'goal', 'applies', 'rating', 'utility'}. `utility`
        is the fraction of its share the rating earns (1 on target, losing
        1/(max - min) per point off), None when the measurement does not
        apply or has no value. _compute_utility adds these up, and the
        Results tab's "How the score is worked out" shows them
        (score_breakdown), so the two can never disagree."""
        parts = []
        for obj in self.objectives:
            applies = self._applies_to(obj, formulation_no, results_dict)
            raw_val = results_dict.get(obj['name'])
            utility = None
            if applies and raw_val is not None:
                val = float(raw_val)

                min_v = obj.get('min_val', 0.0)
                max_v = obj.get('max_val', 10.0)
                rng = max_v - min_v
                if rng == 0:
                    rng = 1.0

                norm_val = max(0.0, min(1.0, (val - min_v) / rng))

                if obj['goal'] == 'max':
                    utility = norm_val
                elif obj['goal'] == 'min':
                    utility = 1.0 - norm_val
                elif obj['goal'] == 'target':
                    targ_val = obj.get('target', (max_v + min_v) / 2)
                    norm_targ = (targ_val - min_v) / rng
                    utility = max(0.0, 1.0 - abs(norm_val - norm_targ))
                else:
                    utility = 0.0
            parts.append({'name': obj['name'], 'goal': obj.get('goal'),
                          'applies': applies,
                          'rating': None if raw_val is None else float(raw_val),
                          'utility': utility})
        return parts

    def _share_scale(self, parts):
        """What the shares of the measurements that apply are multiplied
        by so a formulation scored without some still reads on the full
        0-100: 1 when all apply, None when none with a share does."""
        if all(p['applies'] for p in parts):
            return 1.0
        share = sum(float(obj['weight']) for obj, p in zip(self.objectives, parts)
                    if p['applies'])
        if share <= 0:
            return None
        return sum(float(obj['weight']) for obj in self.objectives) / share

    def _compute_utility(self, results_dict, formulation_no=None):
        """Compute a weighted utility score from raw results.

        `formulation_no` says which measurements apply (see _applies_to).
        With every one applying — any project with no measurement added
        partway — the loop below is the whole computation, unchanged. A
        formulation recorded before a measurement was added is scored on
        the ones that apply, their shares rescaled to the full score, so it
        reads on the same 0-100 as every other. Each measurement's part is
        score_parts'."""
        parts = self.score_parts(results_dict, formulation_no)
        total_utility = 0.0
        for obj, part in zip(self.objectives, parts):
            if part['utility'] is None:
                continue
            total_utility += obj['weight'] * part['utility']
        if all(p['applies'] for p in parts):
            return total_utility
        scale = self._share_scale(parts)
        if scale is None:
            return 0.0
        return total_utility * scale

    def score_breakdown(self, index):
        """How formulation `index`'s Overall score is made up, most
        important measurement first: one dict per measurement with 'name',
        'goal', 'rating', 'target' (None unless a Target goal), 'low',
        'high', 'applies', 'share_of_score' (its share, rescaled as
        _compute_utility rescales it), 'utility' (score_parts') and
        'points' (share x the fraction earned; 0 for a value still waiting,
        None when it does not apply). The points add up to
        Y_history[index]."""
        results = self._results_at(index)
        parts = self.score_parts(results, self._number_at(index))
        scale = self._share_scale(parts) or 0.0
        by_name = {}
        for obj, part in zip(self.objectives, parts):
            share = float(obj['weight']) * scale if part['applies'] else None
            by_name[obj['name']] = {
                'name': obj['name'], 'goal': obj.get('goal'),
                'rating': part['rating'],
                'target': (float(obj.get('target', (obj.get('max_val', 10.0)
                                                    + obj.get('min_val', 0.0)) / 2))
                           if obj.get('goal') == 'target' else None),
                'low': float(obj.get('min_val', 0.0)),
                'high': float(obj.get('max_val', 10.0)),
                'applies': part['applies'], 'share_of_score': share,
                'utility': part['utility'],
                'points': (None if not part['applies']
                           else 0.0 if part['utility'] is None
                           else obj['weight'] * part['utility'] * scale)}
        return [by_name[o['name']] for o in self.measurements_by_importance()]

    # ------------------------------------------------------------------ #
    #  History Editing
    # ------------------------------------------------------------------ #

    def edit_result(self, index, new_results_dict):
        """Edit a previously saved result and recalculate its utility."""
        if index < 0 or index >= len(self.Y_history):
            raise IndexError("There is no formulation at that position.")
        if index < len(self.results_history):
            self.results_history[index] = dict(new_results_dict)
        self.Y_history[index] = self._compute_utility(
            new_results_dict, self._number_at(index))
        # The missing value arrived: a formulation moved to Not scored is
        # scored again, with nothing else to click (save() prunes it).
        self.save()

    def edit_note(self, index, note):
        """Correct one formulation's note. It is part of the record — which
        bowl it was, what went wrong — and a correction that could change
        every number on the row but not the sentence beside them left the
        reader with a note about a formulation that had moved."""
        if index < 0 or index >= len(self.notes_history):
            raise IndexError("There is no formulation at that position.")
        self.notes_history[index] = "" if note is None else stored_note(str(note))
        self.save()

    def edit_amounts(self, index, recipe_dict):
        """Correct the amounts a past formulation was actually made with.

        The encoded row goes with them: the model reads X_history, so a
        recipe fixed on screen and left un-encoded would keep steering the
        next batch towards a formulation nobody made."""
        if index < 0 or index >= len(self.recipe_history):
            raise IndexError("There is no formulation at that position.")
        self.recipe_history[index] = dict(recipe_dict)
        self.X_history[index] = self._encode(recipe_dict)
        self.save()

    def _drop_result(self, index):
        """Take one scored formulation out of every parallel history. No save:
        the caller decides when the file is written, so several deletions can
        share one."""
        if index < 0 or index >= len(self.X_history):
            raise IndexError("There is no formulation at that position.")
        self.X_history.pop(index)
        self.Y_history.pop(index)
        for lst in (self.recipe_history, self.results_history,
                    self.timestamps_history, self.formulation_ids,
                    self.batch_history, self.notes_history):
            if index < len(lst):
                lst.pop(index)

    def delete_result(self, index):
        """Delete one formulation. Later formulations keep their numbers."""
        self._drop_result(index)
        self.save()

    def rewind_to(self, index):
        """Keep only formulations 0..index (inclusive), discard the rest."""
        if index < 0 or index >= len(self.X_history):
            raise IndexError("There is no formulation at that position.")
        keep = index + 1
        self.X_history = self.X_history[:keep]
        self.Y_history = self.Y_history[:keep]
        self.recipe_history = self.recipe_history[:keep]
        self.results_history = self.results_history[:keep]
        self.timestamps_history = self.timestamps_history[:keep]
        self.formulation_ids = self.formulation_ids[:keep]
        self.batch_history = self.batch_history[:keep]
        self.notes_history = self.notes_history[:keep]
        # Left-out formulations belong to their batch. A skipped row from a
        # batch that no longer has any scored rows would otherwise survive as
        # an orphan — it would still be offered for deletion, still count
        # towards the last batch, and still show in All formulations.
        kept = [int(b) for b in self.batch_history if b is not None]
        cut = max(kept) if kept else None
        self.skipped = [s for s in self.skipped
                        if s.get(ROUND_FIELD) is None
                        or (cut is not None and int(s[ROUND_FIELD]) <= cut)]
        self._drop_pending_batch()
        self.save()

    # ------------------------------------------------------------------ #
    #  Internal: Encoding / Decoding / Bounds
    # ------------------------------------------------------------------ #

    def _encode(self, recipe_dict):
        """Encode a recipe dict into a flat numeric vector.

        Missing keys default to 0.0 / absent so that a variable added mid-run
        (adaptive EGBO) re-encodes prior recipes correctly: the new variable was
        at zero concentration in every past mixture, which is exactly EGBO's
        'earlier observations remain valid' property.

        A FORMULA row has no column: its amount is worked out from the rows
        that do, so a column for it would say the same thing twice and the
        GP would be handed a coordinate nothing can choose.
        """
        vector = []
        for var in self.variables:
            if self.has_formula(var):
                continue
            if var['type'] == 'continuous':
                # Missing key => the variable's 'absent' value: 0 for an
                # ingredient (not in the recipe), or a process parameter's
                # baseline (prior batches ran at a fixed setting, not 0).
                absent = var.get('_absent_value', 0.0)
                vector.append(float(recipe_dict.get(var['name'], absent)))
            elif var['type'] == 'categorical':
                chosen = recipe_dict.get(var['name'], None)
                for opt in var['options']:
                    vector.append(1.0 if opt == chosen else 0.0)
        return vector

    def _decode(self, vector):
        """Decode a flat numeric vector back into a recipe dict.

        The formula rows are written in at the end, from the rows the
        vector holds: they left the search, so they are worked out rather
        than read off it."""
        recipe = {}
        idx = 0
        for var in self.variables:
            if self.has_formula(var):
                continue
            if var['type'] == 'continuous':
                recipe[var['name']] = float(vector[idx])
                idx += 1
            elif var['type'] == 'categorical':
                n_opts = len(var['options'])
                one_hot_segment = vector[idx:idx + n_opts]
                best_idx = np.argmax(one_hot_segment)
                recipe[var['name']] = var['options'][best_idx]
                idx += n_opts
        return self.fill_formulas(recipe)

    def _search_bounds(self):
        """[(low, high)] per column of the [0,1]^d frame the search runs in.

        A FIXED row that varied before it was fixed keeps the range it
        varied over (`search_range`, see _write_bounds) as its frame, widened
        to reach its fixed amount: the formulations made while it varied are
        seen on the scale they were learned on, as in the web app.

        A FIXED row with no such memory is one point, and a point has no
        frame: normalizing by a
        zero span is a division by zero, and it is the encoded history that
        is handed through that normalization to the GP. So that column is
        widened — to whatever the recorded formulations already span, so the
        history still lands inside [0, 1], and to one unit when they span
        nothing at all. The row itself does not move: _get_fixed_features
        pins its coordinate inside the widened frame.

        A FORMULA row has no column here either: _encode left it out, so
        the frame has nothing to place."""
        spans = []
        col = 0
        for var in self.variables:
            if self.has_formula(var):
                continue
            if var['type'] == 'continuous':
                lo, hi = float(var['bounds'][0]), float(var['bounds'][1])
                # A row whose ABSENT value sits outside its allowed
                # amounts: an ingredient added mid-run with a Lowest above 0
                # (0.5.0 lets the grid ask for that), or a setting fixed away
                # from the baseline its past bakes ran at. Those formulations
                # really are encoded at that value, so the frame has to reach
                # it or the GP is handed training rows outside its own [0, 1]
                # box.
                #
                # Only when some recipe actually LACKS the row, which is the
                # only way the absent value reaches the encoding. An
                # ingredient that has been there all along was recorded at
                # its own amounts, and widening its frame down to 0 would
                # change what the GP sees for every project that has one.
                absent = var.get(
                    '_absent_value',
                    0.0 if var.get('category', 'ingredient') == 'ingredient'
                    else None)
                if absent is not None and any(var['name'] not in recipe
                                              for recipe in self.recipe_history):
                    lo, hi = min(lo, float(absent)), max(hi, float(absent))
                # A row fixed after it varied: normalized on the range it
                # varied over (see _write_bounds), widened to reach the
                # amount it is fixed at if that lies outside it.
                remembered = (self._remembered_range(var)
                              if self.is_fixed(var) else None)
                if remembered is not None:
                    lo, hi = min(lo, remembered[0]), max(hi, remembered[1])
                if hi <= lo:
                    # The rows as the models learn them (review B1): a
                    # formulation made to another batch size is placed at
                    # the Formulation total here too.
                    seen = [float(row[col])
                            for row in self.model_X(range(len(self.X_history)))
                            if col < len(row)]
                    lo, hi = min([lo] + seen), max([hi] + seen)
                    # A floor, not just "wider than zero": a history that
                    # moved by 1e-13 is a span the normalization would
                    # divide by, and the frame would blow up rather than
                    # break. Scaled by the numbers themselves, because a
                    # setting at 175 °C and an amount at 0.0001 g are not
                    # near each other on the same absolute scale.
                    if hi - lo <= _FIXED_SPAN_FLOOR * max(1.0, abs(lo)):
                        hi = lo + 1.0
                spans.append((lo, hi))
                col += 1
            elif var['type'] == 'categorical':
                for _ in var['options']:
                    spans.append((0.0, 1.0))
                    col += 1
        return spans

    def _get_bounds(self):
        """Return a (2, dim) tensor of [mins, maxs] for all variables."""
        spans = self._search_bounds()
        return torch.tensor([[lo for lo, _ in spans], [hi for _, hi in spans]],
                            dtype=torch.double)

    # ------------------------------------------------------------------ #
    #  Internal: Constraint Helpers
    # ------------------------------------------------------------------ #

    def _get_botorch_constraints(self):
        """Build BoTorch inequality constraints from property + quantity
        constraints, and the floor every formula row carries.

        Every limit is written out through _linear_form before it meets a
        column, so a limit that names a row which is worked out becomes
        coefficients on the rows it is worked out FROM, plus an offset. A
        limit that comes out a constant is dropped when the constant meets
        it and refused when it does not — the same branch a limit only
        fixed rows feed has always taken."""
        constraints_list = []
        columns = self._search_columns()
        frame = self._search_frame()
        known = {var['name'] for var in self.variables
                 if var['type'] == 'continuous'}

        # Property limits, per 100 g of the finished formulation. The average
        # Σ a·p / Σ a is not linear, but "at most L" rearranges to the linear
        # Σ a × (p − L) ≤ 0, which is what BoTorch can be handed. Every
        # ingredient carries a coefficient, including one with none of the
        # property at all: adding water is how a formulation is diluted.
        for constr in self.constraints:
            metric = constr['metric']
            for bound, sense in (('min', 1.0), ('max', -1.0)):
                if constr[bound] is None:
                    continue
                form = self._weighted_form(
                    self._property_coeff(metric, constr[bound]))
                indices, coeffs, offset = self._form_over_columns(
                    form, columns, frame=frame)
                if not indices:
                    # Every ingredient carrying this property is FIXED or
                    # worked out, so the average is one number and there is
                    # nothing for the solver to choose. Dropping the row
                    # here let `ask` hand back formulations the app's own
                    # _check_constraints then calls invalid, with nothing on
                    # screen to say why.
                    self._refuse_unreachable_limit(
                        self._property_limit_refusal(constr))
                    continue
                constraints_list.append((
                    torch.tensor(indices, dtype=torch.long),
                    torch.tensor([sense * c for c in coeffs],
                                 dtype=torch.double),
                    -sense * offset,
                ))

        # Quantity constraints (direct sum of ingredient quantities)
        for qc in getattr(self, 'quantity_constraints', []):
            form = LinearForm()
            for ing_name in qc['ingredients']:
                if ing_name in known:
                    form = form + self._linear_form(ing_name)
            indices, coeffs, offset = self._form_over_columns(
                form, columns, frame=frame)

            if not indices:
                # The sum is the constant `offset`: every row this limit
                # reads is FIXED, or worked out from rows that are. Either
                # the constant meets the limit or it cannot — and "cannot"
                # is a refusal, not a row to drop silently.
                self._refuse_unreachable_limit(self._quantity_limit_refusal(qc))
                continue
            t_idx = torch.tensor(indices, dtype=torch.long)
            t_coeffs = torch.tensor(coeffs, dtype=torch.double)

            if qc['min'] is not None:
                constraints_list.append((t_idx, t_coeffs, qc['min'] - offset))
            if qc['max'] is not None:
                constraints_list.append((t_idx, -t_coeffs, -(qc['max'] - offset)))

        # The floor every formula row carries. An amount worked out from the
        # others is still an amount: below zero it is nothing anybody can
        # weigh, and the search has to be told so rather than shown it
        # afterwards. The Fill to total row also carries its own Lowest and
        # Highest (_held_range): batch size − every other ingredient held
        # between them, as two limits on the rows it is worked out from.
        for var in self._formula_rows():
            low, high = self._held_range(var)
            indices, coeffs, offset = self._form_over_columns(
                self._linear_form(var['name']), columns, frame=frame)
            if not indices:
                if offset < 0:
                    self._refuse_unreachable_limit(wording.formula_below_zero(
                        var['name'], self._unit_of(var)))
                if offset < low - limit_slack(low) or (
                        high is not None
                        and offset > high + limit_slack(high)):
                    self._refuse_unreachable_limit(self._fill_range_refusal())
                continue
            if self._fill_pinned_at(var) is not None:
                # Lowest equal to Highest: an equality, handed over as one
                # (_get_botorch_equalities). Two inequalities meeting at a
                # point leave the samplers no interior to start from.
                continue
            # Only an end the allowed amounts can pass is handed over: an
            # end they never reach is a limit that cannot bind, and leaving
            # it out keeps the model's problem exactly what it was for every
            # project whose range was always going to hold.
            if low > 0.0 or high is not None:
                reach = self._form_reach(self._linear_form(var['name']),
                                         self._batch_size())
                if reach[0] >= low:
                    low = 0.0
                if high is not None and reach[1] <= high:
                    high = None
            t_idx = torch.tensor(indices, dtype=torch.long)
            t_coeffs = torch.tensor(coeffs, dtype=torch.double)
            constraints_list.append((t_idx, t_coeffs, low - offset))
            if high is not None:
                constraints_list.append((t_idx, -t_coeffs, offset - high))

        # A row's own Lowest and Highest, where its frame is wider than them
        # (_search_bounds widens an ingredient added mid-run with its Lowest
        # kept above 0, so the past rows at 0 stay inside [0, 1]). The box
        # optimize_acqf searches is the whole frame, so without these two
        # rows a suggestion could come back anywhere down to 0.
        for var in self.variables:
            name = var['name']
            if var['type'] != 'continuous' or name not in columns:
                continue
            low, high = float(var['bounds'][0]), float(var['bounds'][1])
            f_low, f_high = frame[name]
            if high == low or (f_low, f_high) == (low, high):
                continue
            idx = torch.tensor([columns[name]], dtype=torch.long)
            span = f_high - f_low
            if low > f_low:
                constraints_list.append((
                    idx, torch.tensor([1.0], dtype=torch.double),
                    (low - f_low) / span))
            if high < f_high:
                constraints_list.append((
                    idx, torch.tensor([-1.0], dtype=torch.double),
                    -(high - f_low) / span))

        return constraints_list

    def _fill_pinned_at(self, var):
        """The one amount the Fill to total row is pinned at (its Lowest
        equal to its Highest), else None."""
        low, high = self._held_range(var)
        if high is None or low <= 0.0 or high - low > limit_slack(high):
            return None
        return high

    def _get_botorch_equalities(self):
        """The equality a pinned Fill to total row makes: batch size − every
        other ingredient = that amount, over the rows the search moves. []
        for every other project, which is what keeps them exactly as they
        were."""
        row = self._balance_row()
        if row is None:
            return []
        at = self._fill_pinned_at(row)
        if at is None:
            return []
        indices, coeffs, offset = self._form_over_columns(
            self._linear_form(row['name']), self._search_columns())
        if not indices:
            return []           # a constant: _get_botorch_constraints says
        return [(torch.tensor(indices, dtype=torch.long),
                 torch.tensor(coeffs, dtype=torch.double), at - offset)]

    def _fixed_ingredients_among(self, names=None):
        """The fixed ingredients out of `names`, in project order — or every
        fixed ingredient when `names` is None, which is what a property
        limit reads (adding water is how a formulation is diluted, so every
        ingredient carries one)."""
        wanted = None if names is None else set(names)
        return [v['name'] for v in self.variables
                if not self.has_formula(v) and self.is_fixed(v)
                and v.get('category', 'ingredient') == 'ingredient'
                and (wanted is None or v['name'] in wanted)]

    def _refuse_limit_the_fixed_rows_break(self, what, refusal, names,
                                           put_back):
        """Refuse a limit at the door it is written at when the rows it reads
        are already pinned at one amount.

        The far end of the same problem the round guards: a limit only fixed
        rows feed is a constant, and a constant the limit does not hold is a
        question with no answer. Caught here it names the rows; let through,
        it surfaced as Generate quietly handing back formulations the app's
        own check calls invalid.

        Only when a fixed row is why. A limit nothing can meet for its own
        sake — a minimum above every ingredient's figure — is refused the
        way it always was, by Generate, because that is a limit the reader
        may still be part way through writing."""
        if not refusal:
            return
        fixed = self._fixed_ingredients_among(names)
        if not fixed:
            return
        put_back()
        raise ValueError(wording.limit_fixed_rows_break(
            what, number_list(fixed), len(fixed) > 1))

    @staticmethod
    def _refuse_unreachable_limit(message):
        """Raise `message` if there is one. The one line between "this limit
        is a constant that happens to hold" and "this limit is a constant
        that does not"."""
        if message:
            raise ValueError(message)

    def _check_constraints(self, recipe_dict):
        """Return True if a recipe satisfies all constraints."""
        # A property limit is read per 100 g of the finished formulation, in
        # the linear form the optimizer is given: Σ amount × (property − limit).
        # A tolerance rides on the size of the numbers, so a candidate that
        # lands exactly on the limit is not rejected by the last bit of a float.
        scale = 1.0 + sum(abs(float(a or 0.0)) for a in recipe_dict.values())
        # A formulation with no ingredients in it has no amount per 100 g, so
        # it meets no property limit. The linear form reads it as 0 ≥ 0 and
        # would let it through: with a minimum nothing can reach, it is the
        # one point left, and the opening-Round sampler finds it.
        empty = self.ingredient_total(recipe_dict) <= 1e-9 * scale
        for constr in self.constraints:
            metric = constr['metric']
            if constr['min'] is None and constr['max'] is None:
                continue
            if empty or self.ingredients_without_property(metric):
                return False
            if constr['min'] is not None:
                slack = 1e-9 * scale * (1.0 + abs(float(constr['min'])))
                if self._property_residual(recipe_dict, metric,
                                           constr['min']) < -slack:
                    return False
            if constr['max'] is not None:
                slack = 1e-9 * scale * (1.0 + abs(float(constr['max'])))
                if self._property_residual(recipe_dict, metric,
                                           constr['max']) > slack:
                    return False

        # Quantity constraints, with the same relative slack the property
        # loop above uses: a sum reached the long way round (as
        # _snap_to_total reaches it, a share at a time) lands a few bits
        # above the limit it was built to sit exactly on, and a candidate
        # rejected by the last bit of a float is a suggestion the bench
        # never sees.
        for qc in getattr(self, 'quantity_constraints', []):
            total_val = sum(recipe_dict.get(name, 0.0) for name in qc['ingredients'])
            slack = limit_slack(total_val)
            if qc['min'] is not None and total_val < float(qc['min']) - slack:
                return False
            if qc['max'] is not None and total_val > float(qc['max']) + slack:
                return False

        # The floor every formula row carries, checked the way the model was
        # told it. An amount worked out from the others is still an amount,
        # and a formulation that asks the bench for less than none of
        # something is not one. The Fill to total row is held inside its
        # own Lowest and Highest as well (_held_range).
        for name, form in self._resolved_forms().items():
            value = self._form_value(form, recipe_dict)
            if value < -1e-6 * (1.0 + abs(value)):
                return False
            low, high = self._held_range(self._var_by_name(name))
            if low > 0.0 and value < low - limit_slack(low):
                return False
            if high is not None and value > high + limit_slack(high):
                return False

        return True

    # ------------------------------------------------------------------ #
    #  Core Loop: Ask / Tell
    # ------------------------------------------------------------------ #

    def premix_readiness_error(self, here=False):
        """Why no round can be made yet, or "". `here` is the caller saying
        the reader is already on Set up, so the sentence points at the fold
        below rather than at the tab they are standing on."""
        for name, premix in self.premixes.items():
            if not premix['parts']:
                return wording.premix_needs_parts(name, here=here)
        return ""

    def ask(self, n_suggestions=1, n_init_random=COLD_START_RUNS, batch_no=None,
            discarded=None):
        """Suggest the next batch of recipes to try.

        A fixed variable (its Lowest is its Highest) is pinned at that one
        amount: the search runs over the rest, while the surrogate still
        sees every past observation.

        `batch_no` is for `Generate a different batch`, which keeps the number
        the batch it replaces was wearing; `discarded` are the formulation
        numbers that regenerate retired, for the one caption that says so.
        Passing the number HERE rather than re-stamping the batch afterwards
        is what stops a regenerate spending a batch number nobody ever saw.
        """
        for constraint in self.constraints:
            if constraint['min'] is None and constraint['max'] is None:
                continue
            gaps = self.ingredients_without_property(constraint['metric'])
            if gaps:
                raise ValueError(wording.missing_property_values(constraint['metric'], number_list(gaps)))
        missing = self.premix_readiness_error()
        if missing:
            raise ValueError(missing)
        if not self.varying_variables():
            raise ValueError(wording.EVERYTHING_IS_FIXED)
        # The Fill to total row's own range, out of reach of every allowed
        # amount of the other rows: refused in that row's name, before any
        # search is asked to find what cannot exist.
        refusal = self._fill_range_refusal()
        if refusal:
            raise ValueError(refusal)
        with self._premixes_for_generation(batch_no) as makeups:
            bounds_tensor = self._get_bounds()
            dim = bounds_tensor.shape[1]

            # Cold start: space-filling Sobol sequence
            # Counted in formulations with all their results: one still
            # waiting teaches the model nothing yet.
            if self.complete_count() < n_init_random:
                recipes = self._ask_cold_start(n_suggestions, bounds_tensor, dim)
            else:
                # Warm: GP-based Bayesian optimization
                recipes = self._ask_optimize(n_suggestions, bounds_tensor, dim)
                if self.has_formulation_total():
                    recipes = [self._snapped_if_it_still_fits(rec)
                               for rec in recipes]

        # A setting is dialled in, not weighed, so it is issued on the
        # step its dial has. It takes no part in the mass balance, so this
        # moves nothing else on the row.
        recipes = [self._settings_on_their_step(rec) for rec in recipes]
        # Numbers are issued here, at generation, and never reissued.
        self.set_pending_batch(recipes, batch_no=batch_no, discarded=discarded)
        # And so is the make-up each pre-mix was generated from: the round
        # is made from what the pre-mixes say today, and what they said
        # today is a fact about the round.
        self._snapshot_premixes(self.pending_batch_no, makeups)
        return recipes

    def _settings_on_their_step(self, recipe):
        """One suggestion with every process setting moved onto the step its
        dial has, and held inside its own allowed values.

        `110 s / 90 s / 65 s` is the same experiment as `109.04 / 88.44 /
        65.32` and a sheet the bench can follow. A setting with no step is
        left exactly as the optimiser chose it."""
        out = dict(recipe)
        for var in self._process_settings():
            step = var.get('step')
            value = out.get(var['name'])
            if not step or value is None:
                continue
            low, high = (float(b) for b in var['bounds'])
            snapped = round(float(value) / float(step)) * float(step)
            out[var['name']] = min(max(snapped, low), high)
        return out

    def _snapped_if_it_still_fits(self, recipe):
        """One suggestion of a warm batch, moved onto the project's total —
        but only while it keeps every other limit.

        The total is enforced on the optimiser as a band (the limit is
        ±0.5 %), so the model can land at 99.5 g where the project says 100,
        and the sheets then carry an amount the caution has to apologise
        for. Projecting it onto the total is the same move the cold start
        makes — except that the cold start's candidates are projected BEFORE
        anything is checked, while these have already been chosen inside
        every limit the user wrote. Moving 0.5 g back into the amounts can
        push a limit of its own over ('Pea protein isolate + Wheat gluten at
        most 20 g' became 20.32 g, silently), so the projected row is used
        only if it still satisfies them all. When it does not, the
        optimiser's own row stands: it is inside the band, and the caution
        on the sheets says the total it was made to.
        """
        snapped = self._snap_to_total(recipe, self.formulation_total)
        if snapped is None or not self._check_constraints(snapped):
            return recipe
        return snapped

    def _ask_seed(self):
        """The seed both regimes draw from. It is the next formulation number,
        NOT the length of the history: numbers are issued at generation and
        never reissued, so it advances on every generate — including one whose
        formulations were discarded without a result. Seeding on the history
        length made `Generate a different batch` hand back the batch it had
        just discarded, byte for byte, in both the cold and the warm regime.
        The same project in the same state still generates the same
        formulations twice: the number has not moved."""
        return int(self.next_formulation_no)

    def _sobol_seed(self):
        """The scramble this project's space-filling design is drawn from.
        Fixed once per project, and stored: a seed derived from anything that
        moves would give the project a different sequence every time it is
        asked for one.

        A file written before the seed was stored has none, so it is derived
        from the project's own name — deterministic, and the same on every
        machine that opens the file."""
        seed = getattr(self, 'sobol_seed', None)
        if seed is None:
            digest = hashlib.sha256(str(self.project_name).encode('utf-8'))
            seed = int(digest.hexdigest()[:8], 16)
            self.sobol_seed = seed
        return int(seed)

    def _ask_cold_start(self, n_suggestions, bounds_tensor, dim):
        """The space-filling opening: the next points of ONE Sobol sequence.

        Not a fresh sequence per call. A scrambled Sobol design is only
        space-filling as a whole, and reseeding it on every generate made
        five formulations asked for as 3 then 2 five points from two
        unrelated scrambles — clustered exactly where the caption promised
        they would not be. The project draws one sequence and fast-forwards
        past the points it has already issued, so 3 + 2 lands on the same
        five points as 5 in one go, and a regenerate still differs because
        the formulation numbers have moved on."""
        # A formulation the project already has is never handed out again:
        # a Round can pass over points its limits reject, so the next
        # Round's slice can start inside points already issued, and a
        # regenerate's slice inside the batch it replaced. Those points, and
        # a second copy of one inside this Round, are passed over; where none
        # would repeat, every Round is exactly what it was.
        issued = self._issued_matrix()
        repeats = []
        for size in self.COLD_START_POOLS:
            candidates = self._cold_start_pool(size, bounds_tensor, dim)
            repeats = []      # feasible but already had, in sequence order
            chosen = []       # this Round's picks, as issued

            # Optional screening model
            if self.screening_model is not None:
                scored = []
                for rec in candidates:
                    if self._check_constraints(rec):
                        vector = self._as_issued(rec)
                        if self._repeats(vector, issued):
                            repeats.append(rec)
                            continue
                        try:
                            if hasattr(self.screening_model, 'predict'):
                                score = self.screening_model.predict([list(rec.values())])[0]
                            else:
                                score = self.screening_model(rec)
                            scored.append((score, rec, vector))
                        except Exception:
                            pass
                scored.sort(key=lambda x: x[0], reverse=True)
                results = []
                for _, rec, vector in scored:
                    if self._repeats(vector, chosen):
                        repeats.append(rec)
                        continue
                    results.append(rec)
                    chosen.append(vector)
                    if len(results) >= n_suggestions:
                        break
            else:
                # Standard: pick first feasible candidates
                results = []
                for candidate in candidates:
                    if not self._check_constraints(candidate):
                        continue
                    vector = self._as_issued(candidate)
                    if self._repeats(vector, issued) or self._repeats(vector, chosen):
                        repeats.append(candidate)
                        continue
                    results.append(candidate)
                    chosen.append(vector)
                    if len(results) >= n_suggestions:
                        break

            if len(results) >= n_suggestions:
                return results

        # A wider pool did not fill the batch with new points. With results
        # already in, the model can be asked instead — it is handed the same
        # limits as inequalities and solves them rather than sampling for
        # them — and its picks are brought onto the total as the warm
        # regime's are.
        if self.complete_count():
            try:
                picked = self._ask_optimize(n_suggestions, bounds_tensor, dim)
            except Exception:
                picked = []
            if picked:
                if self.has_formulation_total():
                    picked = [self._snapped_if_it_still_fits(rec) for rec in picked]
                return picked
        # Nothing new is left (a grid of dial steps can run out of cells):
        # the widest pool's feasible repeats fill the Round, in sequence
        # order — first those not already in this Round, then the rest — as
        # they did before repeats were passed over.
        if len(results) + len(repeats) >= n_suggestions:
            return results + self._fill_from_repeats(
                repeats, chosen, n_suggestions - len(results))
        # The limits are too thin for any pool to land in often enough (a
        # limit whose two ends sit a hair apart leaves a slab the pool all
        # but misses): sample inside them instead (stable
        # e2752b7). Only here, where the Round would otherwise come back
        # short or be refused, so a Round the pool fills is untouched.
        results = results + self._sample_feasible(
            n_suggestions - len(results), bounds_tensor, dim, chosen=chosen)
        if results:
            return results

        if self.has_formulation_total():
            # The total is one number the user typed, and it is what nothing
            # could satisfy: the refusal names it rather than talking about
            # limits the user never wrote.
            fixed_sum = self.fixed_ingredient_total()
            if fixed_sum is not None:
                # Every ingredient is fixed, so there is nothing to widen
                # and nothing to move: two numbers is the whole answer.
                raise ValueError(wording.fixed_amounts_do_not_add_up(
                    self.batch_total_text(fixed_sum),
                    self.batch_total_text(self.formulation_total)))
            held = self._fill_range()
            if held is not None and self._fill_range_binds():
                # The Fill to total row's own range is a limit the reader
                # may not know is in play: it is said by name. Only while
                # it can bind: a range the other rows always keep is not
                # what nothing met, and the limits are blamed below.
                raise ValueError(wording.no_formulation_with_fill_range(
                    self.batch_total_text(self.formulation_total), held[0],
                    self._fill_range_text()))
            # A total the allowed amounts do add up to: it is the limits
            # that nothing met, and the sentence says so rather than
            # blaming the size.
            lowest, highest = self.total_reach()
            total = float(self.formulation_total)
            if lowest - limit_slack(lowest) <= total <= highest + limit_slack(highest):
                raise ValueError(wording.no_formulation_meets_limits(
                    self.batch_total_text(self.formulation_total)))
            raise ValueError(wording.no_formulation_reaches_total(
                self.batch_total_text(self.formulation_total)))
        # One sentence for a failed Generate, whichever path failed: the
        # screen used to show this one or wording.GENERATE_FAILED depending
        # on which internal step gave up, in two registers.
        raise ValueError(wording.GENERATE_FAILED)

    # How many points the feasible sampler draws for each one it is asked
    # for: some can fail the projection onto the total or match a
    # formulation the project already has.
    FEASIBLE_SAMPLE_DRAWS = 4

    def _sample_feasible(self, n, bounds_tensor, dim, chosen=None):
        """Up to `n` new formulations drawn from inside the limits themselves
        (stable e2752b7): a hit-and-run chain over the [0, 1] search frame,
        held by the same inequalities the model is (_get_botorch_constraints)
        and with every fixed row pinned where _get_fixed_features puts it.

        Each point is decoded as a pool point is, brought onto the total
        when there is one (_snapped_if_it_still_fits), and kept only if it
        passes _check_constraints and matches neither a formulation the
        project already has, nor `chosen` (this Round's picks, encoded), nor
        a point kept before it.

        Seeded on _ask_seed, so a regenerate draws a different chain, and run
        inside its own torch random state, so nothing drawn after it moves.
        Any failure is an empty list: the caller's refusal still stands."""
        if n <= 0:
            return []
        try:
            inequalities = self._get_botorch_constraints() or None
            # Every fixed row pinned, and a Fill to total row whose Lowest
            # is its Highest held there (_get_botorch_equalities): an
            # equality left out leaves the chain no point that meets it.
            equalities = [
                (torch.tensor([col], dtype=torch.long),
                 torch.tensor([1.0], dtype=torch.double), float(z))
                for col, z in self._get_fixed_features().items()]
            equalities = (equalities + self._get_botorch_equalities()) or None
            with torch.random.fork_rng():
                points = get_polytope_samples(
                    n=self.FEASIBLE_SAMPLE_DRAWS * n,
                    bounds=torch.stack([torch.zeros(dim),
                                        torch.ones(dim)]).double(),
                    inequality_constraints=inequalities,
                    equality_constraints=equalities,
                    seed=int(self._ask_seed()), n_burnin=2000, n_thinning=64)
            issued = self._issued_matrix()
            seen = list(chosen or [])
            out = []
            for i in range(points.shape[0]):
                rec = self._decode(
                    unnormalize(points[i], bounds_tensor).numpy().flatten())
                # Chosen inside every limit already, so it is brought onto
                # the total only where that keeps them all, as the model's
                # picks are: projecting first and checking after pushed every
                # point out of a thin A + B limit.
                if self.has_formulation_total():
                    rec = self._snapped_if_it_still_fits(rec)
                if not self._check_constraints(rec):
                    continue
                vector = self._as_issued(rec)
                if self._repeats(vector, issued) or self._repeats(vector, seen):
                    continue
                out.append(rec)
                seen.append(vector)
                if len(out) >= n:
                    break
            return out
        except Exception:
            # For the log only: the screen gets the caller's refusal.
            _log.warning("_sample_feasible", exc_info=True)
            return []

    # Two amounts closer than this are the same point of the sequence: a
    # repeat is the same Sobol point decoded (and projected) the same way,
    # so it matches to the last digit; anything a person typed or the model
    # chose differs by far more.
    REPEAT_TOLERANCE = 1e-9

    def _as_generated(self, recipe, batch_no=None, formulation_no=None):
        """`recipe` back on the basis it was generated at: at the
        Formulation total (model_recipe's rule) or, without one, at the sum
        its Round was generated to (a Round re-sized with Batch size stores
        its amounts at that size)."""
        recipe = dict(recipe)
        if self.has_formulation_total():
            return self.at_model_total(recipe) if self.off_total(recipe) else recipe
        made = self._generated_totals().get(batch_no) or {}
        total = made.get(formulation_no) if isinstance(made, dict) else None
        if not total:
            return recipe
        words = {k: v for k, v in recipe.items() if isinstance(v, str)}
        scaled = self.scaled_recipe({k: v for k, v in recipe.items()
                                     if not isinstance(v, str)},
                                    scale_to=float(total))
        scaled.update(words)
        return scaled

    def _retired(self):
        """retired_suggestions, created for a session object made before it
        was stored: formulations a Round handed out that left without a
        record (a regenerate, a discarded Round), on their generated basis."""
        kept = getattr(self, 'retired_suggestions', None)
        if not isinstance(kept, list):
            kept = self.retired_suggestions = []
        return kept

    def _retire_open_round(self):
        """Keep the open Round's rows that leave without a record, so the
        cold start never hands them back (_issued_matrix)."""
        rows = self.pending_batch or []
        if not rows:
            return
        recorded = {int(n) for n in self.formulation_ids}
        recorded |= {int(s['formulation']) for s in self.skipped
                     if isinstance(s, dict) and s.get('formulation') is not None}
        kept = self._retired()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get('recipe'), dict):
                continue
            no = row.get('formulation')
            try:
                if no is not None and int(no) in recorded:
                    continue
                kept.append(self._as_generated(row['recipe'], self.pending_batch_no,
                                               None if no is None else int(no)))
            except self._UNREADABLE:
                # A row that cannot be read as numbers is not kept: dropping
                # the Round must never fail over it.
                continue

    # What a damaged or hand-edited row can raise on the way to numbers: a
    # blank or a word where an amount belongs, or a row shorter than today's
    # columns. Such a row can match nothing, so it is left out.
    _UNREADABLE = (TypeError, ValueError, IndexError, KeyError)

    def _generated_row(self, recipe, batch_no=None, formulation_no=None):
        """`recipe` on its generated basis (_as_generated), encoded; None when
        it cannot be read as numbers."""
        try:
            row = np.asarray(self._encode(self._as_generated(recipe, batch_no,
                                                             formulation_no)),
                             dtype=float)
        except self._UNREADABLE:
            return None
        return row if np.all(np.isfinite(row)) else None

    def _issued_matrix(self):
        """Every formulation the project already has, one encoded row each
        (_encode, today's columns), on the basis it was generated at: made
        (X_history), Not scored (skipped), waiting in the open Round (and an
        edited row's original suggestion), or handed out and dropped without
        a record (retired_suggestions). None when there is none. A row that
        cannot be read as numbers is left out, never allowed to stop
        Generate."""
        rows = []
        for i in range(len(self.X_history)):
            batch = self.batch_history[i] if i < len(self.batch_history) else None
            no = self.formulation_ids[i] if i < len(self.formulation_ids) else None
            try:
                recipe = self._recorded_recipe(i)
            except self._UNREADABLE:
                continue
            rows.append(self._generated_row(recipe, batch, no))
        for row in self.skipped or []:
            if isinstance(row, dict) and isinstance(row.get('recipe'), dict):
                rows.append(self._generated_row(row['recipe'], row.get(ROUND_FIELD),
                                                row.get('formulation')))
        for row in self.pending_batch or []:
            if not isinstance(row, dict):
                continue
            for recipe in (row.get('recipe', row), row.get('original_recipe')):
                if isinstance(recipe, dict):
                    rows.append(self._generated_row(recipe, self.pending_batch_no,
                                                    row.get('formulation')))
        for recipe in self._retired():
            if isinstance(recipe, dict):
                rows.append(self._generated_row(recipe))
        rows = [r for r in rows if r is not None]
        if not rows:
            return None
        width = rows[-1].shape[0]
        rows = [r for r in rows if r.shape[0] == width]
        return np.vstack(rows) if rows else None

    def _fill_from_repeats(self, repeats, chosen, k):
        """`k` of `repeats` (sequence order): first those that match neither
        this Round's picks (`chosen`) nor each other, then the rest."""
        seen = list(chosen)
        first, rest = [], []
        for rec in repeats:
            vector = self._as_issued(rec)
            if self._repeats(vector, seen):
                rest.append(rec)
            else:
                first.append(rec)
                seen.append(vector)
        return (first + rest)[:k]

    def _as_issued(self, recipe):
        """`recipe` encoded as ask() would issue it: each setting moved onto
        its dial's step first, as ask() does after the cold start picks."""
        return np.asarray(self._encode(self._settings_on_their_step(recipe)), dtype=float)

    def _repeats(self, vector, rows):
        """`vector` matches a row of `rows` (a 2-D array, or a list of
        vectors) to REPEAT_TOLERANCE in every column."""
        if rows is None or len(rows) == 0:
            return False
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != vector.shape[0]:
            return False
        return bool((np.abs(rows - vector).max(axis=1) <= self.REPEAT_TOLERANCE).any())

    def _cold_start_pool(self, size, bounds_tensor, dim):
        """`size` points of this project's ONE Sobol sequence, decoded, and —
        while the project has a total — projected onto it.

        A fresh engine each time, fast-forwarded the same way, so a larger
        pool opens with exactly the points the smaller one held: growing the
        pool can only add candidates after the ones already considered, never
        renumber them."""
        sobol = SobolEngine(dimension=dim, scramble=True,
                            seed=self._sobol_seed())
        # _ask_seed is the NEXT formulation number, so one less is how many
        # points of this sequence the project has already spent.
        already = max(0, int(self._ask_seed()) - 1)
        if already:
            sobol.fast_forward(already)
        pool_norm = sobol.draw(size).double()

        # Pin inactive variables so the Sobol design also lives in X_S.
        for col, z in self._get_fixed_features().items():
            pool_norm[:, col] = z

        candidates = [
            self._decode(unnormalize(pool_norm[i], bounds_tensor).numpy().flatten())
            for i in range(size)
        ]
        # A row whose frame is wider than its own Lowest and Highest (see
        # _search_bounds) decodes anywhere in the frame; a point outside the
        # row's own amounts is not a formulation it may be given. Only those
        # rows are read, so a project without one keeps every point.
        frame = self._search_frame()
        widened = [(var['name'], float(var['bounds'][0]), float(var['bounds'][1]))
                   for var in self.variables
                   if var['name'] in frame and var['type'] == 'continuous'
                   and frame[var['name']] != tuple(map(float, var['bounds']))
                   and not self.is_fixed(var)]
        if widened:
            slack = 1e-9
            candidates = [rec for rec in candidates
                          if all(low - slack * (1 + abs(low)) <= float(rec[name])
                                 <= high + slack * (1 + abs(high))
                                 for name, low, high in widened)]
        if not self.has_formulation_total():
            return candidates
        snapped = (self._snap_to_total(rec, self.formulation_total)
                   for rec in candidates)
        return [rec for rec in snapped if rec is not None]

    # ------------------------------------------------------------------ #
    #  0.8.0 BO views (spec 2026-09-30-bo-views §1; review B1, M2): what
    #  every model learns a recorded formulation as. One rule, shared by the
    #  suggestions and Insights; the stored amounts are never changed.
    # ------------------------------------------------------------------ #

    def off_total(self, recipe):
        """Whether `recipe`'s ingredients add up to more than
        MODEL_TOTAL_MARGIN off the Formulation total. False without a
        total (not rescaled in this wave: review B1) and for a formulation
        that adds up to nothing."""
        if not self.has_formulation_total():
            return False
        total = float(self.formulation_total)
        own = self.ingredient_total({k: v for k, v in recipe.items()
                                     if not isinstance(v, str)})
        return own > 0 and abs(own - total) > self.MODEL_TOTAL_MARGIN * total

    def _recorded_ingredient_total(self, index):
        """ingredient_total(_recorded_recipe(index)) without decoding the
        row: the ingredient columns of X_history plus the recorded formula
        rows. None when a formula row was not recorded (then the row is
        decoded after all)."""
        vector = self.X_history[index]
        recorded = (self.recipe_history[index]
                    if index < len(self.recipe_history) else {})
        total, col = 0.0, 0
        for var in self.variables:
            ingredient = var.get('category', 'ingredient') == 'ingredient'
            if self.has_formula(var):
                if ingredient:
                    value = recorded.get(var['name'])
                    if value is None:
                        return None
                    total += float(value)
                continue
            if var['type'] == 'continuous':
                if ingredient:
                    total += float(vector[col])
                col += 1
            elif var['type'] == 'categorical':
                col += len(var['options'])
        return total

    def _row_off_total(self, index):
        if not self.has_formulation_total():
            return False
        own = self._recorded_ingredient_total(index)
        if own is None:
            return self.off_total(self._recorded_recipe(index))
        total = float(self.formulation_total)
        return own > 0 and abs(own - total) > self.MODEL_TOTAL_MARGIN * total

    def model_recipe(self, index):
        """What the models learn formulation `index` as: its recorded
        amounts (_recorded_recipe, so a setting added later reads its
        absent value, review M2), brought to the Formulation total when
        they are off it (off_total). The factor comes from scaled_recipe
        (_scale_factor), never total ÷ batch size, so a formula row with a
        constant lands on the total too. A categorical row's choice is kept
        as it is. Process settings are never scaled."""
        recipe = self._recorded_recipe(index)
        if not self.off_total(recipe):
            return recipe
        return self.at_model_total(recipe)

    def at_model_total(self, recipe):
        """`recipe` brought to the Formulation total by scaled_recipe, a
        categorical row's choice kept as it is: the one rescaling model_recipe
        and insights.at_total share (T1 review M2)."""
        words = {k: v for k, v in recipe.items() if isinstance(v, str)}
        scaled = self.scaled_recipe({k: v for k, v in recipe.items()
                                     if not isinstance(v, str)},
                                    scale_to=float(self.formulation_total))
        scaled.update(words)
        return scaled

    def model_X(self, rows):
        """The encoded rows every model trains on (the one door, review
        B1): X_history's own row for a formulation on the total (so every
        project with no off-total row is bit-identical), the encoded
        model_recipe for one made off it."""
        return [self._encode(self.model_recipe(i)) if self._row_off_total(i)
                else self.X_history[i] for i in rows]

    def _ask_optimize(self, n_suggestions, bounds_tensor, dim):
        """Generate recipes using a GP + the configured acquisition (default qLogNEI)."""
        torch.manual_seed(self._ask_seed())

        waiting = set(self.waiting_rows())
        if not waiting:
            # model_X: a row made off the Formulation total is learned at
            # the total (review B1); every other row is X_history's own.
            train_X = torch.tensor(self.model_X(range(len(self.X_history))),
                                   dtype=torch.double)
            train_Y = torch.tensor(self.Y_history, dtype=torch.double).unsqueeze(-1)
        else:
            # Only formulations with all their results: a missing
            # measurement counts as zero in the score, and the model would
            # learn the formulation as a bad one. qLogNEI's baseline and
            # qLogEI's best follow from these tensors.
            keep = [i for i in range(len(self.X_history)) if i not in waiting]
            train_X = torch.tensor(self.model_X(keep), dtype=torch.double)
            train_Y = torch.tensor([self.Y_history[i] for i in keep],
                                   dtype=torch.double).unsqueeze(-1)
        train_X_norm = normalize(train_X, bounds_tensor)

        input_tf = Warp(d=dim, indices=list(range(dim))) if self.robust else None

        gp = self._build_gp(train_X_norm, train_Y, dim, input_tf)
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)

        acq_func = self._build_acqf(gp, train_X_norm, train_Y)

        # fixed_features drops the inactive columns from the optimization outright
        # (and folds them into the linear constraints), so the candidate is the true
        # argmax over the restricted domain X_S rather than a full-space argmax with
        # coordinates zeroed after the fact.
        candidate_norm = self._optimize_reproducibly(acq_func, n_suggestions, dim)

        return [
            self._decode(unnormalize(candidate_norm[i], bounds_tensor).detach().numpy().flatten())
            for i in range(n_suggestions)
        ]

    def _optimize_reproducibly(self, acq_func, q, dim):
        """optimize_acqf(sequential=True), made so that a last-bit change in
        the numbers cannot move a suggestion (0.9.0; on Windows they round
        differently, and suggestions moved by up to 17 %):

        * every restart is its own scipy problem. BoTorch otherwise sums all
          of them into one, whenever its batched fast path is off (always with
          a Formulation total, and everywhere with the locked scipy), so one
          restart's rounding moved every other's stopping point;
        * the restarts start from the best raw samples (_top_starts);
        * of restarts with near-equal values, the candidate decides
          (_pick_restart).

        One suggestion at a time, each optimised with the ones before it
        pending, exactly as BoTorch's sequential loop does."""
        options = dict(
            bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]).double(),
            q=1,
            num_restarts=ACQ_RESTARTS,
            raw_samples=ACQ_RAW_SAMPLES,
            return_best_only=False,
            inequality_constraints=self._get_botorch_constraints(),
            fixed_features=self._get_fixed_features() or None,
            options={"max_optimization_problem_aggregation_size": 1},
            ic_generator=_top_starts,
        )
        equalities = self._get_botorch_equalities()
        if equalities:
            # Only a pinned Fill to total row has one; every other project
            # is handed exactly what it always was.
            options['equality_constraints'] = equalities
        base_pending = acq_func.X_pending
        chosen = []
        for _ in range(q):
            if chosen:
                pending = torch.cat(chosen, dim=-2)
                if base_pending is not None:
                    pending = torch.cat([base_pending, pending], dim=-2)
                acq_func.set_X_pending(pending)
            candidates, values = optimize_acqf(acq_function=acq_func, **options)
            pick = _pick_restart(candidates, values)
            chosen.append(candidates[pick].detach().reshape(1, -1))
        acq_func.set_X_pending(base_pending)
        return torch.cat(chosen, dim=-2)

    def tell(self, recipe_dict, results_dict, formulation_no=None,
             batch_no=None, note=None):
        """Record a formulation's amounts and results.

        A measurement that could not be scored is left out (None or absent):
        the formulation is stored as a partial result and its overall score is
        computed from what was measured. A row with nothing measured at all is
        refused. `formulation_no` defaults to the next global number, and
        `batch_no` to the open batch's number. A number passed in explicitly
        still retires, so no later ask() can hand it out again.
        """
        if not self.objectives:
            raise ValueError(wording.ADD_A_MEASUREMENT_FIRST)
        kept = {k: v for k, v in results_dict.items() if v is not None}
        if not any(obj['name'] in kept for obj in self.objectives):
            raise ValueError(wording.ENTER_A_MEASUREMENT)

        if formulation_no is None:
            formulation_no = self._issue_formulation_no()
        else:
            self._retire_formulation_no(formulation_no)
        if batch_no is None:
            batch_no = self.pending_batch_no
        elif batch_no is NO_BATCH:
            batch_no = None          # belongs to no batch this project made
        else:
            self._retire_batch_no(batch_no)

        self.X_history.append(self._encode(recipe_dict))
        self.Y_history.append(self._compute_utility(kept, formulation_no))
        self.recipe_history.append(dict(recipe_dict))
        self.results_history.append(kept)
        self.timestamps_history.append(datetime.now(timezone.utc).isoformat())
        self.formulation_ids.append(int(formulation_no))
        self.batch_history.append(None if batch_no is None else int(batch_no))
        self.notes_history.append("" if note is None else stored_note(str(note)))
        self.result_drafts.pop(int(formulation_no), None)
        # The total the open batch's sheets were printed to belongs with the
        # batch number, not with the row: the amounts stored are as generated,
        # and only this says what the bench weighed out. It is written when a
        # result arrives, because the open batch is cleared straight after.
        if batch_no is not None and batch_no == self.pending_batch_no:
            # open_round_size, not the box's own number: a round the bench
            # never re-sized was printed to the project's default, and the
            # box's value must not be read as an answer it never gave.
            #
            # Written even when it is None. "This round was made as
            # generated" is an answer, and the only place it is kept: with
            # the key absent, a default typed on tab 1 months later was read
            # back as the size this round had been made to.
            made_to = self.open_round_size()
            self._batch_totals()[int(batch_no)] = (
                None if made_to is None else float(made_to))
        self.save()

    # ------------------------------------------------------------------ #
    #  Identity: formulation numbers, batch numbers, the open batch
    # ------------------------------------------------------------------ #

    def _drop_pending_batch(self):
        """Forget the open batch. The numbers it used retire — they are never
        reissued, so a discarded batch can never be confused with a later one.
        Its rows that leave without a record are kept as retired suggestions,
        so the cold start never hands them back."""
        self._retire_open_round()
        self.pending_batch = None
        self.result_drafts = {}
        self.pending_batch_no = None
        self.pending_batch_created = None
        self.pending_batch_discarded = []
        self.pending_batch_total = None

    def _issue_formulation_no(self):
        n = int(self.next_formulation_no)
        self.next_formulation_no = n + 1
        return n

    def _retire_formulation_no(self, no):
        """Make sure a number handed in from outside can never be issued again."""
        self.next_formulation_no = max(int(self.next_formulation_no), int(no) + 1)

    def next_batch_no(self):
        """The number the next batch will carry. It is stored and only ever
        goes up, exactly as next_formulation_no does: read off the batches
        still on file, it came back down the moment one was deleted, and the
        next batch generated then reused a number the project's own records
        had already spent."""
        return int(self.next_batch_number)

    def _issue_batch_no(self):
        n = int(self.next_batch_number)
        self.next_batch_number = n + 1
        return n

    def _retire_batch_no(self, no):
        """Make sure a batch number handed in from outside can never be
        issued again."""
        if no is None:
            return
        self.next_batch_number = max(int(self.next_batch_number), int(no) + 1)

    def _batch_rows(self, batch):
        """Read a batch in either shape without issuing numbers: the stored
        [{'formulation': n, 'recipe': {...}}, ...] or a bare list of recipes
        (which a 0.2.x file's pending_batch is)."""
        rows = []
        for k, item in enumerate(batch or []):
            if isinstance(item, dict) and 'recipe' in item and 'formulation' in item:
                row = self._batch_row(int(item['formulation']), item['recipe'], item.get('note'))
                if isinstance(item.get('original_recipe'), dict):
                    row['original_recipe'] = dict(item['original_recipe'])
                rows.append(row)
            else:
                rows.append(self._batch_row(k + 1, item, None))
        return rows

    @staticmethod
    def _batch_row(number, recipe, note=None):
        """One row of the open batch. The note is kept only when there is one:
        it is how a repeat of the best formulation says so, on the make-these
        table and in the note stored with the result."""
        row = {'formulation': int(number), 'recipe': dict(recipe)}
        if note:
            row['note'] = stored_note(str(note))
        return row

    def _number_batch(self, batch):
        """Like _batch_rows, but rows that carry no number draw one."""
        if batch is None:
            return None
        rows = []
        for item in batch:
            if isinstance(item, dict) and 'recipe' in item and 'formulation' in item:
                row = self._batch_row(int(item['formulation']), item['recipe'], item.get('note'))
                if isinstance(item.get('original_recipe'), dict):
                    row['original_recipe'] = dict(item['original_recipe'])
                rows.append(row)
            else:
                rows.append(self._batch_row(self._issue_formulation_no(),
                                            item, None))
        return rows

    def add_to_pending_batch(self, recipe, note=""):
        """Append one more formulation to the open batch (a formulation of the
        user's own) and return the global number it was given. `note` marks
        what the row is, so the extra formulation is not an unexplained row.

        With no batch open this opens one, exactly as ask() does: a
        formulation of your own can be the first in a batch, and the date it
        was opened on is what the printable sheets carry."""
        rows = list(self.pending_batch or [])
        number = self._issue_formulation_no()
        # A formulation of the reader's own names the rows they typed; a row
        # that is worked out is not one of them, and the bench still has to
        # weigh it. Filled here, at the one door such a formulation comes
        # in by, so the table, the sheets and tell() all read the same
        # amounts a generated formulation would have carried.
        rows.append(self._batch_row(number, self.fill_formulas(recipe), note))
        self.pending_batch = rows
        if self.pending_batch_no is None:
            self.pending_batch_no = self._issue_batch_no()
        self._date_pending_batch()
        self.save()
        return number

    def index_of_formulation(self, no):
        """Position of formulation `no` in the scored history, or None."""
        try:
            return [int(i) for i in self.formulation_ids].index(int(no))
        except (ValueError, TypeError):
            return None

    def record_skipped(self, formulation_no, batch_no, recipe,
                       note=wording.EN.NOT_SCORED):
        """Store a formulation that was generated but never scored. It keeps
        its number and amounts, and stays out of the scored history and the
        model. score_skipped() moves it into the scored history if a result
        turns up later."""
        self.result_drafts.pop(int(formulation_no), None)
        self.skipped.append({
            'formulation': int(formulation_no),
            ROUND_FIELD: None if batch_no is None else int(batch_no),
            'recipe': dict(recipe),
            'note': stored_note(str(note)) if note else wording.EN.NOT_SCORED,
        })
        self._retire_formulation_no(formulation_no)
        self._retire_batch_no(batch_no)
        self.save()

    def score_skipped(self, formulation_no, results_dict, note=None):
        """Score a formulation that was recorded as not scored: the bowl was
        made after all, or measured late.

        It keeps the number and the batch it was generated with — both
        retired the day the row was recorded, so tell() issues nothing — and
        its stored amounts are the ones recorded. The row leaves `skipped`
        only if tell() accepts the result: a refusal must not delete the one
        record the project holds of that formulation.
        """
        position = next((k for k, s in enumerate(self.skipped)
                         if int(s['formulation']) == int(formulation_no)), None)
        if position is None:
            raise ValueError(
                wording.formulation_is_not_not_scored(formulation_no))
        row = self.skipped.pop(position)
        try:
            self.tell(dict(row.get('recipe') or {}), results_dict,
                      formulation_no=int(row['formulation']),
                      batch_no=row.get(ROUND_FIELD),
                      note="" if note is None else str(note))
        except Exception:
            self.skipped.insert(position, row)
            raise

    def import_formulation(self, recipe_dict, results_dict,
                           note=wording.EN.IMPORTED_NOTE):
        """Record a formulation made before this project existed. It draws the
        next global number, its batch stays blank (it belongs to no batch this
        project generated), and the note says where it came from.

        NO_BATCH, not a blank patched over afterwards: tell() would otherwise
        inherit the open batch and write the total that batch is being made
        to against a formulation made before the project existed."""
        self.tell(recipe_dict, results_dict, batch_no=NO_BATCH, note=note)
        # Past work could not have been measured by this project: a
        # measurement it has no value for does not apply to it, so it is
        # scored on what it has instead of waiting for ever.
        number = int(self.formulation_ids[-1])
        blank = [obj for obj in self.objectives
                 if results_dict.get(obj['name']) is None]
        if blank:
            for obj in blank:
                obj['not_for'] = sorted(set(obj.get('not_for') or [])
                                        | {number})
            self.Y_history[-1] = self._compute_utility(
                self.results_history[-1], number)
            self.save()

    def delete_formulation(self, no):
        """Delete one formulation by its global number, scored or left out.
        Later formulations keep their numbers; the deleted number retires.
        Returns True when something was deleted."""
        index = self.index_of_formulation(no)
        if index is not None:
            self.delete_result(index)
            self._prune_round_records()
            self.save()
            return True
        before = len(self.skipped)
        self.skipped = [s for s in self.skipped
                        if int(s['formulation']) != int(no)]
        if len(self.skipped) != before:
            self._prune_round_records()
            self.save()
            return True
        return False

    def delete_formulations(self, numbers):
        """Delete several formulations by number, scored or not, in one
        save. Returns how many went.

        The scored rows go highest position first: every list here is
        parallel, so deleting position 1 before position 3 would shift the
        row out from under the second delete and take a formulation nobody
        picked."""
        wanted = {int(n) for n in numbers}
        positions = sorted(
            (i for i in (self.index_of_formulation(n) for n in wanted)
             if i is not None), reverse=True)
        gone = 0
        for index in positions:
            self._drop_result(index)
            gone += 1
        before = len(self.skipped)
        self.skipped = [s for s in self.skipped
                        if int(s['formulation']) not in wanted]
        gone += before - len(self.skipped)
        if gone:
            self._prune_round_records()
            self.save()
        return gone

    def _prune_round_records(self):
        """Forget what was kept against a round that has no rows left: the
        size it was made to, and the lot numbers it was weighed from. A
        round number is never reissued, so either one left behind could only
        ever be read against a round nobody can see any more — and the Lots
        sheet went on printing 'Round 1 · Water · L-1' for a round undo had
        taken away."""
        totals = self._batch_totals()
        lots = getattr(self, 'lots', None)
        if not isinstance(lots, dict):
            lots = self.lots = {}
        if (not totals and not lots and not self._generated_totals()
                and not self.generation_records()):
            return
        live = {int(b) for b in self.batch_history if b is not None}
        live |= {int(s[ROUND_FIELD]) for s in self.skipped
                 if s.get(ROUND_FIELD) is not None}
        if self.pending_batch_no is not None:
            live.add(int(self.pending_batch_no))
        for no in [n for n in totals if n not in live]:
            del totals[no]
        for no in [n for n in lots if int(n) not in live]:
            del lots[no]
        for records in (self._generated_totals(), self.generation_records()):
            for no in [n for n in records if int(n) not in live]:
                del records[no]

    def last_batch_no(self):
        """The highest batch number in the recorded history. Left-out
        formulations count: a batch nobody managed to make is still the last
        batch, and undo has to be able to reach it."""
        seen = [int(b) for b in self.batch_history if b is not None]
        seen += [int(s[ROUND_FIELD]) for s in self.skipped
                 if s.get(ROUND_FIELD) is not None]
        return max(seen) if seen else None

    def undo_last_batch(self):
        """Remove the most recently recorded batch: its scored rows and its
        left-out formulations. Returns (batch number, rows removed), or None
        when no batch is numbered. next_formulation_no is NOT wound back, so
        the numbers retire rather than coming back on the next batch.

        Refused while a batch is open: taking that batch down as a side effect
        would retire numbers the user never asked to discard."""
        if self.pending_batch is not None:
            raise ValueError(wording.batch_open_record_first_caption())
        last = self.last_batch_no()
        if last is None:
            return None
        keep = [i for i, b in enumerate(self.batch_history) if b != last]
        removed = len(self.batch_history) - len(keep)
        self.X_history = [self.X_history[i] for i in keep]
        self.Y_history = [self.Y_history[i] for i in keep]
        self.recipe_history = [self.recipe_history[i] for i in keep]
        self.results_history = [self.results_history[i] for i in keep]
        self.timestamps_history = [self.timestamps_history[i] for i in keep]
        self.formulation_ids = [self.formulation_ids[i] for i in keep]
        self.notes_history = [self.notes_history[i] for i in keep]
        self.batch_history = [self.batch_history[i] for i in keep]
        removed += sum(1 for s in self.skipped if s.get(ROUND_FIELD) == last)
        self.skipped = [s for s in self.skipped if s.get(ROUND_FIELD) != last]
        self._prune_round_records()
        self.save()
        return last, removed

    def _backfill_identity(self):
        """Give a 0.2.x project the identity it never had: its rows are
        numbered 1..n in the order they were recorded, their batch is blank,
        and the counter starts after the highest number in use."""
        n = len(self.X_history)
        while len(self.formulation_ids) < n:
            highest = max([int(i) for i in self.formulation_ids] or [0])
            self.formulation_ids.append(highest + 1)
        del self.formulation_ids[n:]
        while len(self.batch_history) < n:
            self.batch_history.append(None)
        del self.batch_history[n:]
        while len(self.notes_history) < n:
            self.notes_history.append("")
        del self.notes_history[n:]
        used = [int(i) for i in self.formulation_ids]
        used += [int(s['formulation']) for s in self.skipped
                 if s.get('formulation') is not None]
        used += [int(r['formulation']) for r in (self.pending_batch or [])
                 if isinstance(r, dict) and 'formulation' in r]
        highest = max(used) if used else 0
        self.next_formulation_no = max(int(self.next_formulation_no or 1), highest + 1)
        # The batch counter, the same way: a file from before it was stored
        # carries no number, so it starts one past the highest batch in it.
        batches = [int(b) for b in self.batch_history if b is not None]
        batches += [int(s[ROUND_FIELD]) for s in self.skipped
                    if s.get(ROUND_FIELD) is not None]
        if self.pending_batch_no is not None:
            batches.append(int(self.pending_batch_no))
        highest_batch = max(batches) if batches else 0
        self.next_batch_number = max(int(getattr(self, 'next_batch_number', 1)
                                         or 1), highest_batch + 1)
        # A file written before a batch could carry a total has none, and
        # none is exactly right: those batches were made as generated.
        self.pending_batch_total = getattr(self, 'pending_batch_total', None)
        self._batch_totals()
        # A file written before this was stored has no field at all; blank is
        # exactly right — nothing was ever said about where the targets
        # came from.
        self.targets_source = getattr(self, 'targets_source', "") or ""
        # And how it is made: a file written before the box existed says
        # nothing about the method, which is exactly blank.
        self.method = getattr(self, 'method', "") or ""
        if not isinstance(getattr(self, 'recorded_fields', None), dict):
            self._backfill_recorded_fields()
        # The same for the total every suggested formulation is built to: a
        # file from before it existed asked nothing of the sum, and the limit
        # it would have written is not there either.
        self.formulation_total = getattr(self, 'formulation_total', None)

    def _migrate_not_for(self):
        """A file written before 0.8.0 has no `not_for`, so it is worked out
        from the first recorded formulation (recording order) that has a
        value for the measurement: the rows without one recorded BEFORE it
        are taken as recorded before the measurement was added, and are
        scored on what they have. A blank after it is a result still to
        come, and waits — Move to Not scored (set_aside_formulation) sets
        aside one that never will. With
        no value anywhere, every recorded row is exempt. A present list is
        kept, as whole numbers, sorted."""
        for obj in self.objectives:
            if 'not_for' in obj:
                obj['not_for'] = sorted({int(n) for n in obj['not_for'] or []})
                continue
            rows = list(zip(self.formulation_ids, self.results_history))
            first = next((k for k, (_, results) in enumerate(rows)
                          if results.get(obj['name']) is not None), len(rows))
            obj['not_for'] = sorted(
                int(no) for no, results in rows[:first]
                if results.get(obj['name']) is None)

    def _date_pending_batch(self):
        """Stamp the open batch with the day it was opened, once. Both ways a
        batch opens — ask() through set_pending_batch, and a formulation of
        the user's own through add_to_pending_batch — come through here, so
        the date the printable sheets carry is the same one either way, and a
        row added later never re-dates the batch it joined."""
        if self.pending_batch_created is None:
            self.pending_batch_created = datetime.now().astimezone().strftime("%Y-%m-%d")

    def _generated_totals(self):
        """batch_generated_totals, created for a session object made before
        it was stored."""
        made = getattr(self, 'batch_generated_totals', None)
        if not isinstance(made, dict):
            made = self.batch_generated_totals = {}
        return made

    def generation_records(self):
        """round_generation, created for a session object made before it
        was stored: {round: record} (review B4)."""
        records = getattr(self, 'round_generation', None)
        if not isinstance(records, dict):
            records = self.round_generation = {}
        return records

    def record_generation(self, round_no, record):
        """Keep how Round `round_no` was generated (review B4): display
        metadata, written at the Generate call site, never by ask()."""
        self.generation_records()[int(round_no)] = dict(record)
        self.save()

    def _batch_totals(self):
        """The totals by batch number, created for a session object made
        before they were stored."""
        totals = getattr(self, 'batch_totals', None)
        if not isinstance(totals, dict):
            totals = self.batch_totals = {}
        return totals

    def batch_total(self, batch_no):
        """The total batch `batch_no` was made to, or None for as generated."""
        if batch_no is None:
            return None
        return self._batch_totals().get(int(batch_no))

    def set_pending_batch_total(self, total):
        """Remember the total the open batch is being made to. Writes only on
        a change: the screen sets this on every rerun, and a save per rerun
        would bump the file's mtime and make another open window see a false
        conflict."""
        value = None if total is None else float(total)
        if value == getattr(self, 'pending_batch_total', None):
            return
        self.pending_batch_total = value
        self.save()

    def edit_pending_formulations(self, changes):
        """Validate every edit before changing any row; calculated amounts are derived.

        Original suggestions stay with the pending row and a safety copy holds
        the full pre-edit project. Recorded formulations are never edited here.
        """
        rows = [dict(row, recipe=dict(row['recipe'])) for row in self.pending_batch or []]
        recorded = set(self.formulation_ids) | {row['formulation'] for row in self.skipped}
        known = {row['formulation'] for row in rows} - recorded
        if not set(changes).issubset(known):
            raise ValueError(wording.EDIT_ONLY_PENDING)
        size = self.open_round_size()
        base = self.formulation_total
        factor = size / base if size and base else 1.0
        variables = self._by_name()
        changed = False
        for row in rows:
            updates = changes.get(row['formulation'], {})
            if not updates:
                continue
            recipe = dict(row['recipe'])
            for name, value in updates.items():
                var = variables.get(name)
                if var is None or self.has_formula(var):
                    raise ValueError(wording.edit_calculated_error(name))
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise ValueError(wording.edit_number_error(
                        row['formulation'], name))
                if not math.isfinite(value):
                    raise ValueError(wording.edit_number_error(
                        row['formulation'], name))
                caution = self.bounds_caution(name, value, factor)
                if caution:
                    raise ValueError(wording.edit_formulation_error(row['formulation'], caution))
                recipe[name] = value
            recipe = self.fill_formulas(recipe, size)
            # The Fill to total row is held inside its own range as every
            # typed row is held inside its own (bounds_caution, scaled to
            # the Round's size): an edit that pushes it out is refused in
            # the same words.
            filler = self._balance_row()
            if filler is not None and filler['name'] in recipe:
                caution = self.bounds_caution(filler['name'],
                                              recipe[filler['name']], factor)
                if caution:
                    raise ValueError(wording.edit_formulation_error(
                        row['formulation'], caution))
            below = [n for n, v in recipe.items()
                     if not math.isfinite(float(v)) or (float(v) < -1e-8 and
                     variables[n].get('category', 'ingredient') == 'ingredient')]
            if below:
                raise ValueError(wording.edit_negative_error(
                    row['formulation'], number_list(below),
                    self.unit_of(below[0])))
            if size and self.total_mismatch(row['formulation'], recipe, size):
                raise ValueError(self.total_mismatch(row['formulation'], recipe, size)
                                 + wording.EDIT_BALANCE_HELP)
            candidate = dict(row, recipe=recipe)
            broken = self._scaled_broken_limit([candidate], size, sized=True)
            if broken:
                raise ValueError(wording.edit_breaks_limit(
                    row['formulation'], broken))
            if recipe != row['recipe']:
                row.setdefault('original_recipe', dict(row['recipe']))
                row['recipe'] = recipe
                row['note'] = row.get('note') or wording.EN.EDITED_FORMULATION
                changed = True
        if changed:
            self.storage.archive(self.project_name, "pre_edit", copy=True)
            self.pending_batch = rows
            self.save()
        return changed

    def scale_round(self, batch_size):
        """Make every formulation in the open round to `batch_size`.

        The round screen's Batch size box calls this. Until 0.5.0 that box
        scaled the PICTURE — `scaled_recipe` rewrote the table and the sheets
        on the way out while the stored rows kept their own amounts — so a
        round printed at 150 g was recorded at the 50 g the model had
        proposed, and the bench's own row was not rewritten at all. Here the
        amounts move: the table, the workbook and what `tell` records are one
        set of numbers, because they are the same numbers.

        Proportional, from what the rows hold NOW, so scaling to 100 and then
        to 50 lands on 50. Process settings do not scale — a cook temperature
        is not an amount of anything — and a row that adds up to nothing has
        no factor that reaches the size, so it is left as it is.

        The round stays open and keeps its number: this is a change of size,
        not a regenerate. `pending_batch_total` (the stored name, unchanged)
        remembers the size, so a reopened window and the Results tab both
        still know what the bench weighed out. With no round open there is
        nothing to size and nothing to remember it by, so this does nothing.

        A size of nothing is not a size. None and anything at or below zero
        mean the same thing here — the round has no size of its own — and
        both leave the amounts alone. Going back to the amounts the Round
        was generated at is unscale_round's job.
        """
        if not self.pending_batch:
            return          # no round to size; nothing to remember it by
        size = None if batch_size is None else float(batch_size)
        if size is not None and size <= 0:
            size = None
        rows = self._batch_rows(self.pending_batch)
        if size is not None:
            # What each formulation added up to before the box first
            # re-sized it (review B1): metadata only, so a later wave can
            # learn a project with no Formulation total at its own size.
            # Per formulation, not per Round (T1 review M4): "Generate a
            # different batch" keeps the Round's number with new formulation
            # numbers, and an own formulation can join after a re-size.
            sums = self._generated_totals().setdefault(int(self.pending_batch_no), {})
            for row in rows:
                sums.setdefault(int(row['formulation']), self.ingredient_total(
                    {k: v for k, v in row['recipe'].items() if not isinstance(v, str)}))
            rows = [self._batch_row(row['formulation'],
                                    self.scaled_recipe(row['recipe'], size),
                                    row.get('note'))
                    for row in rows]
        self.pending_batch = rows
        self.pending_batch_total = size
        self.save()

    def unscale_round(self):
        """Take the open Round back to the amounts it was generated at, and
        to no size of its own: what clearing the Batch size box does.

        Each formulation is made to the total it added up to before the box
        first moved it (batch_generated_totals, kept per formulation by
        scale_round). The box's "?" says an empty box keeps each
        formulation's own total, and a cleared box that left the old size's
        amounts in place said one thing and did another. A row with no
        generated total kept — one added after the re-size — stays as it
        is. Does nothing for a Round the box never sized.
        """
        if (not self.pending_batch
                or getattr(self, 'pending_batch_total', None) is None):
            return
        made = self._generated_totals().get(int(self.pending_batch_no), {})
        rows = []
        for row in self._batch_rows(self.pending_batch):
            total = made.get(int(row['formulation']))
            if total:
                row = self._batch_row(row['formulation'],
                                      self.scaled_recipe(row['recipe'], total),
                                      row.get('note'))
            rows.append(row)
        self.pending_batch = rows
        self.pending_batch_total = None
        self.save()

    def set_pending_batch(self, batch_or_none, batch_no=None, discarded=None):
        """Persist (or clear) the open batch so a user who closes the window
        mid-batch finds their formulations on return. Rows without a number
        draw one. Only one batch is ever open. `discarded` records the numbers
        a regenerate retired, so the screen can say so once."""
        if batch_or_none is None:
            self._drop_pending_batch()
        else:
            rows = self._number_batch(batch_or_none)
            if batch_no is not None:
                # A regenerate keeps its own number; the counter still has to
                # know it is spent.
                self.pending_batch_no = int(batch_no)
                self._retire_batch_no(batch_no)
            elif self.pending_batch_no is None:
                self.pending_batch_no = self._issue_batch_no()
            self._date_pending_batch()
            if discarded is not None:
                self.pending_batch_discarded = [int(n) for n in discarded]
            self.pending_batch = rows
            numbers = {r['formulation'] for r in rows}
            self.result_drafts = {n: d for n, d in self.result_drafts.items()
                                  if n in numbers}
        self.save()

    def save_result_drafts(self, drafts):
        """Persist committed form fields without recording unfinished work."""
        done = set(self.formulation_ids) | {r['formulation'] for r in self.skipped}
        available = {r['formulation'] for r in self.pending_batch or []} - done
        drafts = {n: d for n, d in drafts.items() if n in available}
        # A draft's note is kept as every stored note is (stored_note).
        drafts = {n: (dict(d, note=stored_note(d['note']))
                      if isinstance(d, dict) and isinstance(d.get('note'), str) else d)
                  for n, d in drafts.items()}
        if drafts != self.result_drafts:
            self.result_drafts = drafts
            self.save()

    # ------------------------------------------------------------------ #
    #  Adaptivity + expert BO config (optional arms 2 & 3)
    # ------------------------------------------------------------------ #

    def _reencode_history(self):
        """Rebuild X_history from recipe_history under the current variable set.
        Call after any change to self.variables. recipe_history holds the raw
        dicts, so this stays lossless for prior experiments."""
        if self.recipe_history:
            self.X_history = [self._encode(r) for r in self.recipe_history]

    def _absent_amount(self, name):
        """How much of ingredient `name` a formulation that has no amount
        on file for it holds: its baseline (`_absent_value`) when it was
        added after results at the amount every earlier formulation used,
        and nothing otherwise. A process setting reads 0 here, as it always
        has: its baseline paths are _encode's and _recorded_recipe's."""
        for var in self.variables:
            if var['name'] == name:
                if var.get('category', 'ingredient') != 'ingredient':
                    return 0.0
                return float(var.get('_absent_value', 0.0))
        return 0.0

    # ------------------------------------------------------------------ #
    #  Non-monotone active set: a row is FIXED when Lowest equals Highest
    #
    #  Standard EGBO grows the active set monotonically (S_1 <= S_2 <= ...),
    #  which means expert false positives accumulate and never leave: the
    #  expected active-set size tends to the full ambient dimension as the
    #  number of expert rounds grows, so adaptive EGBO degenerates towards
    #  vanilla BO. Allowing the expert to prune gives the active set a bounded
    #  steady state instead.
    #
    #  Pruning is not deletion, and as of 0.5.0 it is not a flag either: the
    #  active set is read off the allowed amounts. A row whose Lowest is its
    #  Highest is one number, so there is nothing for the search to choose;
    #  everything else is in S_r. That is the same domain restriction as
    #  before, said in the two boxes the user already types into:
    #    - the variable keeps its column in the encoded history, so every past
    #      observation stays in the GP (a recorded experiment is still a valid
    #      observation of f — it is only outside the current search domain);
    #    - the acquisition function is maximized over the varying set only;
    #    - widening the range again is free, which is what a non-monotone
    #      active set needs.
    # ------------------------------------------------------------------ #

    @staticmethod
    def is_fixed(var):
        """True for a row pinned at one amount: its Lowest is its Highest.

        A categorical variable has options rather than a range and can never
        be fixed this way."""
        if var.get('type') != 'continuous':
            return False
        return float(var['bounds'][0]) == float(var['bounds'][1])

    @staticmethod
    def _write_bounds(var, low, high):
        """Set a row's Lowest and Highest, remembering the range it was
        searched over when this save fixes it.

        A row fixed after it varied keeps the range it varied over as
        `search_range`, and _search_bounds normalizes its column on that
        range — the web app's way: a deactivated variable keeps its own
        bounds for the GP and is only pinned inside them, so the
        formulations made while it varied are seen on the same scale as
        before. Moving a fixed row to another amount keeps the memory; giving
        it a range again drops it. Every write of a stored row's bounds goes
        through here."""
        low, high = float(low), float(high)
        old = var.get('bounds')
        if low == high:
            if (old is not None and var.get('type', 'continuous') == 'continuous'
                    and float(old[0]) < float(old[1])):
                var['search_range'] = [float(old[0]), float(old[1])]
        else:
            var.pop('search_range', None)
        var['bounds'] = (low, high)

    @staticmethod
    def _remembered_range(var):
        """The (low, high) a fixed row was searched over before it was fixed,
        or None: it never varied, it was fixed in a desktop version that
        kept no memory (0.5.0 to 0.9.0; a pre-0.5.0 file or a web export is
        given one by _migrate_fixed), or the value is not a usable range."""
        memory = var.get('search_range')
        if not isinstance(memory, (list, tuple)) or len(memory) != 2:
            return None
        try:
            low, high = float(memory[0]), float(memory[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            return None
        return low, high

    @staticmethod
    def has_formula(var):
        """True for a row that is worked out rather than searched: it holds
        a formula, or it is the balance of the batch size.

        Asked BEFORE is_fixed everywhere a row's part in the search is
        decided. A constant formula (an ingredient at 0.15 of the batch
        size) has a Lowest equal to its Highest and would otherwise read as
        a fixed row pinned inside the frame the search runs in. It is
        neither pinned nor searched: it has no column at all."""
        return bool(var.get('formula') or var.get('balance'))

    @staticmethod
    def _migrate_fixed(var):
        """A project written before 0.5.0 spelled a fixed row as a row marked
        inactive and pinned at `_frozen_at`. It becomes the range it was
        pinned at — Lowest and Highest both that amount — which is the same
        question asked in the two boxes the user already reads. The range it
        had before the pin is kept as its `search_range` (_write_bounds), as
        the web app keeps a deactivated row's bounds for the GP: such a file,
        or a web export with `active: False`, is learned on the scale it was
        learned on there, not on a widened frame.

        The two old keys are read here and nowhere else, ever again: a file
        still carrying them opens, and is rewritten without them the first
        time it is saved. A row this cannot migrate — a categorical has
        options rather than a range, so there is no pair of numbers to write
        the pin into — keeps what it had rather than being quietly stripped
        of it."""
        if var.get('type', 'continuous') != 'continuous':
            return
        was_held = not var.pop('active', True)
        frozen = var.pop('_frozen_at', None)
        if not was_held:
            return
        lo, hi = float(var['bounds'][0]), float(var['bounds'][1])
        if frozen is None:
            # What _frozen_value worked out for a row held without a number
            # of its own: a process setting has no 'off', so it sat at its
            # Lowest; an ingredient sat at nothing.
            frozen = (float(var['_absent_value']) if '_absent_value' in var
                      else (lo if var.get('category') == 'process'
                            else min(max(0.0, lo), hi)))
        value = float(frozen)
        # The web app kept the held row's own bounds as its scale; the
        # memory carries them, so the GP sees this project as it did there.
        FoodOptimizer._write_bounds(var, value, value)

    def varying_variables(self):
        """Variables the search may move: everything neither worked out from
        the other rows nor pinned at one amount."""
        return [v for v in self.variables
                if not self.has_formula(v) and not self.is_fixed(v)]

    def fixed_variables(self):
        """Variables pinned at one amount, still carried in the history/GP.
        A formula row is not one: it is not pinned at anything, it is worked
        out afresh for every formulation."""
        return [v for v in self.variables
                if not self.has_formula(v) and self.is_fixed(v)]

    def _var_by_name(self, name):
        for var in self.variables:
            if var['name'] == name:
                return var
        raise ValueError(wording.no_variable_named(name))

    def _fixed_value(self, var):
        """The one amount a fixed variable takes in every formulation."""
        return float(var['bounds'][0])

    def fixed_at_text(self, var):
        """'20.00 g', '175 °C' — the one amount a fixed row is at, written in
        its own unit. A cook temperature is dialled in and an ingredient is
        weighed out, and a setting written as '175 g' priced it in grams."""
        unit = self._unit_of(var)
        value = self._fixed_value(var)
        if var.get('category') == 'process':
            return fmt_setting(value, unit)
        return fmt_amount(value, unit)

    # ------------------------------------------------------------------ #
    #  0.5.0 · formula rows
    #
    #  A formula row's amount is not searched, it is worked out: the row
    #  leaves the search vector altogether and its coefficients are folded
    #  into every limit that reads it. Substitution, not an equality band —
    #  three of this file's own mechanisms say why.
    #
    #    * the opening samples space-filling points and REJECTS what does
    #      not fit (_snap_to_total's note), and rejection against an
    #      equality is hopeless. A formula is an equality;
    #    * a band lets the search land half a percent off the formula, so
    #      the row would have to be corrected afterwards, and
    #      _snapped_if_it_still_fits exists because such a correction can
    #      break another limit. A correction that cannot be declined — the
    #      formula must hold — has nowhere to fall back to;
    #    * _check_constraints would have to pass a row it knows is wrong by
    #      the width of the band.
    #
    #  Substituted, the formula holds exactly at every point the app ever
    #  produces, and the column that left carries nothing the rest of the
    #  vector did not already say, so the GP loses nothing.
    #
    #  Order everywhere: decode the rows the search moves, snap onto the
    #  batch size, fill the formulas in, then check the limits.
    # ------------------------------------------------------------------ #

    def _batch_size(self):
        """What `batch size` is worth inside a formula: the project's
        default, or nothing while it has none."""
        total = getattr(self, 'formulation_total', None)
        return 0.0 if total is None else float(total)

    def _formula_rows(self):
        """Every row that is worked out rather than searched, in project
        order."""
        return [v for v in self.variables if self.has_formula(v)]

    def _balance_row(self):
        """The one row that takes whatever is left of the batch size, or
        None. One row at a time: set_balance is what enforces that."""
        return next((v for v in self.variables if v.get('balance')), None)

    @staticmethod
    def _held_range(var):
        """(lowest, highest) a worked-out row is held to — `highest` None
        for no top.

        Every calculated row is held at or above nothing. The Fill to total
        row is also held inside its own Lowest and Highest (the web app's
        balance ingredient, kept within a min and a max): batch size − every
        other ingredient must land between them, which is a limit on the
        rows it is worked out from. A row with no range typed for it keeps
        only the floor of nothing. Every other calculated row's two numbers
        stay dormant: the calculation decides its amount."""
        if not var.get('balance'):
            return 0.0, None
        low, high = FoodOptimizer._fill_limits(var)
        return (0.0 if low is None else max(0.0, low)), high

    @staticmethod
    def _fill_limits(var):
        """(Lowest, Highest) the Fill to total row's own two cells hold,
        None for a side with no limit.

        `fill_limits` is what the grid or an ingredient file wrote, a blank
        cell as None. Without it there is no range: nothing is held that
        the reader did not type, and a file saved before 0.9.0 behaves as
        0.9.0 did. `bounds` is not read here: it is what rubbing the
        calculation out gives the row back, and what an older version
        reads."""
        limits = var.get('fill_limits')
        if not (isinstance(limits, (list, tuple)) and len(limits) == 2):
            return None, None
        return _normal_fill(*(None if b is None else float(b)
                              for b in limits))

    def _fill_range(self):
        """(name, lowest, highest) of the Fill to total row while it has a
        limit on either side, else None. `highest` is None for no top."""
        row = self._balance_row()
        if row is None:
            return None
        low, high = self._held_range(row)
        if low <= 0.0 and high is None:
            return None
        return row['name'], low, high

    def _fill_range_text(self):
        """'20–40 g', 'at least 20 g', 'at most 40 g' — the Fill to total
        row's own range as the refusals write it; "" while it has none."""
        held = self._fill_range()
        if held is None:
            return ""
        name, low, high = held
        unit = self._unit_of(self._var_by_name(name))
        return wording.fill_range_text(
            None if low <= 0.0 and high is not None else _fmt_g(low),
            None if high is None else _fmt_g(high), unit)

    def _fill_reach(self):
        """(lowest, highest) the Fill to total row comes to while every
        other row ranges over its allowed amounts, floored at nothing — the
        same two numbers its caption under the grid starts from."""
        name = self._balance_row()['name']
        low, high = self._form_reach(self._linear_form(name),
                                     self._batch_size())
        return max(low, 0.0), max(high, 0.0)

    def _fill_range_binds(self):
        """True while an end of the Fill to total row's own range lies inside
        what the other rows' allowed amounts leave it: the same ends
        _get_botorch_constraints hands the model. A range those amounts
        always keep (a 0–1002 g water the others leave at 423–730 g) is no
        limit in play, and a refusal that named it would blame a limit
        nothing ever reached."""
        held = self._fill_range()
        if held is None:
            return False
        name, low, high = held
        try:
            reach = self._form_reach(self._linear_form(name),
                                     self._batch_size())
        except (FormulaError, ValueError):
            return True
        return (low > 0.0 and reach[0] < low) or (
            high is not None and reach[1] > high)

    def _fill_range_refusal(self):
        """Why no formulation can keep the Fill to total row inside its own
        Lowest and Highest, or "" while the other rows' allowed amounts
        reach that range. Only the plain reach is asked here: a range the
        limits put out of reach is said by Generate, in the same row's
        name (_ask_cold_start)."""
        held = self._fill_range()
        if held is None or not self.has_formulation_total():
            return ""
        name, low, high = held
        try:
            reach = self._fill_reach()
        except (FormulaError, ValueError):
            return ""
        unit = self._unit_of(self._var_by_name(name))
        if reach[1] < low - limit_slack(low):
            side = wording.at_most_text(join_unit(_fmt_g(reach[1]), unit))
        elif high is not None and reach[0] > high + limit_slack(high):
            side = wording.at_least_text(join_unit(_fmt_g(reach[0]), unit))
        else:
            return ""
        return wording.fill_outside_its_range(name, self._fill_range_text(),
                                              side)

    def _formula_names(self, skip=None):
        """The names a formula on row `skip` may read: every other row of
        the project, ingredient or process setting."""
        return [v['name'] for v in self.variables if v['name'] != skip]

    def _formula_text(self, var):
        """The text a formula row's cell holds, as typed. A row given the
        balance without one reads as the balance."""
        return str(var.get('formula') or "") or "= " + wording.EN.REST_TOKEN

    def _shown_formula(self, var):
        """A formula row's cell as this run's language shows it
        (display_formula): the screens and sheets write this, never the
        stored text."""
        return display_formula(self._formula_text(var),
                               self._formula_names(var['name']))

    def _raw_form(self, var):
        """One row's formula as it was typed, before the rows it names are
        themselves written out.

        Read with `batch size` allowed whatever the project's default is
        now: the text went through parse_formula's own gate at save, and a
        default cleared afterwards must not turn every later question into
        a refusal. _batch_size answers 0 while there is none."""
        if var.get('balance'):
            return LinearForm(rest=True)
        return parse_formula(self._formula_text(var),
                             self._formula_names(var['name']), True)

    def _formula_order(self):
        """The formula rows in the order they can be worked out: every row
        after the rows it reads.

        Raises FormulaError naming the loop — joined by arrows, the chain
        the reader has to break — when a formula leads back to itself. The
        balance reads every other ingredient, so it is in the graph like
        any other row: a formula that names the balance row, and a balance
        row that must wait for it, is the same loop."""
        forms = {v['name']: self._raw_form(v) for v in self._formula_rows()}
        ingredients = [v['name'] for v in self.variables
                       if v.get('category', 'ingredient') == 'ingredient']
        order, done, open_rows, chain = [], set(), set(), []

        def reads(name):
            form = forms[name]
            named = ([n for n in ingredients if n != name] if form.rest
                     else form.names())
            return [n for n in named if n in forms]

        def visit(name):
            open_rows.add(name)
            chain.append(name)
            for other in reads(name):
                if other in open_rows:
                    loop = chain[chain.index(other):] + [other]
                    raise FormulaError(wording.formula_loop(" → ".join(loop)))
                if other not in done:
                    visit(other)
            chain.pop()
            open_rows.discard(name)
            done.add(name)
            order.append(name)

        for var in self._formula_rows():
            if var['name'] not in done:
                visit(var['name'])
        return order

    def _resolved_forms(self):
        """{name: LinearForm} for every formula row, each written out over
        the rows the search actually moves.

        One pass in _formula_order, so a formula that reads another formula
        reads the finished answer. Kept against the variable list it was
        worked out from: the forms are asked for once per candidate and
        once per limit, and re-reading every cell each time made the
        opening's own pool the slowest thing in the app."""
        rows = self._formula_rows()
        if not rows:
            return {}
        key = tuple((v['name'], str(v.get('formula') or ""),
                     bool(v.get('balance')),
                     v.get('category', 'ingredient'))
                    for v in self.variables)
        cached = getattr(self, '_forms_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        done = {}
        for name in self._formula_order():
            raw = self._raw_form(self._var_by_name(name))
            if raw.rest:
                form = LinearForm(batch=1.0)
                for var in self.variables:
                    if var.get('category', 'ingredient') != 'ingredient':
                        continue
                    if var['name'] == name:
                        continue
                    form = form - done.get(
                        var['name'], LinearForm(terms={var['name']: 1.0}))
            else:
                form = LinearForm(raw.const, raw.batch)
                for term, coeff in raw.terms.items():
                    form = form + done.get(
                        term, LinearForm(terms={term: 1.0})).scaled(coeff)
            done[name] = form
        self._forms_cache = (key, done)
        return done

    def _linear_form(self, name):
        """What this row's amount is, written over the rows the search
        moves: {name: 1} for a row typed by hand, the formula itself for a
        formula row, and the batch size less every other ingredient for the
        balance."""
        var = self._var_by_name(name)
        if not self.has_formula(var):
            return LinearForm(terms={name: 1.0})
        return self._resolved_forms()[name]

    def _form_value(self, form, recipe, batch=None):
        """One linear form, worked out over the amounts of one formulation.
        `batch` is what `batch size` reads, for the one caller that is
        writing a formulation for a size other than the project's."""
        size = self._batch_size() if batch is None else float(batch)
        value = form.const + form.batch * size
        for name, coeff in form.terms.items():
            # A row this formulation never had reads as its baseline: the
            # rest row of a formulation made before Sorbate was added is
            # what is left after the 0.8 g it really held.
            value += coeff * (_amount(recipe[name]) if name in recipe
                              else self._absent_amount(name))
        return value

    def fill_formulas(self, recipe, batch=None):
        """`recipe` with every formula row written in.

        The rows are written in _formula_order, each from the rows it
        names, with the project's default batch size standing in for
        `batch size` — or `batch`, when a round is being written for a size
        of its own. The one door: every formulation the app hands out —
        decoded, snapped, or scaled — comes through here, so no screen and
        no sheet ever shows a formula row that does not hold."""
        forms = self._resolved_forms()
        if not forms:
            return recipe
        filled = dict(recipe)
        for name, form in forms.items():
            filled[name] = self._form_value(form, filled, batch)
        return filled

    def worked_out_captions(self):
        """One line per worked-out row, in project order — what the rule
        comes to, in numbers.

        Every rule shows its consequence: a formula is arithmetic the reader
        cannot do in their head over eight rows, so the line says what the
        other rows' allowed amounts leave this one, read against the default
        batch size. Empty for a project with no formula, which is what keeps
        the space under the grid blank until there is something to say.

        A row whose formula cannot be read gets no line rather than taking
        the screen down with it. validate_state refuses such a copy at the
        door, but this is drawn ABOVE the Save button, so a project that
        reached the grid by any other route has to leave the reader a way
        to edit their way out.

        The low end is what the app will ALLOW, not what the arithmetic
        reaches: no amount is weighed out below nothing, and the model and
        _check_constraints both hold a worked-out row at or above 0. The
        line said "between -5.00 and 55.00 g" where the app would never
        suggest one of those numbers, and a negative gram is not a
        consequence anybody can act on.

        The Fill to total row is held inside its own Lowest and Highest
        (_held_range), so its line is read inside them.

        And where the rule takes any other row past the Lowest and Highest
        it was given, the line says so. Those two are dormant on such a row
        — the rule decides the amount — but a rule that put Salt at 16 g
        over its own 3 g cap landed with nothing on screen but "Salt
        saved.", and the two numbers it overrode were replaced by a word.
        Information, not enforcement: nothing here refuses the save.
        """
        lines = []
        for var in self._formula_rows():
            name = var['name']
            if var.get('balance') and not self.has_formulation_total():
                # Nothing to fill to yet (03 M4): "between 0.00 and
                # −43.00 g" was arithmetic on a size of 0.
                lines.append(wording.rest_needs_batch_size(name))
                continue
            try:
                low, high = self._achievable_range(
                    lambda n, row=name: 1.0 if n == row else 0.0)
            except (FormulaError, ValueError):
                continue
            low = max(low, 0.0)
            floor, top = self._held_range(var)
            if floor > 0.0 or top is not None:
                # The Fill to total row's own range is enforced: the line
                # says what the row can come to inside it, or why nothing
                # can.
                refusal = self._fill_range_refusal()
                if refusal:
                    lines.append(refusal)
                    continue
                low = max(low, floor)
                high = high if top is None else min(high, top)
            unit = self._unit_of(var)
            lines.append(wording.worked_out_caption(
                name, self._shown_formula(var), wording.num(low, 2),
                join_unit(wording.num(high, 2), unit),
                self.batch_total_text(self.formulation_total),
                rest=bool(var.get('balance')),
                outside_text=self._outside_its_own_range(var, low, high)))
        return lines

    def _outside_its_own_range(self, var, low, high):
        """'0.00 to 3.00 g' when the rule takes this row outside the
        allowed amounts its own two cells still hold, else "".

        A row that never had a range of its own — one that arrived already
        worked out — has nothing to be outside of, and says nothing. Nor
        does the Fill to total row: its range is enforced (_held_range), so
        the line already reads inside it."""
        if var.get('balance'):
            return ""
        kept = tuple(float(b) for b in var['bounds'])
        if kept[0] == kept[1] == 0.0:
            return ""
        if kept[0] - 1e-9 <= low and high <= kept[1] + 1e-9:
            return ""
        unit = self._unit_of(var)
        return join_unit(wording.span_text(wording.num(kept[0], 2),
                                           wording.num(kept[1], 2)), unit)

    def _rule_names_a_setting(self, form, rows=None):
        """Why this rule cannot be saved for naming a process setting, or
        None.

        A rule may use ingredients and the batch size, and nothing else.
        The app refused a setting a rule of its own and then let a setting
        drive an ingredient's weight — grams of salt worked out from
        minutes of cooking, in two units that cannot be mixed. `rows` is
        the finished grid's names when there is one: a row this same save
        is adding has no variable yet, and a name the grid does not know is
        already refused by the parser.
        """
        by_name = self._by_name()
        for term in form.names():
            var = by_name.get(term)
            if var is None:
                continue
            if var.get('category', 'ingredient') != 'ingredient':
                return wording.rule_ingredients_only(var['name'])
        return None

    def worked_out_note(self):
        """The note the round sheets carry under the amounts, naming every
        worked-out row's own rule: 'Water is worked out: = rest. Weigh the
        amount printed.'

        The rule is on no sheet of the ROUND workbook — the Set-up sheet
        that carries the Rule column is in the All formulations download —
        so the old note told a bench holding the page that the amount came
        from a rule and gave it nowhere to see one. And the bench's real
        question is not where the number came from but whether they still
        weigh it, which the last sentence answers."""
        rows = self._formula_rows()
        if not rows:
            return ""
        return wording.worked_out_row_note(" ".join(
            wording.worked_out_row_rule(
                var['name'],
                wording.setup_sheet_formula_text(
                    self._shown_formula(var),
                    rest=bool(var.get('balance'))))
            for var in rows))

    def batch_size_consequence(self):
        """What the row written = rest comes to at the default batch size,
        or "" when there is no such row, as one line for the box that has
        just moved that number.

        Amounts written in grams do not follow the batch size; a rest row
        does. Nothing said so, and a reader who changed 100 to 250 found a
        burger that was 86 % water with no comment but a deleted limit."""
        row = self._balance_row()
        if row is None or not self.has_formulation_total():
            return ""
        name = row['name']
        try:
            self._achievable_range(lambda n: 1.0 if n == name else 0.0)
        except (FormulaError, ValueError):
            return ""
        # The rest row's own range is the grid's caption (polish round).
        return wording.rest_row_keeps_the_others(
            self.batch_total_text(self.formulation_total))

    def balance_row_name(self):
        """The name of the row written = rest, or None. The screen's own
        way of asking: a project with one has no largest batch size, and
        the floor it does have is said in that row's name."""
        row = self._balance_row()
        return None if row is None else row['name']

    def _formula_reads_refusal(self, name):
        """Why this row cannot be deleted while another row's formula reads
        it by name, or None.

        Both doors ask — an ingredient's and a process setting's — because
        a formula may read either, and a formula left naming a row the
        project no longer has refuses every later round instead of the one
        save that caused it. The balance reads whatever is left rather than
        any row by name, so it rebalances around a deletion and has nothing
        to say here. Force is no answer either: it is about amounts already
        recorded, not about a formula that would stop reading."""
        for var in self.variables:
            if (var['name'] == name or var.get('balance')
                    or not self.has_formula(var)):
                continue
            try:
                reads = self._raw_form(var).names()
            except FormulaError:
                continue
            if name in reads:
                return wording.formula_reads_this_row(name, var['name'])
        return None

    def _by_name(self):
        """{name: variable} for one pass of work. A formula's reach and its
        columns are asked for once per candidate of a 2048-point pool, and
        a scan of the variable list per term made that quadratic in the
        size of the project."""
        return {var['name']: var for var in self.variables}

    def user_names(self):
        """Every name this project's user gave something, case-folded: its
        ingredients and process settings, measurements, properties, and
        pre-mixes with their parts. A file reader never takes one of these
        for one of the app's own labels, in either language (an ingredient
        called "Nota" is not the Note row)."""
        names = [v['name'] for v in self.variables]
        names += [o['name'] for o in self.objectives]
        names += list(self.properties())
        for group, premix in (getattr(self, 'premixes', None) or {}).items():
            names.append(group)
            names += [p['name'] for p in premix.get('parts') or []]
        return {str(n).strip().casefold() for n in names if str(n).strip()}

    def _free_ingredients(self):
        """The ingredients the search really moves: neither worked out from
        the other rows nor pinned at one amount."""
        return [v for v in self.variables
                if v.get('category', 'ingredient') == 'ingredient'
                and not self.has_formula(v) and not self.is_fixed(v)]

    def _search_columns(self):
        """{name: column} for the rows the search vector holds. A formula
        row is not one of them — it left the vector — so a limit that reads
        it is written out over the rows it is worked out from instead."""
        columns, col = {}, 0
        for var in self.variables:
            if self.has_formula(var):
                continue
            if var['type'] == 'continuous':
                columns[var['name']] = col
                col += 1
            elif var['type'] == 'categorical':
                col += len(var['options'])
        return columns

    def _weighted_form(self, coeff_of):
        """Σ coeff_of(row) × that row's own form — the one place a limit
        stops naming rows and starts naming the columns the search has.
        With nothing worked out it is the limit itself, coefficient for
        coefficient, in project order."""
        form = LinearForm()
        for var in self.variables:
            if var['type'] != 'continuous':
                continue
            coeff = coeff_of(var['name'])
            if coeff == 0:
                continue
            form = form + self._linear_form(var['name']).scaled(coeff)
        return form

    def _form_reach(self, form, batch, by_name=None):
        """(lowest, highest) one linear form can come to while every row it
        names ranges over its allowed amounts. Handles negative
        coefficients."""
        by_name = self._by_name() if by_name is None else by_name
        lo = hi = form.const + form.batch * float(batch)
        for name, coeff in form.terms.items():
            if coeff == 0:
                continue
            var = by_name.get(name)
            if var is None or var['type'] != 'continuous':
                continue
            a = coeff * float(var['bounds'][0])
            b = coeff * float(var['bounds'][1])
            lo += min(a, b)
            hi += max(a, b)
        return lo, hi

    def _form_over_columns(self, form, columns, by_name=None, frame=None):
        """(columns, coefficients, offset) — one linear form as the model
        is handed it, in the [0, 1] frame the search runs in. A fixed row
        is the same number at both ends, so it moves the offset rather than
        riding in the form; so do the constant and the batch size.

        `frame` is {name: (low, high)} of that frame (_search_frame). A row
        the frame widened (added mid-run with its Lowest kept above 0) is
        decoded as low + u × (high − low) over the WIDENED span, so its
        coefficients are written over that span too. Over its own Lowest and
        Highest, "D ≥ 8" on D in 4..10 widened to 0..10 came out as D ≥ 6.67."""
        by_name = self._by_name() if by_name is None else by_name
        frame = self._search_frame() if frame is None else frame
        indices, coeffs = [], []
        offset = form.const + form.batch * self._batch_size()
        for name, coeff in form.terms.items():
            if coeff == 0:
                continue
            var = by_name.get(name)
            if var is None or var['type'] != 'continuous':
                continue
            v_min = float(var['bounds'][0])
            v_max = float(var['bounds'][1])
            if v_max != v_min and name in columns:
                f_min, f_max = frame.get(name, (v_min, v_max))
                indices.append(columns[name])
                coeffs.append(coeff * (f_max - f_min))
                offset += coeff * f_min
            else:
                offset += coeff * v_min
        return indices, coeffs, offset

    def _search_frame(self):
        """{name: (low, high)} of the frame each continuous search column
        runs in: _search_bounds, by name instead of by column."""
        spans = self._search_bounds()
        return {name: spans[col] for name, col in self._search_columns().items()}

    def _refuse_without_amounts(self):
        """A project whose recorded formulations have lost their amounts
        cannot have its history rebuilt, and changing which rows are
        searched rebuilds it. The same refusal deleting an ingredient
        gives, for the same reason."""
        if self.X_history and len(self.recipe_history) != len(self.X_history):
            raise ValueError(AMOUNTS_MISSING_DELETE_ERROR)

    def set_balance(self, name):
        """Give one row the balance of the batch size, or none (None).

        One row at a time: giving it to a second row takes it off the
        first, because two rows each taking whatever is left of the same
        number is not arithmetic anybody can do. Internal — the grid writes
        the text into a Formula cell and set_formula lands here."""
        for var in self.variables:
            wanted = name is not None and var['name'] == name
            if wanted or var.get('balance'):
                var['balance'] = wanted
            if not wanted:
                # Its own range belonged to it as the Fill to total row.
                var.pop('fill_limits', None)

    def set_formula(self, name, text):
        """Work this row's amount out from the others instead of searching
        it, from the text as typed. THE one door a formula is written
        through; the grid's Save comes through here too.

        The text is stored as typed, so the cell reads back the way it was
        written, but with its built-in words in English (canonical_formula:
        typed in Spanish, it is stored the way every project stores it).
        Refused — with nothing written — for a formula that cannot
        be read, one that leads back to itself, and one no allowed amounts
        can ever make a real amount of. Those three questions are about ONE
        row, so a grid Save has already asked them over the finished grid
        and they are held back for the length of it (`_in_grid_apply`), the
        way _check_fixed_feasible and remove_ingredient hold back theirs:
        asking again half way through refuses a save for a state nothing
        ever sees.

        What is NOT held back is what a formula costs the project as a
        whole. The open round goes the way every other set-up change sends
        it; the history is re-encoded, because the row has left the search
        vector and every recorded formulation is one column shorter; and
        the total's own limit is re-asked, because a formula folds a whole
        row's coefficients into the sum and can put the default batch size
        out of reach. What that drops comes back here, the way
        add_ingredient and remove_ingredient hand theirs back, so the
        screen says it at the Save rather than leaving Generate to refuse.
        """
        var = self._var_by_name(name)
        text = str(text).strip()
        in_grid = getattr(self, '_in_grid_apply', False)
        if not in_grid:
            self._refuse_without_amounts()
            form = parse_formula(text, [v['name'] for v in self.variables],
                                 self.has_formulation_total())
            if name in form.names():
                raise FormulaError(wording.RULE_USES_ITS_OWN_ROW)
            trouble = self._rule_names_a_setting(form)
            if trouble:
                raise FormulaError(trouble)
            # '= rest' without a default batch size is let in, as the file
            # door (_check_file_formulas) always let it in (0.8.0 e2e fixes
            # B1, review I9): a blank project could not reach one without
            # it — the size is refused until a row fills to it — and the
            # state is one the app already says what to do about
            # (worked_out_captions, best_needs_batch_size).
            rest = form.rest
        else:
            rest = formula_is_rest(text)
        before = [(v, v.get('formula'), v.get('balance'))
                  for v in self.variables]

        def put_back():
            for row, formula, balance in before:
                row['formula'] = formula
                row['balance'] = balance
                if formula is None:
                    row.pop('formula')
                if balance is None:
                    row.pop('balance')

        var['formula'] = canonical_formula(
            text, [v['name'] for v in self.variables])
        if rest:
            self.set_balance(name)
        else:
            var['balance'] = False
        if not in_grid:
            try:
                self._formula_order()  # refuses a loop, naming the chain
                # A Fill-to-total row with no size yet fills nothing; the
                # size it is given later is asked against it then.
                waits = rest and not self.has_formulation_total()
                if not waits and self._form_reach(self._linear_form(name),
                                                  self._batch_size())[1] < 0:
                    raise ValueError(wording.formula_below_zero(
                        name, self._unit_of(var)))
            except ValueError:
                put_back()
                raise
        if not rest:
            var.pop('fill_limits', None)
        return self._after_formula_written()

    def clear_formula(self, name):
        """Type this row's amounts by hand again. A no-op on a row that has
        no formula, so a rerun does not bump the file's mtime. The other
        half of the one door: rubbing a formula out moves the sum exactly
        as writing one does, and owes the same consequences."""
        var = self._var_by_name(name)
        if not self.has_formula(var):
            return []
        if not getattr(self, '_in_grid_apply', False):
            self._refuse_without_amounts()
        var['formula'] = ""
        var['balance'] = False
        var.pop('fill_limits', None)
        return self._after_formula_written()

    def _after_formula_written(self):
        """What every formula write owes the project, in one place: the
        re-encoded history, the open round, the total's own limit, and the
        file. What the total dropped comes back, for the screen to say."""
        self._reencode_history()
        removed = self._sync_formulation_total()
        self._drop_pending_batch()
        self.save()
        return removed

    def _achievable_range(self, coeff_of):
        """Range of sum_i coeff_i * x_i attainable while every variable ranges
        over its allowed amounts. Handles negative coefficients.

        A fixed variable needs no special case: its Lowest is its Highest, so
        it adds the same number at both ends. Neither does a formula row:
        _weighted_form has already written it out over the rows it is
        worked out from, so what is read off the bounds here is only ever a
        row the search really moves."""
        return self._form_reach(self._weighted_form(coeff_of),
                                self._batch_size())

    def _achievable_property(self, metric):
        """The lowest and the highest one property can be per 100 g of the
        finished formulation, with every variable free within its allowed
        amounts (a fixed one has only the one).

        An average is a ratio, so it is not read off the bounds the way a sum
        is. It is found by asking of each candidate value whether any
        formulation sits under it — Σ amount × (property − value) < 0, the
        same linear form the limit itself takes — and narrowing the answer.
        Every achievable average lies between the lowest and the highest
        property value on the shelf, which is where the search starts."""
        values = [self.property_value(v['name'], metric) for v in self.variables
                  if v.get('category', 'ingredient') == 'ingredient']
        if not values:
            return 0.0, 0.0
        low, high = min(values), max(values)
        if high - low <= 1e-12:
            return low, high

        def span(value):
            return self._achievable_range(self._property_coeff(metric, value))

        # The lowest achievable average: the smallest value some formulation
        # can sit under.
        if span(high)[0] >= 0:
            lowest = high
        else:
            under, over = high, low        # under: reachable, over: not
            for _ in range(60):
                mid = (under + over) / 2.0
                if span(mid)[0] < 0:
                    under = mid
                else:
                    over = mid
            lowest = under
        # ...and the highest: the largest value some formulation can sit over.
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

    def _property_limit_refusal(self, constr, lead=None):
        """Why this property limit cannot be met by any formulation the
        allowed amounts describe, or None while one can."""
        metric = constr['metric']
        if self.ingredients_without_property(metric):
            return None  # Incomplete limits are blocked at generation, not guessed as zero.
        per = self.per_amount_text()
        lo, hi = self._achievable_property(metric)
        if constr['min'] is not None and hi < constr['min']:
            return wording.limit_unreachable_above(metric, _per_unit_text(hi, per),
                                                   lead=lead)
        if constr['max'] is not None and lo > constr['max']:
            return wording.limit_unreachable_below(metric, _per_unit_text(lo, per),
                                                   lead=lead)
        return None

    def _quantity_limit_refusal(self, qc, lead=None):
        """The same question of one amount limit. The batch size's own limit
        answers in its own words: it is one number the user typed, not a rule
        about a list, and naming its eight ingredients helped nobody."""
        names = set(qc['ingredients'])
        lo, hi = self._achievable_range(lambda n: 1.0 if n in names else 0.0)
        broken = ((qc['min'] is not None and hi < qc['min'])
                  or (qc['max'] is not None and lo > qc['max']))
        if qc.get('source') == 'formulation_total':
            if broken:
                return wording.fixing_breaks_the_total(
                    self.batch_total_text(self.formulation_total),
                    lead=lead)
            return None
        label = " + ".join(qc['ingredients'])
        if qc['min'] is not None and hi < qc['min']:
            return wording.limit_unreachable_above(label, wording.decimal_mark(f"{hi:.4g}"),
                                                   lead=lead)
        if qc['max'] is not None and lo > qc['max']:
            return wording.limit_pinned_amounts_exceed(label, wording.decimal_mark(f"{lo:.4g}"),
                                                       lead=lead)
        return None

    @staticmethod
    def _limit_key(qc):
        """One amount limit's identity, stable across an edit so a BEFORE and
        an AFTER can be lined up limit by limit. Not its index: a save that
        deletes an ingredient prunes the list and every index after it
        shifts."""
        if qc.get('source') == 'formulation_total':
            return ('total',)
        return ('quantity', tuple(qc['ingredients']))

    def _limit_refusals(self, lead=None):
        """{key: sentence} for every limit the allowed amounts, as they
        stand, cannot meet. `lead` opens each sentence in place of "Fixing
        these" (wording.changing_rows); None keeps it.

        Per limit rather than first-one-wins, because the question every
        caller really asks is "did THIS save break something": a limit
        stranded by a narrowing last week is not this save's doing, and
        refusing for it would leave the reader with no way to edit their way
        back out."""
        refusals = {}
        for constr in self.constraints:
            message = self._property_limit_refusal(constr, lead)
            if message:
                refusals[('property', constr['metric'])] = message
        for qc in getattr(self, 'quantity_constraints', []):
            message = self._quantity_limit_refusal(qc, lead)
            if message:
                refusals[self._limit_key(qc)] = message
        return refusals

    def _broken_by_this_save(self, before, after, fixed_names=()):
        """The one sentence a save owes when it breaks a limit that was fine
        before it, or None. `fixed_names` are the rows this save pinned at
        one amount, named at the end so the reader knows which of eight rows
        the refusal is about."""
        newly = [message for key, message in after.items() if key not in before]
        if not newly:
            return None
        if not fixed_names:
            return newly[0]
        return newly[0] + " " + wording.fixed_rows_tail(
            number_list(list(fixed_names)))

    def _check_fixed_feasible(self, name, min_val, max_val, category):
        """Refuse a save that would fix `name` at one amount, or move an
        existing row's Lowest or Highest, where nothing could then be made.

        Asked before the write, with the amounts the form is proposing put in
        place for the length of the question and then taken out again: the
        refusal has to name the amounts the user just typed, and a project
        left half-written by a refusal is worse than the refusal.

        A save that FIXES a row is asked, and so is one that edits an
        existing row's allowed amounts (stable 940a0ce `set_variable_bounds`:
        a narrowing used to be let through, and the next Generate then died
        on an empty search space). Only a limit that passes BEFORE and fails
        AFTER earns the refusal: one already out of reach is not this save's
        doing, and a save blamed for it is a save with no way back.
        """
        fixing = float(min_val) == float(max_val)
        index = next((i for i, v in enumerate(self.variables)
                      if v['name'] == name), None)
        moved = index is not None and tuple(
            float(b) for b in self.variables[index]['bounds']) != (
                float(min_val), float(max_val))
        if not (fixing or moved):
            return
        # A grid Save asks this question ONCE, over the finished grid, and
        # compares the answer with the one the project already gives (see
        # _grid_feasibility_error). Asking it again per row would refuse a
        # save for a half-applied state nothing ever sees.
        if getattr(self, '_in_grid_apply', False):
            return
        before = self._limit_refusals()
        # A fixed row keeps the sentence it has always had, the row named at
        # the end; a moved one is named in the lead.
        lead = None if fixing else wording.changing_rows(name)
        added = index is None
        if added:
            # Appended, and removed again BY INDEX: two rows of a project can
            # hold equal dicts, and list.remove would take the first of them.
            index = len(self.variables)
            self.variables.append({
                'name': name, 'type': 'continuous',
                'bounds': (float(min_val), float(max_val)),
                'category': category})
            was = None
        else:
            was = self.variables[index]['bounds']
            self.variables[index]['bounds'] = (float(min_val), float(max_val))
        try:
            after = self._limit_refusals(lead)
        finally:
            if added:
                self.variables.pop(index)
            else:
                self.variables[index]['bounds'] = was
        if not fixing:
            after = _without_the_total(after)
        message = self._broken_by_this_save(before, after,
                                            [name] if fixing else [])
        if message is not None:
            raise ValueError(message)

    def _get_fixed_features(self):
        """{column: normalized_value} for the fixed columns, in the [0,1]^d frame
        that `ask` hands to optimize_acqf. Returns {} when everything varies, so
        the standard monotone behavior is byte-identical.

        The frame is _search_bounds, not the row's own Lowest and Highest: a
        fixed row's are the same number, and the frame it is placed in has
        been widened so it has a width at all."""
        fixed = {}
        spans = self._search_bounds()
        col = 0
        for var in self.variables:
            if self.has_formula(var):
                continue
            if var['type'] == 'continuous':
                if self.is_fixed(var):
                    lo, hi = spans[col]
                    span = hi - lo
                    z = 0.0 if span <= 0 else (self._fixed_value(var) - lo) / span
                    fixed[col] = float(min(max(z, 0.0), 1.0))
                col += 1
            elif var['type'] == 'categorical':
                col += len(var['options'])
        return fixed

    def _check_rename(self, name, new_name):
        """The stripped name `rename_variable` would give this row, or a
        ValueError saying why it cannot have it. Separate from the rename
        itself so a caller with other writes to make can ask first and refuse
        the whole edit, rather than renaming and then failing."""
        var = self._var_by_name(name)
        new_name = str(new_name).strip()
        if not new_name:
            raise ValueError(wording.NAME_REQUIRED_ERROR)
        if new_name == name:
            return name
        if is_reserved_name(new_name):
            raise ValueError(_reserved_name_message(new_name))
        self._name_is_free(new_name, skip=var)
        return new_name

    def rename_variable(self, name, new_name):
        """Give one ingredient or process setting a different name, keeping
        everything recorded under the old one.

        A name is a KEY here, not a label: the amounts of every formulation
        are stored against it, the open batch and every not-scored row hold
        it, an amount limit lists it, the total's own limit lists it, an
        ingredient's property values are filed under it, and a pre-mix is
        keyed by it or names it as one of its parts. Renaming rewrites all
        seven and re-encodes the history, so the project after the rename
        holds exactly what it held before, under the new name.

        The pre-mixes move in the SAME pass as the row, not after it. Left
        behind, the pre-mix was keyed to a name no row wore any more, and
        the next sync saw an orphan row plus a name with no row and built a
        second one — the blend counted twice.

        Refused for a name that is empty, reserved, or already the name of
        something else in this project — the same refusals adding one gives,
        in the same words. Nothing is written until every one of them has
        passed, and _check_rename answers the same question without writing
        anything, so a screen can refuse before it starts.
        """
        var = self._var_by_name(name)
        new_name = self._check_rename(name, new_name)
        if new_name == name:
            return

        # Read before the rename: a formula names the rows the way the
        # project spelled them when it was typed, longest name first, so a
        # rename of Cream leaves a Cream cheese in the same cell alone.
        spelled = [v['name'] for v in self.variables]
        for row in self.variables:
            if row.get('formula'):
                row['formula'] = _renamed_in_formula(
                    row['formula'], {name: new_name}, spelled)
        var['name'] = new_name
        custom_records.rename_ingredient(self, name, new_name)
        for recipe in self.recipe_history:
            if name in recipe:
                recipe[new_name] = recipe.pop(name)
        for row in (self.pending_batch or []):
            recipe = row.get('recipe', row) if isinstance(row, dict) else row
            if isinstance(recipe, dict) and name in recipe:
                recipe[new_name] = recipe.pop(name)
        for row in self.skipped:
            recipe = row.get('recipe') or {}
            if name in recipe:
                recipe[new_name] = recipe.pop(name)
        for qc in getattr(self, 'quantity_constraints', []):
            # The total's own limit is in here too: it lists every ingredient
            # by name, so it is rewritten with the rest rather than dropped
            # and rebuilt.
            qc['ingredients'] = [new_name if n == name else n
                                 for n in qc['ingredients']]
        if name in self.ingredient_properties:
            self.ingredient_properties[new_name] = \
                self.ingredient_properties.pop(name)
        self._rename_in_premixes(name, new_name)
        # The lot numbers are filed per round, per ingredient, under the
        # name as well: left alone, the Lots sheet printed a name the
        # project no longer has.
        for written in (getattr(self, 'lots', None) or {}).values():
            if isinstance(written, dict) and name in written:
                written[new_name] = written.pop(name)
        # The columns are in the same order and hold the same numbers, but
        # encoding reads the recipes by name: a history left keyed to the old
        # name would encode every amount as absent.
        self._reencode_history()
        self.save()

    def remove_ingredient(self, name, force=False):
        """Permanently delete an ingredient and drop its column from the history.

        Refuses by default if the ingredient was ever used at a nonzero amount,
        because dropping its column silently rewrites those experiments into
        recipes that were never run. Prefer fixing it (Lowest = Highest),
        which keeps the data. force=True deletes anyway and discards that
        information.
        """
        var = self._var_by_name(name)
        if var.get('category', 'ingredient') != 'ingredient':
            raise ValueError(
                wording.delete_the_process_setting_instead(name))
        # A row a pre-mix put in the list is the pre-mix's, not this
        # door's: deleting it here left the part standing in `parts`, and
        # the next save of the make-up built the row again at no amount at
        # all. The pre-mix is where a part is taken out.
        owner = self._premix_owning(name)
        if owner is not None:
            raise ValueError(wording.delete_the_premix_instead(name, owner))
        trouble = self._ingredient_delete_refusal(name, force)
        if trouble:
            raise ValueError(trouble)

        remaining = [v for v in self.variables if v['name'] != name]
        # Held back for the length of a grid Save: the finished grid was
        # asked this question as a whole, and a row half way through it is
        # not a state the project ever reaches.
        if (not getattr(self, '_in_grid_apply', False)
                and not any(not self.is_fixed(v) and not self.has_formula(v)
                            for v in remaining)):
            raise ValueError(LAST_VARYING_ROW_ERROR)

        removed = self._forget_ingredient_rows([name])
        # A deleted ingredient takes its facts with it. A row that merely
        # LEAVES the searched list — a pre-mix's part, when the pre-mix
        # goes back to being made in one bowl — keeps them, which is why
        # this line is here and not in the helper.
        self.ingredient_properties.pop(name, None)
        # The total is over every ingredient, and there is one fewer now. It
        # is handed back the way add_ingredient hands back what a unit change
        # emptied: the screen owes the same one-line notice either way.
        removed += self._sync_formulation_total()
        self._drop_pending_batch()
        self.save()
        return removed

    def _forget_ingredient_rows(self, names):
        """Take rows out of the flat list of amounts and out of everything
        that reads it — the shared tail of remove_ingredient and
        _sync_premix.

        What it does NOT touch is `ingredient_properties`: a name's facts
        belong to the name, and a part that has stopped being a row of its
        own is still a part with a protein figure. Deleting the ingredient
        outright is what forgets those, and remove_ingredient says so in
        its own line.

        Hands back the limits these rows emptied of meaning, in the shape
        prune_amount_limits uses, so the screen names them the way it
        names every other dropped limit. A limit whose EVERY row went was
        dropped here in silence, before the pruning that would have
        reported it could see it."""
        gone = {str(n) for n in names}
        if not gone:
            return []
        self.variables = [v for v in self.variables if v['name'] not in gone]
        for written in (getattr(self, 'lots', None) or {}).values():
            if isinstance(written, dict):
                for name in gone:
                    written.pop(name, None)
        for recipe in self.recipe_history:
            for name in gone:
                recipe.pop(name, None)
        kept, removed = [], []
        for qc in getattr(self, 'quantity_constraints', []):
            left = [n for n in qc['ingredients'] if n not in gone]
            if left:
                # A limit that merely lost one of its rows goes on naming
                # the rows it still has, as it always has here.
                qc['ingredients'] = left
                kept.append(qc)
            elif qc.get('source') == 'formulation_total':
                # The total's own limit is over every ingredient by
                # definition; _sync_formulation_total rewrites it, or drops
                # it in its own words.
                continue
            else:
                removed.append(dict(qc, reason='missing',
                                    missing=[n for n in qc['ingredients']
                                             if n in gone]))
        self.quantity_constraints = kept
        self._reencode_history()
        return removed

    # ------------------------------------------------------------------ #
    #  0.7.0 wave 3 · pre-mixes
    #
    #  A pre-mix is an ingredient made from its own parts. The project
    #  holds them beside the variables, not inside them:
    #
    #      self.premixes = {'Dry blend': {
    #          'mode': 'portioned' | 'weighed',
    #          'parts': [{'name', 'share', 'unit', 'vendor', 'sku'}, ...],
    #          'versions': {round number: the parts that round was made
    #                       with}}}
    #
    #  `share` is per cent OF THE PRE-MIX and the shares add up to 100,
    #  the same invariant the measurements' own column keeps. A part may
    #  belong to several pre-mixes: its facts ride on each entry, because
    #  the same water may be bought two ways, while its PROPERTIES are
    #  keyed by name in ingredient_properties and shared, because a name
    #  is one thing wherever it appears.
    #
    #  Which of those parts the model ever sees is _sync_premix's answer,
    #  and it is the only writer onto `variables` here.
    # ------------------------------------------------------------------ #

    @staticmethod
    def _stored_part(part):
        """One part as it is held in memory, from one as a copy holds it.
        The five keys are always there, whatever an older or hand-edited
        file left out, so every reader of a part reads the same shape."""
        return {'name': str(part.get('name', "") or "").strip(),
                'share': float(part.get('share', 0.0) or 0.0),
                'unit': str(part.get('unit', "") or "").strip(),
                'vendor': str(part.get('vendor', "") or "").strip(),
                'sku': str(part.get('sku', "") or "").strip()}

    @staticmethod
    def _premix_mode(mode):
        """One of the two stored words, or a refusal naming both."""
        text = str(mode or "").strip().lower()
        if text in PREMIX_MODES:
            return text
        for stored, written in PREMIX_MADE_AS.items():
            if text == written.lower():
                return stored
        # As the other language writes it (a file from the other language).
        for stored, name in ((PREMIX_PORTIONED, "PREMIX_MADE_AS_PORTIONED"),
                             (PREMIX_WEIGHED, "PREMIX_MADE_AS_WEIGHED")):
            if text in {word.lower() for word in wording.accepted(name)}:
                return stored
        # The words the column showed before this wave, so a file written
        # then still reads.
        if text in PREMIX_MADE_AS_WAS:
            return PREMIX_MADE_AS_WAS[text]
        raise ValueError(wording.MADE_AS_REQUIRED_ERROR)

    def _premix_row_names(self, made_as=None):
        """The names the pre-mixes put INTO the flat list: a portioned
        pre-mix's own row, and every part of a weighed one.

        `made_as` is {pre-mix: the way it would be made}, which is how the
        list a change WOULD produce is read without making the change: the
        questions set_premix_mode asks are all asked before it writes."""
        names = []
        for group, premix in self.premixes.items():
            mode = (made_as or {}).get(group, premix['mode'])
            if mode == PREMIX_PORTIONED:
                names.append(group)
            else:
                names += [p['name'] for p in premix['parts']]
        return names

    def _premix_controlled(self):
        """Every name the pre-mixes own — the groups and their parts.

        A name in here is never a loose ingredient: set_premix_parts
        refuses a part that already names one, and add_premix refuses a
        pre-mix that does. That is what lets _sync_premix tell a row it
        put in the list from a row the reader typed."""
        names = set()
        for group, premix in self.premixes.items():
            names.add(group)
            names.update(p['name'] for p in premix['parts'])
        return names

    def _backfill_premix_rows(self):
        """Say of every row a pre-mix currently puts in the list, and which
        has never been asked, that the pre-mix put it there.

        A project written before a row could be BOTH a part and a row of
        its own has only the one kind, so the answer for every one of them
        is the same. Called where a project arrives — a file read, a saved
        project opened — and never on the way through a change, where the
        rows on the two sides of the change are not the same list.
        """
        rows = {n.lower() for n in self._premix_row_names()}
        for var in self.variables:
            if 'premix_row' not in var and var['name'].lower() in rows:
                var['premix_row'] = True

    def _mark_adopted_rows(self, parts):
        """Say of each part that is ALREADY a row of the list, and is not
        one a pre-mix put there, that the pre-mixes do not own it."""
        rows = {n.lower() for n in self._premix_row_names()}
        by_name = {v['name'].lower(): v for v in self.variables}
        for part in parts:
            key = part['name'].lower()
            var = by_name.get(key)
            if var is not None and key not in rows and 'premix_row' not in var:
                var['premix_row'] = False

    def _premix_owns_row(self, var):
        """Whether the pre-mixes may take this row away again.

        Two rows they may: the row a pre-mix put in the list itself, and a
        pre-mix's OWN row — a portioned pre-mix IS that row, and made the
        other way it is not a row at all. What they may not take is a row
        the reader typed and a pre-mix later took as a part: the same water
        may be part of the dry blend and a row beside it, and letting go of
        the part is no reason to delete the row.
        """
        return bool(var.get('premix_row')) or var['name'] in self.premixes

    def _first_row_index(self, names):
        """Where the first of `names` sits in the list, or None. Read before
        anything is removed: the first one is by definition the earliest, so
        taking the others out cannot move it."""
        wanted = {str(n).lower() for n in names or []}
        for i, var in enumerate(self.variables):
            if var['name'].lower() in wanted:
                return i
        return None

    def _move_row_to(self, name, index):
        """Put one row back where the rows it replaced were reading."""
        if index is None:
            return
        for i, var in enumerate(self.variables):
            if var['name'] == name:
                if i != index:
                    self.variables.insert(index, self.variables.pop(i))
                return

    def _premix_part_facts(self):
        """{lower-cased name: the part entry} for every part, in project
        order, first entry winning. A part in two pre-mixes is one row
        when it is a row at all, so ONE of its entries has to be the one
        the row is built from, and the first is the answer that does not
        move when the second pre-mix is edited."""
        facts = {}
        for premix in self.premixes.values():
            for part in premix['parts']:
                facts.setdefault(part['name'].lower(), part)
        return facts

    def _sync_premix_facts(self, rows, facts):
        """Carry the vendor and the SKU off each part entry onto the row
        the pre-mix put in the list.

        The UNIT does not follow. It is arithmetic, not a label: an amount
        limit is a sum in one unit and the default batch size is written
        in one, so a part entry saved with its unit cell empty would move
        both behind the reader's back. A row's unit is set where it is
        read — the grid, or the part entry that first built the row.
        """
        for var in self.variables:
            if var.get('category', 'ingredient') != 'ingredient':
                continue
            lowered = var['name'].lower()
            if lowered not in rows:
                continue
            part = facts.get(lowered)
            if part is None:
                continue
            var['vendor'] = part.get('vendor', "") or ""
            var['sku'] = part.get('sku', "") or ""

    def _premix_variable(self, name, part=None):
        """A new ingredient row for a name a pre-mix puts in the list.

        Nothing is searched until somebody says between which amounts, so
        it arrives pinned at 0 exactly as a row typed onto the grid with
        both cells blank does. The vendor, the SKU and the unit come off
        the part entry, because those are facts about the thing in the
        sack and the reader has already typed them once."""
        var = {
            'name': name,
            'type': 'continuous',
            'bounds': (0.0, 0.0),
            'category': 'ingredient',
            # This row exists BECAUSE a pre-mix names it, so the pre-mix may
            # take it away again. A row the reader typed and a pre-mix later
            # took as a part carries no such mark and stays behind when the
            # pre-mix lets go of it.
            'premix_row': True,
            'vendor': (part or {}).get('vendor', "") or "",
            'sku': (part or {}).get('sku', "") or "",
            'formula': "",
            'balance': False,
        }
        unit = str((part or {}).get('unit', "") or "").strip()
        if unit:
            var['unit'] = unit
        return var

    def _sync_premix_limits(self):
        """Keep a weighed group's own limit naming exactly the parts it has
        now.

        A limit tagged premix_limit_source(group) is written over the
        group's PARTS — they are the rows the search moves — and named for
        the pre-mix by limit_label. The name follows the pre-mix without any
        help (limit_label reads the tag, not the ingredient list); the SUM
        the limit actually enforces has to be told the same thing, or a part
        added after the limit was written would sit outside it. A portioned
        group's limit is an ordinary limit on its own one row and needs no
        such thing — the row's name never changes."""
        for group, premix in self.premixes.items():
            if premix['mode'] != PREMIX_WEIGHED:
                continue
            source = premix_limit_source(group)
            names = [p['name'] for p in premix['parts']]
            for qc in self.quantity_constraints:
                if qc.get('source') == source:
                    qc['ingredients'] = list(names)

    def _sync_premix(self, name):
        """Write the pre-mixes onto the flat list of amounts — the ONE
        place that mapping happens.

        Portioned, the pre-mix is one continuous row with its own Lowest
        and Highest and its parts are absent from `variables`. Weighed,
        every part is an ordinary ingredient row and the pre-mix's own row
        is absent. Never both: the total of a formulation would count the
        same flour twice, once in the blend and once on its own.

        A row already in the list keeps its allowed amounts, its rule and
        its unit — how a pre-mix is MADE is not a change to what is in it
        — and a row that leaves takes its place in the search vector with
        it, so the history is re-encoded and the open round goes the way
        every other set-up change sends it.

        `name` says which pre-mix changed; every row the pre-mixes control
        is reconciled, because one part may belong to two of them and the
        answer for a shared row is only readable off the lot.

        Hands back the amount limits this change emptied of meaning, the
        way add_ingredient and remove_ingredient hand back theirs: a row
        leaving the list can take a whole limit with it, and the screen
        owes the reader that line at the Save.
        """
        wanted, seen = [], set()
        for row in self._premix_row_names():
            if row.lower() not in seen:
                seen.add(row.lower())
                wanted.append(row)
        controlled = {n.lower() for n in self._premix_controlled()}
        facts = self._premix_part_facts()
        gone = [v['name'] for v in self.variables
                if v.get('category', 'ingredient') == 'ingredient'
                and self._premix_owns_row(v)
                and v['name'].lower() in controlled - seen]
        have = {v['name'].lower() for v in self.variables}
        added = [row for row in wanted if row.lower() not in have]
        # The facts a part carries are the reader's, typed against the part
        # and printed on the sheets from the row. They are reconciled on
        # every sync, not only when a row arrives: the early return below
        # meant a vendor typed against an existing part never reached the
        # row it is printed from.
        self._sync_premix_facts(seen, facts)
        # A weighed group's own limit is named for the pre-mix, not for the
        # rows it happened to hold the day it was written — the reader
        # limited the GROUP. So its membership is reconciled here too, on
        # every sync, the same reason the facts are: a part added or taken
        # away moves the limit with it, before the early return below could
        # skip a swap that changed no ROW count at all (a reorder of the
        # same names).
        self._sync_premix_limits()
        if not gone and not added:
            return []
        # Where the rows that go are sitting now. A mode switch takes rows
        # out and puts others in, and appending them left the reading order
        # of the whole list changed under the reader's hand — the pre-mix
        # they were working on jumped to the bottom of the table.
        at = self._first_row_index(gone)
        removed = self._forget_ingredient_rows(gone) if gone else []
        for offset, row in enumerate(added):
            var = self._premix_variable(row, facts.get(row.lower()))
            if at is None:
                self.variables.append(var)
            else:
                self.variables.insert(at + offset, var)
            self.ingredient_properties.setdefault(row, {})
        if added:
            self._reencode_history()
        removed += self.prune_amount_limits()
        removed += self._sync_formulation_total()
        self._drop_pending_batch()
        return removed

    def add_premix(self, name, mode, over_row=False):
        """A new pre-mix, made one of the two ways, with no parts yet.

        `over_row` is the grid's door: the reader has said `Made as` on a
        row that is already in the list, and that row IS the pre-mix rather
        than a second thing wearing its name. It keeps its allowed amounts,
        its unit and its place in the history — which is why the row is
        written first and adopted afterwards.

        Hands back the amount limits the change emptied of meaning, as
        every other door onto the list of amounts does."""
        name = str(name).strip()
        if not name:
            raise ValueError(wording.NAME_REQUIRED_ERROR)
        if is_reserved_name(name):
            raise ValueError(_reserved_name_message(name))
        mode = self._premix_mode(mode)
        for other in self.premixes:
            if other.lower() == name.lower():
                raise ValueError(wording.name_taken_by(other, wording.A_PREMIX))
        # A name already inside another pre-mix, made a pre-mix in its own
        # right, is a pre-mix inside a pre-mix — which is the refusal the
        # parts grid gives for the same shape, in the same words. It is
        # asked HERE, before the general pass, because that pass would
        # name the clash as a part clash and the answer is the other one.
        if self.premix_of(name):
            raise ValueError(wording.PREMIX_INSIDE_PREMIX)
        self._name_is_free(name,
                           skip=self._by_name().get(name) if over_row else None)
        self.premixes[name] = {'mode': mode, 'smallest': None,
                               'parts': [], 'versions': {}}
        removed = self._sync_premix(name)
        self.save()
        return removed

    def make_premix(self, name, mode):
        """Say how a line of the ingredients grid is made, for the first
        time. Hands back the amount limits it emptied of meaning.

        A name nothing in the list wears yet is simply a new pre-mix. A row
        that is already there is ADOPTED: made in one bowl it goes on being
        the same row, with the amounts and the history it already had.
        Weighed it stops being a row at all — its parts will be the rows —
        and that is the same move `set_premix_mode` makes, asked in the same
        words and rewriting the history the same way, so it is made through
        that door rather than beside it.
        """
        mode = self._premix_mode(mode)
        if name not in self._by_name():
            return self.add_premix(name, mode)
        removed = self.add_premix(name, PREMIX_PORTIONED, over_row=True) or []
        if mode != PREMIX_PORTIONED:
            removed += self.set_premix_mode(name, mode) or []
        return removed

    def rename_premix(self, name, new_name):
        """Rename a pre-mix that is no row of the list — a pre-mix weighed
        into each formulation, whose parts are the rows.

        A portioned pre-mix is renamed through `rename_variable` with the
        row it IS; this is the other half, and it asks the same one-name-one
        -thing question before it moves anything."""
        self._premix_by_name(name)
        new_name = str(new_name).strip()
        if new_name == name:
            return
        if not new_name:
            raise ValueError(wording.NAME_REQUIRED_ERROR)
        if is_reserved_name(new_name):
            raise ValueError(_reserved_name_message(new_name))
        self._name_is_free(new_name)
        custom_records.rename_ingredient(self, name, new_name)
        self._rename_in_premixes(name, new_name)
        self.save()

    def set_premix_mode(self, name, mode):
        """Change how one pre-mix is made. The parts do not move; which of
        them the model searches does.

        Every question is asked BEFORE anything is written, over the list
        this change would leave behind: a project whose recorded amounts
        have gone cannot have its history rebuilt, and a switch that would
        leave nothing for the suggestions to move is the same refusal
        deleting the last varying row gives. A pre-mix half switched is not
        a state this project ever sits in.

        What is already recorded is REWRITTEN rather than zeroed — 10 g of
        a blend that was 70/30 is 7 g of flour and 3 g of salt — which is
        what the make-up filed under each round is for.

        Hands back the amount limits the change emptied of meaning."""
        premix = self._premix_by_name(name)
        mode = self._premix_mode(mode)
        if mode == premix['mode']:
            return []
        trouble = self._premix_mode_refusal(name, mode)
        if trouble:
            raise ValueError(trouble)
        rewritten = self._rewrite_history_for_mode(name, mode)
        # Read BEFORE the switch, off the rows the switch is about to take
        # away: a pre-mix broken into its parts, or its parts gathered back
        # into one row, must never leave a single amount at 0.00 to 0.00
        # with nothing said.
        bands = self._mode_switch_bands(name, mode)
        premix['mode'] = mode
        removed = self._sync_premix(name)
        self._write_mode_switch_bands(name, mode, bands)
        # After the sync, not before: the rows this switch took away took
        # their columns with them, and a column written first would have
        # been popped by the same move that made room for it.
        rows = self._by_name()
        for recipe, amounts in zip(self.recipe_history, rewritten):
            recipe.update({row: amount for row, amount in amounts.items()
                           if row in rows})
        if rewritten:
            self._reencode_history()
        self.save()
        return removed

    def _mode_switch_bands(self, name, mode):
        """The allowed amounts the rows on the other side of a mode switch
        should carry, worked out before anything moves.

        Portioned to weighed: the pre-mix's own band is shared out over its
        parts by their % of pre-mix — 20 to 40 g at 55 % is 11.00 to
        22.00 g — so each part arrives with the amounts the blend it came
        out of implied, not with nothing.

        Weighed to portioned: the pre-mix's row is what its parts add up
        to, Lowest to Lowest and Highest to Highest, and the make-up is the
        shares those parts' mid-points imply. A round on file has already
        written its own implied shares (_rewrite_history_for_mode); this is
        the answer for a project with no round.
        """
        premix = self._premix_by_name(name)
        parts = premix['parts']
        if not parts:
            return None
        if mode == PREMIX_WEIGHED:
            var = self._by_name().get(name)
            if var is None or self.has_formula(var):
                return None
            low, high = float(var['bounds'][0]), float(var['bounds'][1])
            shares = sum(float(p.get('share') or 0.0) for p in parts)
            if shares <= 0:
                return None
            return {'rows': {p['name']: (low * float(p.get('share') or 0.0) / shares,
                                         high * float(p.get('share') or 0.0) / shares)
                             for p in parts}}
        rows = self._by_name()
        bounds = [(p['name'], rows[p['name']]['bounds'])
                  for p in parts if p['name'] in rows]
        if not bounds:
            return None
        low = sum(float(b[0]) for _, b in bounds)
        high = sum(float(b[1]) for _, b in bounds)
        middles = {n: (float(b[0]) + float(b[1])) / 2.0 for n, b in bounds}
        total = sum(middles.values())
        shares = ({n: m * 100.0 / total for n, m in middles.items()}
                  if total > 0 else {})
        return {'row': (low, high), 'shares': shares}

    def _write_mode_switch_bands(self, name, mode, bands):
        """Put the worked-out amounts onto the rows the switch has just
        made, and — one way round — the shares onto the parts."""
        if not bands:
            return
        rows = self._by_name()
        for row, (low, high) in (bands.get('rows') or {}).items():
            var = rows.get(row)
            # Only a row with nothing said about it yet: a part that was
            # already a row of its own keeps the amounts its reader typed.
            if var is not None and tuple(var['bounds']) == (0.0, 0.0):
                self._write_bounds(var, round(float(low), 2),
                                   round(float(high), 2))
        if 'row' in bands:
            var = rows.get(name)
            if var is not None and tuple(var['bounds']) == (0.0, 0.0):
                low, high = bands['row']
                self._write_bounds(var, round(float(low), 2),
                                   round(float(high), 2))
            # Only when there is no make-up to keep. A pre-mix that was
            # portioned before still carries the shares the reader typed,
            # and Task 2 files the shares each recorded round implies; what
            # this answers is a pre-mix made weighed from the start, whose
            # % of pre-mix column has never been anything but 0.
            parts = self.premixes[name]['parts']
            if sum(float(p.get('share') or 0.0) for p in parts) <= 0:
                for part in parts:
                    if part['name'] in bands['shares']:
                        part['share'] = round(bands['shares'][part['name']], 2)

    def _premix_mode_rows_lost(self, name, mode):
        """The ingredient rows the flat list would lose if `name` were made
        `mode`. Read off the same two questions _sync_premix answers, and
        nothing is written to find out."""
        wanted = {row.lower() for row in self._premix_row_names({name: mode})}
        controlled = {n.lower() for n in self._premix_controlled()}
        return [v['name'] for v in self.variables
                if v.get('category', 'ingredient') == 'ingredient'
                and self._premix_owns_row(v)
                and v['name'].lower() in controlled - wanted]

    def _premix_mode_refusal(self, name, mode):
        """Why this pre-mix cannot be made that way, or None.

        The two questions set_premix_mode asks, asked without writing —
        the same pair remove_ingredient and remove_premix ask, for the same
        two reasons. Changing which rows are searched rebuilds the history
        out of the recorded amounts, so a project that has lost them cannot
        have it rebuilt; and a row this switch ADDS arrives pinned at one
        amount, so a switch can strip a project of everything the
        suggestions could still move. Refusing is the answer to both:
        leaving a project that cannot generate is not."""
        if self.X_history and len(self.recipe_history) != len(self.X_history):
            return AMOUNTS_MISSING_DELETE_ERROR
        lost = set(self._premix_mode_rows_lost(name, mode))
        if not any(not self.is_fixed(v) and not self.has_formula(v)
                   for v in self.variables if v['name'] not in lost):
            return LAST_VARYING_ROW_ERROR
        return None

    def premix_mode_retires_round(self, name, mode):
        """What the open round would lose if this pre-mix were made another
        way, or None when there is no round to lose or the way it is made
        is not changing.

        {'round', 'formulations', 'own'} — the three things the question a
        screen owes an open round is written from. A round holds
        formulations the bench may already have made, and some of them the
        reader typed in themselves, which nothing can generate back; a
        toast AFTER it was gone was the first they heard of it. Nothing is
        written to answer this."""
        premix = self._premix_by_name(name)
        mode = self._premix_mode(mode)
        if self.pending_batch_no is None or mode == premix['mode']:
            return None
        if self._premix_mode_refusal(name, mode):
            return None          # nothing is going to be written
        rows = self.pending_batch or []
        return {'round': int(self.pending_batch_no),
                'formulations': len(rows),
                'own': sum(1 for row in rows
                           if isinstance(row, dict) and row.get('note'))}

    def premix_consequence(self, name):
        """The one sentence the reader gets when they say how a pre-mix is
        made: what the suggestions will vary, and what that means at the
        bench. One sentence, once, at the choice.

        A weighed pre-mix with no parts yet gets nothing: the sentence is a
        list of what will vary, and there is nothing in the list."""
        premix = self._premix_by_name(name)
        if not premix['parts']:
            return ""
        if premix['mode'] == PREMIX_PORTIONED:
            return " ".join(
                [wording.premix_portioned_consequence(name)]
                + self._premix_amount_lines(name))
        parts = [p['name'] for p in premix['parts']]
        if not parts:
            return ""
        return " ".join(
            [wording.premix_weighed_consequence(number_list(parts))]
            + self._premix_amount_lines(name))

    def _premix_amount_lines(self, name):
        """What the choice did to the numbers, in numbers — or what is still
        missing. Said beside the consequence sentence, because a mode switch
        moves which rows carry an amount at all and the amounts themselves
        were left at 0.00 with nothing on screen about it."""
        premix = self.premixes[name]
        rows = self._by_name()
        if premix['mode'] == PREMIX_PORTIONED:
            var = rows.get(name)
            if var is None or self.has_formula(var):
                return []
            low, high = (float(b) for b in var['bounds'])
            unit = self.unit_of(name) or self.amount_unit
            if (low, high) == (0.0, 0.0):
                return [wording.premix_parts_need_amounts(name)]
            return [wording.premix_row_band(
                name, fmt_amount(low), fmt_amount(high, unit))]
        named, blank = [], []
        for part in premix['parts']:
            var = rows.get(part['name'])
            if var is None or self.has_formula(var):
                continue
            low, high = (float(b) for b in var['bounds'])
            if (low, high) == (0.0, 0.0):
                blank.append(part['name'])
            else:
                unit = self.unit_of(part['name']) or self.amount_unit
                named.append(f"{part['name']} " + wording.span_text(
                    fmt_amount(low), fmt_amount(high, unit)))
        lines = []
        if named:
            lines.append(wording.premix_part_bands(", ".join(named)))
        if blank:
            lines.append(wording.premix_parts_need_amounts(
                number_list(blank), many=len(blank) > 1))
        return lines

    def _rewrite_history_for_mode(self, name, mode):
        """What each recorded formulation should say about this pre-mix
        once it is made `mode` — one {row: amount} per row of the history,
        in order, for the caller to write after the rows have moved.

        Portioned becomes weighed: the amount of the pre-mix is shared out
        over its parts, by the make-up on file for the round that row
        belongs to (a row that belongs to no round reads the make-up as it
        stands). A recorded formulation is a fact about a bowl somebody
        made, and zeroing it would delete that fact.

        Weighed becomes portioned: the pre-mix's amount is the sum of that
        row's parts, and the shares those amounts imply become the make-up
        on file for that round — so the row can be read back the other way
        afterwards. The first recorded formulation of a round is the one
        that writes it: weighed, every formulation of a round has its own
        blend, and the round's make-up can only be one of them.
        """
        premix = self.premixes[name]
        versions = premix.setdefault('versions', {})
        stamped, rewritten = set(), []
        for i, recipe in enumerate(self.recipe_history):
            round_no = (self.batch_history[i]
                        if i < len(self.batch_history) else None)
            parts = self.premix_parts(name, round_no)
            if mode == PREMIX_WEIGHED:
                whole = _amount_of(recipe, name, self._absent_amount(name))
                rewritten.append(
                    {p['name']: _amount_of(recipe, p['name'],
                                           self._absent_amount(p['name']))
                     + whole * float(p['share']) / 100.0
                     for p in parts})
                continue
            weighed = {p['name']: _amount_of(recipe, p['name'],
                                             self._absent_amount(p['name']))
                       for p in parts}
            whole = sum(weighed.values())
            rewritten.append({name: whole})
            if round_no is None or whole <= 0 or int(round_no) in stamped:
                continue
            stamped.add(int(round_no))
            versions[int(round_no)] = [
                dict(self._stored_part(p),
                     share=weighed[p['name']] * 100.0 / whole)
                for p in parts]
        return rewritten

    def premix_version_of(self, name, index):
        """The make-up one recorded formulation was made from: the one on
        file for the round that row belongs to, or the make-up as it stands
        when the row belongs to no round, or that round left none.

        `index` is the row's place in the recorded history, which is what
        batch_history is keyed by."""
        history = self.batch_history
        round_no = history[index] if 0 <= index < len(history) else None
        return self.premix_parts(name, round_no)

    def _snapshot_premixes(self, round_no, parts=None):
        """File every pre-mix's make-up under the round just generated.

        Written at generation, because a make-up can move the same
        afternoon and a round is made from the one it was generated with.
        Copies, so that editing the parts tomorrow cannot reach back into
        a round that is already on the bench."""
        if round_no is None or not self.premixes:
            return
        for name, premix in self.premixes.items():
            makeups = premix['parts'] if parts is None else parts[name]
            premix.setdefault('versions', {})[int(round_no)] = [
                dict(part) for part in makeups]
        self.save()

    def set_premix_parts(self, name, parts):
        """The make-up of one pre-mix: its parts, each with what per cent
        of the pre-mix it is.

        The shares are scaled so they add up to 100, exactly as set_shares
        does for the measurements and for the same reason — the reader is
        typing into a column whose sum they can see. True comes back when
        that scaling moved what was handed in, which is what the caption
        under the grid is about. A column that adds up to nothing at all
        is left alone rather than divided by zero: a pre-mix weighed into
        each formulation is made from its parts' own amounts, so its
        shares stay empty until somebody says it is portioned.

        Nothing is written until every part passes, so a refusal leaves
        the pre-mix exactly as it was.

        What comes back is the bool, not the limits: this is the door the
        caption is written at, and the two other doors onto a pre-mix hand
        the limits back. A part change that drops one is a change of mode
        in everything but name, and _sync_premix has the answer for a
        caller that needs it.
        """
        premix = self._premix_by_name(name)
        cleaned, seen = [], set()
        controlled = {n.lower() for n in self._premix_controlled()}
        for entry in parts:
            part = self._read_premix_part(name, entry, seen, controlled)
            seen.add(part['name'].lower())
            cleaned.append(part)
        total = sum(p['share'] for p in cleaned)
        adjusted = bool(cleaned) and total > 0 and abs(total - 100.0) > 1e-9
        if adjusted:
            for part in cleaned:
                # Two decimals, as every other number on this grid: the
                # column was rewritten to 22.222222222222225 and printed
                # that way in the fold the reader was typing in.
                part['share'] = round(part['share'] * 100.0 / total, 2)
        # A row the reader typed, taken as a part now: it is the pre-mix's
        # to use and not the pre-mix's to delete. Marked BEFORE the sync,
        # which backfills the other answer for every row a pre-mix put in
        # the list itself.
        self._mark_adopted_rows(cleaned)
        premix['parts'] = cleaned
        for part in cleaned:
            self.ingredient_properties.setdefault(part['name'], {})
        self._sync_premix(name)
        self.save()
        return adjusted

    def _read_premix_part(self, group, entry, seen, controlled):
        """One typed part, checked and cleaned. Every refusal is one
        sentence naming what to change."""
        name = str(entry.get('name', "") or "").strip()
        if not name:
            raise ValueError(wording.NAME_REQUIRED_ERROR)
        # A part the pre-mix already has keeps its name, as a row of the
        # ingredients grid does; only a new name is refused.
        kept = any(p['name'] == name for p in self.premixes[group]['parts'])
        if not kept and is_reserved_name(name):
            raise ValueError(_reserved_name_message(name))
        if name.lower() == group.lower():
            raise ValueError(wording.PART_IS_ITS_OWN_PREMIX)
        if any(other.lower() == name.lower() for other in self.premixes
               if other.lower() != group.lower()):
            raise ValueError(wording.PREMIX_INSIDE_PREMIX)
        if name.lower() in seen:
            raise ValueError(wording.name_taken_by_part(name, group))
        # Weighed, a part IS a row of the list. In two weighed pre-mixes it
        # is ONE row standing for two lots of mass, and every reader of it
        # — the total, a limit, a roll-up — counts it twice. Portioned, the
        # part is no row at all, so sharing it is exactly what the entries
        # are for.
        if self.premixes[group]['mode'] == PREMIX_WEIGHED:
            for other, premix in self.premixes.items():
                if other == group or premix['mode'] != PREMIX_WEIGHED:
                    continue
                if any(p['name'].lower() == name.lower()
                       for p in premix['parts']):
                    raise ValueError(wording.part_in_two_weighed_premixes(
                        name, other, group))
        share = entry.get('share', 0.0)
        try:
            share = 0.0 if share is None or share == "" else float(share)
        except (TypeError, ValueError):
            raise ValueError(wording.PART_SHARE_ERROR)
        if share < 0 or share != share:
            raise ValueError(wording.PART_SHARE_ERROR)
        # A part heads a column of the same tables an ingredient does, so
        # it answers to the same one-name-one-thing rule. The variables
        # pass is asked only of a name no pre-mix already owns: a row this
        # machinery put in the list is the part, not a clash with it.
        self._name_is_free_of_measurements(name)
        self._name_is_free_of_properties(name)
        return {'name': name,
                'share': share,
                'unit': str(entry.get('unit', "") or "").strip(),
                'vendor': str(entry.get('vendor', "") or "").strip(),
                'sku': str(entry.get('sku', "") or "").strip()}

    def _premix_by_name(self, name):
        """One pre-mix, or the refusal that names it."""
        premix = self.premixes.get(name)
        if premix is None:
            raise ValueError(wording.premix_unknown(name))
        return premix

    def premix_of(self, name):
        """The pre-mixes `name` is a PART of, in project order.

        A list, because a part may belong to several — the same water goes
        into the dry blend and the wet one. A pre-mix's own row is not a
        part of anything and answers with an empty list."""
        lowered = str(name).strip().lower()
        return [group for group, premix in self.premixes.items()
                if any(p['name'].lower() == lowered
                       for p in premix['parts'])]

    def _rename_in_premixes(self, name, new_name):
        """Carry one rename into the pre-mixes: the key of the pre-mix
        that IS this row, and every part entry that names it, in the parts
        as they stand and in every make-up already filed under a round.

        The key is moved in place rather than popped and re-added, so the
        pre-mixes keep the order they were added in — that order is what
        the parts grid and the Set-up sheet read down."""
        renamed = {}
        for group, premix in self.premixes.items():
            for parts in [premix['parts']] + list(
                    (premix.get('versions') or {}).values()):
                for part in parts:
                    if part['name'] == name:
                        part['name'] = new_name
            renamed[new_name if group == name else group] = premix
        if list(renamed) != list(self.premixes):
            self.premixes = renamed

    def _premix_owning(self, name):
        """The pre-mix that put this row in the searched list, or None for
        a loose ingredient.

        A pre-mix's own row answers with itself — it IS the pre-mix — and
        a part answers with the first pre-mix that names it, which is the
        one whose facts built the row (_premix_part_facts). The one
        question every door that would take a row AWAY has to ask."""
        text = str(name).strip()
        for group in self.premixes:
            if group.lower() == text.lower():
                return group
        held = self.premix_of(text)
        return held[0] if held else None

    def premix_parts(self, name, round_no=None):
        """What one pre-mix is made of: its parts as they stand, or the
        make-up the round numbered `round_no` was made with when that
        round has one on file.

        Copies, not the stored entries: a caller that wants to change the
        make-up says so through set_premix_parts, which is the door the
        shares are rebalanced at."""
        premix = self._premix_by_name(name)
        parts = premix['parts']
        if round_no is not None:
            stored = (premix.get('versions') or {}).get(int(round_no))
            if stored is not None:
                parts = stored
        return [dict(part) for part in parts]

    def remove_premix(self, name, force=False):
        """Take a pre-mix out of the project, with the rows it put in the
        flat list, and hand back the amount limits that emptied of meaning.

        A row shared with another pre-mix stays: it is that pre-mix's row
        too. Every refusal is asked FIRST, over the finished list of rows
        to drop, so a pre-mix is never half removed — the same contract a
        grid Save keeps."""
        premix = self._premix_by_name(name)
        mine = ([name] if premix['mode'] == PREMIX_PORTIONED
                else [p['name'] for p in premix['parts']])
        others, kept_rows = set(), set()
        for group, other in self.premixes.items():
            if group == name:
                continue
            others.add(group)
            others.update(p['name'] for p in other['parts'])
            kept_rows.update(
                n.lower() for n in ([group]
                                    if other['mode'] == PREMIX_PORTIONED
                                    else [p['name'] for p in other['parts']]))
        by_name = self._by_name()
        # A row another pre-mix still puts in the list stays; being a PART
        # of one is not the same thing — a pre-mix made in one bowl keeps
        # its parts out of the list, so its naming this one is no reason to
        # leave a row behind with nothing to put in it.
        # ...and a row the pre-mix did not put in the list is not the
        # pre-mix's to take away: the same water may be a part of this and a
        # row of its own, and letting go of the part deletes nothing.
        rows = [row for row in mine
                if row.lower() not in kept_rows and row in by_name
                and self._premix_owns_row(by_name[row])]
        for row in rows:
            trouble = self._ingredient_delete_refusal(row, force)
            if trouble:
                raise ValueError(trouble)
        remaining = [v for v in self.variables if v['name'] not in set(rows)]
        if not any(not self.is_fixed(v) and not self.has_formula(v)
                   for v in remaining):
            raise ValueError(LAST_VARYING_ROW_ERROR)
        forgotten = [p['name'] for p in premix['parts']] + [name]
        del self.premixes[name]
        removed = self._forget_ingredient_rows(rows)
        removed += self.prune_amount_limits()
        kept = self._by_name()
        for gone in forgotten:
            if gone not in others and gone not in kept:
                self.ingredient_properties.pop(gone, None)
        removed += self._sync_formulation_total()
        self._drop_pending_batch()
        self.save()
        return removed

    # ------------------------------------------------------------------ #
    #  0.5.0 · the two editable grids
    #
    #  Tab 1 has no add form, no control row and no per-row editor: the
    #  ingredients and the measurements are typed where they are read, and
    #  one `Save changes` writes the lot. That work lives here rather than
    #  on the screen for two reasons. The difference between what is on the
    #  grid and what is in the project is arithmetic over the model's own
    #  objects; and `streamlit.testing`'s AppTest cannot click a cell, so
    #  this is the layer the behaviour can be pinned at.
    #
    #  The contract both halves keep:
    #    * every row is validated FIRST and nothing is written until they
    #      all pass, so a refusal leaves the project exactly as it was;
    #    * the fixed-feasibility question is asked ONCE, over the finished
    #      grid, and blames this save only for a limit it NEWLY breaks;
    #    * the writes go through the same paths the old form used —
    #      add_ingredient, add_process_parameter, rename_variable,
    #      remove_ingredient, set_variable_unit — so every consequence (the
    #      default batch size kept or dropped, limits pruned, the open round
    #      discarded, results kept) fires exactly once and is said once.
    # ------------------------------------------------------------------ #

    def grid_variables(self):
        """Ingredients first, then process settings, each in the order they
        were added. The grid and the Set-up sheet read the same way down."""
        return self._ingredients() + self._process_settings()

    def grid_lines(self):
        """One entry per LINE of the ingredients grid — which is not the
        same list as `grid_variables` once a pre-mix exists.

        A pre-mix is one line however it is made. Portioned it IS a row of
        the flat list and its parts are no rows at all; weighed it is not a
        row, and the rows are its parts — which are still one line here,
        the pre-mix's, because a part is typed in the fold underneath and
        putting it on both would be one thing in two places obeying two
        sets of rules. Collapsed, the grid is the project as the bench
        talks about it.

        `{'var': the variable or None, 'name': what the line is called,
        'premix': the pre-mix it IS, or None}`. A weighed pre-mix's line
        has no variable at all; that is the whole of what weighed means.
        """
        owners = {}
        for group, premix in self.premixes.items():
            if premix['mode'] == PREMIX_WEIGHED:
                for part in premix['parts']:
                    owners.setdefault(part['name'].lower(), group)
        lines, written = [], set()
        for var in self.grid_variables():
            group = owners.get(var['name'].lower())
            if group is not None:
                # The pre-mix takes the place of its FIRST part, so the
                # group sits where the reader put it rather than at the end.
                if group not in written:
                    written.add(group)
                    lines.append({'var': None, 'name': group,
                                  'premix': group})
                continue
            group = var['name'] if var['name'] in self.premixes else None
            if group is not None:
                written.add(group)
            lines.append({'var': var, 'name': var['name'], 'premix': group})
        # A weighed pre-mix with no parts yet puts nothing in the list, so
        # nothing above found it. It is still a line: it is where its own
        # fold is opened from.
        for group in self.premixes:
            if group not in written:
                lines.append({'var': None, 'name': group, 'premix': group})
        return lines

    def premix_grid_order(self):
        """The pre-mixes in the order the ingredients grid shows them,
        which is the order their folds are drawn in underneath it."""
        return [line['premix'] for line in self.grid_lines()
                if line['premix'] is not None]

    def premix_mode(self, name):
        """How one pre-mix is made, as the screen writes it."""
        return PREMIX_MADE_AS[self._premix_by_name(name)['mode']]

    def ingredient_grid_frame(self):
        """What the ingredients grid opens holding.

        The hidden `_id` column is the row's identity: it carries the name
        the row is filed under TODAY, so a name typed over it is a rename of
        that row rather than a new row beside a deleted one. A row typed on
        the empty line at the bottom comes back without one, which is what
        makes it an addition.

        Baseline is a column only once results exist (spec 1.1): it is the
        value every formulation already made is read at, and a project with
        nothing recorded has nothing to read.

        Formula is last and always there: one column for one idea, and the
        idea is at the end of the row because it is the answer to the two
        columns before it. A row that carries one has no Lowest and no
        Highest of its own — both cells read `worked out` instead, which is
        why they are text and not numbers.
        """
        columns = [GRID_ID, wording.NAME_LABEL, wording.TYPE_LABEL,
                   wording.MADE_AS_LABEL,
                   wording.LOWEST_LABEL, wording.HIGHEST_LABEL,
                   wording.UNIT_LABEL]
        # Off until the project asks for them: two columns of specification
        # data, typed once and never read again, pushed `Rule` off the right
        # edge of the grid at the size the app opens at.
        columns += [label for field, label in
                    (('vendor', wording.VENDOR_LABEL),
                     ('sku', wording.SKU_LABEL)) if self.records(field)]
        if self.X_history:
            columns.append(wording.BASELINE_LABEL)
        columns.append(wording.FORMULA_LABEL)
        data = []
        for line in self.grid_lines():
            var, group = line['var'], line['premix']
            if var is None:
                # A pre-mix weighed into each formulation. It is not a row
                # of the list, so it has no allowed amounts of its own: the
                # amount of it in a formulation is whatever its parts come
                # to, and both cells say so rather than inviting a number
                # nothing would enforce.
                row = {
                    GRID_ID: group,
                    wording.NAME_LABEL: group,
                    wording.TYPE_LABEL: wording.KIND_INGREDIENT,
                    wording.MADE_AS_LABEL: wording.PREMIX_MADE_AS_WEIGHED,
                    wording.LOWEST_LABEL: "",
                    wording.HIGHEST_LABEL: "",
                    wording.UNIT_LABEL: "",
                    wording.VENDOR_LABEL: "",
                    wording.SKU_LABEL: "",
                    wording.FORMULA_LABEL: "",
                }
                if self.X_history:
                    row[wording.BASELINE_LABEL] = None
                data.append(row)
                continue
            ingredient = var.get('category', 'ingredient') == 'ingredient'
            low, high = self._range_cell(var)
            row = {
                GRID_ID: var['name'],
                wording.NAME_LABEL: var['name'],
                wording.TYPE_LABEL: (wording.KIND_INGREDIENT if ingredient
                                     else wording.KIND_SETTING),
                wording.MADE_AS_LABEL: (
                    wording.PREMIX_MADE_AS_PORTIONED if group
                    else wording.PREMIX_MADE_AS_BOUGHT_IN if ingredient else ''),
                wording.LOWEST_LABEL: low,
                wording.HIGHEST_LABEL: high,
                wording.UNIT_LABEL: self.unit_of(var['name']) or "",
                wording.VENDOR_LABEL: str(var.get('vendor', "") or ""),
                wording.SKU_LABEL: str(var.get('sku', "") or ""),
                wording.FORMULA_LABEL: (self._formula_text(var)
                                        if self.has_formula(var) else ""),
            }
            if self.X_history:
                baseline = var.get('_absent_value')
                row[wording.BASELINE_LABEL] = (None if baseline is None
                                               else float(baseline))
            data.append(row)
        return _grid_frame(data, columns)

    def _range_cell(self, var):
        """Rules determine amounts, so their numeric bounds are left empty.

        Stored bounds are retained: clearing the rule restores them. Legacy
        text markers remain readable by the grid parser.
        """
        if var.get('balance'):
            # The Fill to total row shows the range it is held inside; a
            # side with no limit is blank.
            return tuple("" if b is None else wording.num(b, 2)
                         for b in self._fill_limits(var))
        if self.has_formula(var):
            return "", ""
        return (wording.num(float(var['bounds'][0]), 2),
                wording.num(float(var['bounds'][1]), 2))

    def measurement_grid_frame(self):
        """What the measurements grid opens holding, most important first —
        the order every screen lists them in. Share of score is the column
        that is typed into; the importance behind it is derived from that and
        is on no screen any more (spec 1.3)."""
        columns = [GRID_ID, wording.MEASUREMENT_COLUMN, wording.GOAL_LABEL,
                   wording.TARGET_LABEL, wording.LOWEST_MEASURABLE_LABEL,
                   wording.HIGHEST_MEASURABLE_LABEL, wording.UNIT_LABEL,
                   wording.SHARE_COLUMN]
        shares = self.share_percents()
        data = [{
            GRID_ID: obj['name'],
            wording.MEASUREMENT_COLUMN: obj['name'],
            wording.GOAL_LABEL: wording.GOAL_LABELS.get(obj['goal'],
                                                        obj['goal']),
            wording.TARGET_LABEL: (None if obj.get('target') is None
                                   else float(obj['target'])),
            wording.LOWEST_MEASURABLE_LABEL: float(obj.get('min_val', 0.0)),
            wording.HIGHEST_MEASURABLE_LABEL: float(obj.get('max_val', 10.0)),
            wording.UNIT_LABEL: str(obj.get('unit', "") or ""),
            wording.SHARE_COLUMN: float(shares.get(obj['name'], 0)),
        } for obj in self.measurements_by_importance()]
        return _grid_frame(data, columns)

    def ingredient_grid_deletions(self, frame):
        """The rows the grid has taken out: every variable whose `_id` is no
        longer anywhere on it. Asked by the screen BEFORE Save, because a
        deletion is confirmed by name first."""
        kept = {i for i in _grid_ids(frame) if i}
        return [line['name'] for line in self.grid_lines()
                if line['name'] not in kept]

    def ingredient_grid_blanked_premixes(self, frame):
        """Pre-mixes whose Made as choice is being cleared, in grid order."""
        return [_text_cell(row, GRID_ID) for _, row in _grid_rows(frame)
                if _text_cell(row, GRID_ID) in self.premixes
                and not _made_as_cell(row)]

    def measurement_grid_deletions(self, frame):
        kept = {i for i in _grid_ids(frame) if i}
        return [o['name'] for o in self.measurements_by_importance()
                if o['name'] not in kept]

    # -- a pre-mix's own grid ------------------------------------------- #
    #
    #  One fold per pre-mix, directly under the ingredients grid. Its first
    #  column is the part; the rest is whatever the way it is made actually
    #  needs, and nothing else — portioned, a part has a share of the
    #  pre-mix and no amounts of its own; weighed, it IS a row of the list
    #  and has its own Lowest and Highest and no share. The two shapes are
    #  never shown at once, because a cell that is there but means nothing
    #  is the thing the fold exists to take away.
    # ------------------------------------------------------------------- #

    def premix_grid_frame(self, name):
        """What one pre-mix's parts grid opens holding."""
        premix = self._premix_by_name(name)
        weighed = premix['mode'] == PREMIX_WEIGHED
        columns = [GRID_ID, wording.PART_LABEL]
        if weighed:
            columns += [wording.LOWEST_LABEL, wording.HIGHEST_LABEL]
        else:
            columns.append(wording.PREMIX_SHARE_LABEL)
        columns.append(wording.UNIT_LABEL)
        columns += [label for field, label in
                    (('vendor', wording.VENDOR_LABEL), ('sku', wording.SKU_LABEL))
                    if self.records(field)]
        rows = self._by_name()
        data = []
        for part in premix['parts']:
            row = {
                GRID_ID: part['name'],
                wording.PART_LABEL: part['name'],
                wording.UNIT_LABEL: str(part.get('unit', "") or ""),
                wording.VENDOR_LABEL: str(part.get('vendor', "") or ""),
                wording.SKU_LABEL: str(part.get('sku', "") or ""),
            }
            if weighed:
                var = rows.get(part['name'])
                low, high = (self._range_cell(var) if var is not None
                             else (wording.num(0.0, 2), wording.num(0.0, 2)))
                row[wording.LOWEST_LABEL] = low
                row[wording.HIGHEST_LABEL] = high
            else:
                row[wording.PREMIX_SHARE_LABEL] = float(part['share'])
            data.append(row)
        return _grid_frame(data, columns)

    def premix_grid_deletions(self, name, frame):
        """The parts this grid has taken out. Asked by the screen BEFORE
        Save, because a part is confirmed by name first."""
        kept = {i.lower() for i in _grid_ids(frame) if i}
        return [p['name'] for p in self._premix_by_name(name)['parts']
                if p['name'].lower() not in kept]

    def premix_parts_total(self, frame):
        """What the shares on one parts grid add up to right now, for the
        caption under the column they are typed in."""
        total = 0.0
        for _, row in _grid_rows(frame):
            share, ok = _number_cell(row, wording.PREMIX_SHARE_LABEL)
            if ok and share is not None:
                total += float(share)
        return total

    def apply_premix_grid(self, name, frame, force=()):
        """Write one pre-mix's parts grid to the project.

        The ingredients grid's contract, kept here too: `(errors, messages)`
        in the same two shapes, every row read and refused before a word of
        it is written, and one message per consequence however many rows
        caused it.

        `force` names the parts the reader has ticked to delete even though
        formulations used them — which only a pre-mix weighed into each
        formulation can have, because those parts are the rows.
        """
        errors, plan = self._plan_premix_grid(name, frame, force)
        if errors:
            return errors, []
        return [], self._apply_premix_plan(name, plan)

    def _plan_premix_grid(self, name, frame, force=()):
        """Read one parts grid, refuse everything that cannot be saved, and
        hand back what to do. Nothing here writes."""
        premix = self._premix_by_name(name)
        weighed = premix['mode'] == PREMIX_WEIGHED
        errors, parts, amounts = [], [], {}
        seen = set()
        controlled = {n.lower() for n in self._premix_controlled()}
        for row_no, row in _grid_rows(frame):
            if _row_is_blank(row):
                continue
            entry = {
                'name': _text_cell(row, wording.PART_LABEL),
                'share': _cell(row, wording.PREMIX_SHARE_LABEL, 0.0),
                'unit': _text_cell(row, wording.UNIT_LABEL),
                'vendor': _text_cell(row, wording.VENDOR_LABEL),
                'sku': _text_cell(row, wording.SKU_LABEL),
            }
            previous = next((p for p in premix['parts']
                             if p['name'] == _text_cell(row, GRID_ID)), {})
            for field, label in (('vendor', wording.VENDOR_LABEL),
                                 ('sku', wording.SKU_LABEL)):
                if label not in row:
                    entry[field] = previous.get(field, '')
            if not weighed and not entry['unit']:
                entry['unit'] = previous.get('unit') or self.unit_of(name) or self.amount_unit or 'g'
            if weighed:
                # Weighed, the share column is not on the grid at all and
                # the part keeps whatever it had: switching back the other
                # way reads the same make-up it was switched away from.
                entry['share'] = next(
                    (p['share'] for p in premix['parts']
                     if p['name'].lower() == entry['name'].lower()), 0.0)
            try:
                # Task 1's own door, asked row by row so the refusal lands
                # where the reader typed: a name another thing wears, a
                # pre-mix inside a pre-mix, a part named twice, a share that
                # is not a number.
                cleaned = self._read_premix_part(name, entry, seen, controlled)
            except ValueError as e:
                errors.append((row_no, str(e)))
                continue
            if not cleaned['unit']:
                # A part is weighed, added up and printed. A blank cell
                # there is not "no unit", it is a sum of nothing.
                errors.append((row_no, wording.UNIT_REQUIRED_ERROR))
                continue
            if weighed:
                low, high, ok = _range_from_cells(row)
                if not ok or low is None or high is None:
                    errors.append((row_no, _number_cells_refusal(
                        row, _RANGE_CELLS, None if not ok else (low, high))))
                    continue
                if low > high:
                    errors.append((row_no,
                                   wording.lowest_above_highest(low, high)))
                    continue
                amounts[cleaned['name']] = (low, high)
            seen.add(cleaned['name'].lower())
            parts.append(cleaned)
        if errors:
            return errors, None
        errors += self._check_premix_grid(name, parts, force)
        if errors:
            return errors, None
        return [], {'parts': parts, 'amounts': amounts}

    def _check_premix_grid(self, name, parts, force=()):
        """The three questions no single row of a parts grid can answer."""
        premix = self._premix_by_name(name)
        if premix['parts'] and not parts:
            return [(None, wording.PREMIX_NEEDS_A_PART)]
        if (premix['mode'] == PREMIX_PORTIONED and parts
                and sum(p['share'] for p in parts) <= 0):
            # Made in one bowl, the shares ARE the make-up. A column of
            # zeros says nothing goes in it, which is not a pre-mix.
            return [(None, wording.PARTS_ADD_TO_NOTHING)]
        errors = []
        leaving = self._premix_rows_leaving(name, parts)
        for row in leaving:
            trouble = self._ingredient_delete_refusal(row, row in force)
            if trouble:
                errors.append((None, trouble))
        if leaving and not any(
                not self.is_fixed(v) and not self.has_formula(v)
                for v in self.variables if v['name'] not in set(leaving)):
            errors.append((None, LAST_VARYING_ROW_ERROR))
        return errors

    def _other_premix_rows(self, name):
        return {n.lower() for group, other in self.premixes.items()
                if group != name
                for n in ([group] if other['mode'] == PREMIX_PORTIONED
                          else [p['name'] for p in other['parts']])}

    def _premix_rows_leaving(self, name, parts):
        """The rows the flat list loses if this pre-mix is made of `parts`.

        A part taken off the grid takes its row with it — the thing is out
        of the project, and a reader who wants it loose types it on the grid
        above. A row another pre-mix still puts in the list stays: it is
        that pre-mix's row too."""
        premix = self._premix_by_name(name)
        if premix['mode'] != PREMIX_WEIGHED:
            return []
        kept = {p['name'].lower() for p in parts}
        others = self._other_premix_rows(name)
        rows = self._by_name()
        return [p['name'] for p in premix['parts']
                if p['name'].lower() not in kept
                and p['name'].lower() not in others and p['name'] in rows]

    def _apply_premix_plan(self, name, plan):
        """Write the plan, and say what it did — one line per consequence."""
        before = {p['name']: p for p in self.premix_parts(name)}
        before_amounts = {v['name']: tuple(v['bounds']) for v in self.variables}
        round_before = self.pending_batch_no
        # Which rows this save takes out of the list, read BEFORE the parts
        # move: a part that has stopped being a part is no longer a name the
        # pre-mixes own, so afterwards nothing could tell it from an
        # ingredient the reader typed in themselves.
        leaving = self._premix_rows_leaving(name, plan['parts'])
        adjusted = self.set_premix_parts(name, plan['parts'])
        removed = []
        for row in leaving:
            # Forced, because the question was asked over the finished grid
            # already — _check_premix_grid — and half a save is not a state
            # this project ever sits in.
            removed += self.remove_ingredient(row, force=True) or []
        removed += self.prune_amount_limits()
        for part, (low, high) in plan['amounts'].items():
            # After the parts, not before: a part that has just arrived is
            # only a row of the list once set_premix_parts has put it there.
            unit = next((p['unit'] for p in plan['parts']
                         if p['name'] == part), None)
            removed += self.add_ingredient(part, low, high, unit=unit,
                                           keep_lowest=True) or []
        now = {p['name'] for p in self.premix_parts(name)}
        messages = []
        added = [p['name'] for p in plan['parts'] if p['name'] not in before]
        if added:
            messages.append(("success", wording.added(number_list(added))))
        kept = [p['name'] for p in self.premix_parts(name)
                if p['name'] in before and (p != before[p['name']]
                    or (p['name'] in plan['amounts'] and
                        tuple(plan['amounts'][p['name']]) !=
                        before_amounts.get(p['name'])))]
        if kept:
            messages.append(("success", wording.saved(number_list(kept))))
        gone = [n for n in before if n not in now]
        if gone:
            messages.append(("success", wording.deleted(number_list(gone))))
        if adjusted:
            messages.append(("info", wording.shares_adjusted_premix(
                ", ".join(f"{p['name']} {wording.num(float(p['share']), 2)}"
                          for p in self.premix_parts(name)))))
        messages += self.limit_removed_messages(removed)
        if round_before is not None and self.pending_batch_no is None:
            messages.append(("info",
                             wording.batch_discarded_notice(round_before)))
        return messages

    # -- the ingredients grid ------------------------------------------- #

    def apply_ingredient_grid(self, frame, force=()):
        """Write the ingredients grid to the project.

        Returns `(errors, messages)`. `errors` is a list of `(row, message)`
        — the row being the number the grid shows down its left edge, or
        None for a refusal about the grid as a whole — and while it is not
        empty NOTHING has been written. `messages` is a list of
        `(kind, sentence)` for the screen to flash, one per consequence.

        `force` names the ingredients the reader has ticked to delete even
        though formulations used them.
        """
        errors, plan = self._plan_ingredient_grid(frame, force)
        if errors:
            return errors, []
        return [], self._apply_ingredient_plan(plan, force)

    def _plan_ingredient_grid(self, frame, force=()):
        """Read the grid, refuse everything that cannot be saved, and hand
        back what to do. Nothing here writes."""
        errors, rows = [], []
        by_id = {v['name']: v for v in self.variables}
        ids_used = set()
        # The names the finished grid will carry, and what this save is
        # renaming — both read before any row is, so a formula may name a
        # row this same save adds, and an untouched one may still spell a
        # row it renames.
        names, renames, kept = [], {}, set()
        for _, row in _grid_rows(frame):
            if _row_is_blank(row):
                continue
            was, now = _text_cell(row, GRID_ID), _text_cell(row,
                                                            wording.NAME_LABEL)
            names.append(now)
            if was:
                kept.add(was)
            if was and now and was != now:
                renames[was] = now
        # A row another row's rule reads cannot go, and that is said FIRST —
        # before a single row is read. The per-row parse would otherwise get
        # there first and say "there is no ingredient called Salt" against
        # the rule's own row, which is true of the name list it is asked
        # against and flatly untrue of the grid the reader is looking at.
        # The same helper the process-setting door has always used.
        reads = [(None, self._formula_reads_refusal(line['name']))
                 for line in self.grid_lines() if line['name'] not in kept]
        reads = [pair for pair in reads if pair[1]]
        if reads:
            return reads, None
        for row_no, row in _grid_rows(frame):
            if _row_is_blank(row):
                # The empty line at the bottom of a dynamic grid, clicked and
                # then left alone. Not an addition, and not an error.
                continue
            spec, trouble = self._read_ingredient_row(row, by_id, ids_used,
                                                      names, renames)
            if trouble:
                errors.append((row_no, trouble))
                continue
            rows.append((row_no, spec))
        if errors:
            return errors, None

        duplicates = _duplicate_name_errors(rows)
        errors += duplicates
        # One mistake, one refusal. A portioned pre-mix IS a row of the
        # list, so a new row typed with its name is refused twice for one
        # keystroke — once as a row, once as a pre-mix. The row's own
        # refusal is the one the reader is looking at, so the row that has
        # already been answered is not asked again.
        answered = {row_no for row_no, _ in duplicates}
        # A name may clash with something that is not on this grid at all —
        # a measurement, a property. The VARIABLES are not asked: a name
        # another row is giving up in this same save is free by the time the
        # save lands, and the pass above is what catches a real collision.
        for row_no, spec in rows:
            if row_no in answered:
                continue
            try:
                self._name_is_free_of_measurements(spec['name'])
                self._name_is_free_of_properties(spec['name'])
                # The pre-mixes' PARTS are not on this grid, and a part is
                # not a name the reader may take over here. The line a
                # pre-mix itself IS keeps its own name, whether it is a row
                # of the list (portioned) or not (weighed) — so that line
                # is skipped by name as well as by row.
                if not (spec['id'] and spec['id'] == spec['name']
                        and spec['id'] in self.premixes):
                    self._name_is_free_of_premixes(
                        spec['name'], skip=by_id.get(spec['id']))
            except ValueError as e:
                errors.append((row_no, str(e)))
        if errors:
            return sorted(errors, key=lambda e: e[0]), None

        gone = [line['name'] for line in self.grid_lines()
                if line['name'] not in ids_used]
        premix_gone = [name for name in gone if name in self.premixes]
        deleted = [name for name in gone if name not in self.premixes]
        errors += self._check_grid_deletions(deleted, rows, force)
        errors += self._check_premix_deletions(premix_gone, force)
        # A row that ARRIVES is one more column in the search vector, so
        # the history has to be rebuilt to hold it — and a project whose
        # recorded amounts have gone cannot be rebuilt. The same gate a
        # deletion and a formula cell are asked, asked here too: without
        # it add_ingredient raised out of the middle of the save, past the
        # grid's promise that nothing is written until every row passes,
        # and reached the browser as a traceback.
        if (self.X_history and len(self.recipe_history) != len(self.X_history)
                and any(spec['var'] is None and spec['is_row']
                        for _, spec in rows)):
            errors += [(row_no, wording.CANNOT_ADD_WITHOUT_AMOUNTS)
                       for row_no, spec in rows
                       if spec['var'] is None and spec['is_row']]
        premix_plan, premix_errors = self._plan_made_as(rows, force)
        errors += premix_errors
        if errors:
            return errors, None

        # The order the rows that STAY are written in. It is not cosmetic:
        # a rename onto a name another row is still wearing is refused by
        # the model, so the renames have to go in an order that frees each
        # name before it is taken.
        # Only the lines that ARE rows: a pre-mix weighed into each
        # formulation has no row for a rename to move, and its own rename is
        # in the pre-mix plan.
        order, stuck = _rename_order([(row_no, spec) for row_no, spec in rows
                                      if spec['is_row']])
        if stuck is not None:
            errors.append((stuck[0], _name_taken_message(
                stuck[1]['name'], stuck[1]['category'])))
            return errors, None

        errors += self._formula_grid_errors(rows, deleted)
        if errors:
            return errors, None

        trouble = self._grid_feasibility_error(rows, deleted)
        if trouble:
            return [(None, trouble)], None
        return [], dict({'rows': rows, 'deleted': deleted,
                         'premix_gone': premix_gone, 'rename_order': order},
                        **premix_plan)

    def _plan_made_as(self, rows, force=()):
        """What the `Made as` cells are asking for, and every refusal they
        owe — asked before a word of it is written.

        Three things can happen to that cell. Filled in on a line that had
        none, it makes the row a pre-mix. Changed from one way to the other,
        it is the switch `set_premix_mode` owns. Cleared, the pre-mix stops
        being one and its parts have nowhere to be.
        """
        plan = {'premix_renamed': [], 'premix_made': [], 'premix_mode': [],
                'premix_blanked': []}
        errors = []
        for row_no, spec in rows:
            was, now = spec['made_as_was'], spec['made_as']
            today = spec['id'] if spec['id'] in self.premixes else spec['name']
            if was and not spec['is_row'] and spec['name'] != today:
                plan['premix_renamed'].append((today, spec['name']))
            if was == now:
                continue
            if not now:
                trouble = self.premix_blank_refusal(today, force)
                if trouble:
                    errors.append((row_no, trouble))
                else:
                    plan['premix_blanked'].append(today)
            elif not was:
                trouble = self.premix_make_refusal(spec['name'], now, force)
                if trouble:
                    errors.append((row_no, trouble))
                else:
                    plan['premix_made'].append((spec['name'], now))
            else:
                trouble = self._premix_mode_refusal(today, now)
                if trouble:
                    errors.append((row_no, trouble))
                else:
                    plan['premix_mode'].append((today, spec['name'], now))
        return plan, errors

    def _check_premix_deletions(self, gone, force=()):
        """Refuse a pre-mix taken off the grid before anything is written,
        in the words remove_premix would have used after the fact."""
        errors = []
        for name in gone:
            trouble = self.premix_blank_refusal(name, force)
            if trouble:
                errors.append((None, trouble))
        return errors

    def premix_blank_refusal(self, name, force=()):
        """Why this pre-mix cannot stop being one, or None.

        Its parts go with it, and the rows they are — a portioned pre-mix's
        own row, a weighed one's parts — go too. Each is asked the two
        questions every deletion on this tab is asked, without writing, so
        the grid refuses the whole save rather than half of it."""
        premix = self.premixes.get(name)
        if premix is None:
            return None
        kept = self._other_premix_rows(name)
        mine = ([name] if premix['mode'] == PREMIX_PORTIONED
                else [p['name'] for p in premix['parts']])
        rows = self._by_name()
        for row in mine:
            if row.lower() in kept or row not in rows:
                continue
            trouble = self._ingredient_delete_refusal(row, row in force)
            if trouble:
                return trouble
        return None

    def premix_make_refusal(self, name, mode, force=()):
        """Why this line cannot become a pre-mix made this way, or None.

        Made in one bowl, the row it already is becomes the pre-mix and
        nothing leaves the list. Weighed, it is not a row any more — its
        parts will be — so the row goes, and a row that goes is asked the
        same two questions any other deletion is."""
        mode = self._premix_mode(mode)
        rows = self._by_name()
        if mode == PREMIX_PORTIONED or name not in rows:
            return None
        trouble = self._ingredient_delete_refusal(name, name in force)
        if trouble:
            return trouble
        if not any(not self.is_fixed(v) and not self.has_formula(v)
                   for v in self.variables if v['name'] != name):
            return LAST_VARYING_ROW_ERROR
        return None

    def _formula_grid_errors(self, rows, deleted=()):
        """What the formulas on the finished grid cannot be, asked once over
        the grid as a whole.

        Three questions no single cell can answer. Two rows each taking
        whatever is left of the same number is not arithmetic anybody can
        do; a formula that leads back to itself is a loop between cells, and
        the chain is what the reader has to break; and a formula no allowed
        amounts can ever make a real amount of is refused at the save that
        strands it rather than at the Generate that cannot answer it — which
        is why it is asked here, over the rows as they will be, and not only
        at the one door that writes a formula.
        """
        errors = []
        balance = [(row_no, spec) for row_no, spec in rows if spec['balance']]
        if len(balance) > 1:
            errors.append((None, wording.one_balance_only(
                number_list([spec['name'] for _, spec in balance]),
                many=len(balance) > 2)))
        # Changing which rows are searched rebuilds the history, and a
        # project whose recorded amounts have gone cannot be rebuilt. Either
        # way round: giving a row a formula takes a column out of the
        # history, and rubbing one out puts a column back. A row that
        # arrives with no formula changes nothing about which rows are
        # searched and owes this nothing.
        if any(_formula_cell_moved(spec) for _, spec in rows):
            if self.X_history and (
                    len(self.recipe_history) != len(self.X_history)):
                errors.append((None, AMOUNTS_MISSING_DELETE_ERROR))
        if errors:
            return errors
        with self._as_proposed(rows, deleted):
            try:
                self._formula_order()
            except FormulaError as e:
                return [(None, str(e))]
            for row_no, spec in rows:
                if not spec['formula']:
                    continue
                if (formula_is_rest(spec['formula'])
                        and not self.has_formulation_total()):
                    # Fill to total with no size yet fills nothing (0.8.0
                    # e2e fixes B1): the size is asked against it when set.
                    continue
                reach = self._form_reach(self._linear_form(spec['name']),
                                         self._batch_size())
                if reach[1] < 0:
                    errors.append((row_no, wording.formula_below_zero(
                        spec['name'], spec['unit'])))
        return errors

    @contextlib.contextmanager
    def _as_proposed(self, rows, deleted=()):
        """The project with the finished grid in place, and put back exactly
        as it was afterwards. Nothing is written: this is how a question
        about the grid AS A WHOLE — a loop, a formula that can never be a
        real amount — is asked before the first row is saved."""
        variables = self.variables
        limits = self.quantity_constraints
        properties = self.ingredient_properties
        renamed = _renames(rows)
        try:
            # The parts of a pre-mix weighed into each formulation are rows
            # of the list that this grid never shows — they are typed in the
            # fold underneath — so they are carried through untouched.
            # Without them a limit over a part read as a limit over nothing.
            on_grid = {spec['name'] for _, spec in rows}
            on_grid |= {spec['id'] for _, spec in rows if spec['id']}
            weighed = {p['name'] for _, spec in rows
                       if spec['made_as'] == PREMIX_WEIGHED
                       for p in self.premixes.get(spec['id'], {}).get('parts', [])}
            hidden = [dict(v) for v in variables
                      if v['name'] not in on_grid and v['name'] in weighed]
            self.variables = [_proposed_variable(spec)
                              for _, spec in rows if spec['is_row']] + hidden
            self.ingredient_properties = _properties_over(properties, renamed,
                                                          deleted)
            self.quantity_constraints = _limits_over(
                limits, [v['name'] for v in self.variables
                         if v.get('category', 'ingredient') == 'ingredient'],
                renamed, deleted)
            yield
        finally:
            self.variables = variables
            self.quantity_constraints = limits
            self.ingredient_properties = properties

    def ingredient_grid_retires_round(self, frame, force=()):
        """The open round's number when saving this grid would take it away,
        else None. Nothing is written to find out.

        A screen has to be able to ASK before it saves — the round the save
        retires holds formulations the bench may already have made, and one
        of them may be the reader's own, typed in by hand. The answer is
        read off the same plan the save itself runs: a row that goes, a row
        that arrives, or a row whose allowed amounts, type or baseline move
        ('other'). A rename or a corrected unit, vendor or SKU does not
        retire it, and neither does a save that will be refused.
        """
        if self.pending_batch_no is None:
            return None
        errors, plan = self._plan_ingredient_grid(frame, force)
        if errors or plan is None:
            return None                  # nothing is going to be written
        if plan['deleted'] or plan['premix_gone'] or plan['premix_blanked']:
            return self.pending_batch_no
        # A pre-mix made another way moves which rows the suggestions
        # search, which is exactly what an open round was generated from.
        # The pre-mix's own door answers it, so the two places that ask say
        # the same thing.
        if any(self.premix_mode_retires_round(today, mode)
               for today, _, mode in plan['premix_mode']):
            return self.pending_batch_no
        if any(mode == PREMIX_WEIGHED and name in self._by_name()
               for name, mode in plan['premix_made']):
            return self.pending_batch_no
        for _, spec in plan['rows']:
            if not spec['is_row']:
                continue
            var = spec['var']
            if var is None or 'other' in _what_moved(
                    self._row_state(var),
                    self._proposed_row_state(var, spec)):
                return self.pending_batch_no
        return None

    def _read_ingredient_row(self, row, by_id, ids_used, names=None,
                             renames=None):
        """One row of the grid as a plain dict, or (None, why it cannot be
        saved). Every refusal here is about this row on its own.

        `names` are the names the FINISHED grid will carry, so a formula may
        read a row this same save is adding or renaming. Without them a
        formula naming a row typed on the line above would be refused for a
        row the reader can see. `renames` is what this save is renaming: a
        cell nobody typed into still spells the row the way the project did
        when it was written, and is rewritten before it is read."""
        row_id = _text_cell(row, GRID_ID)
        var = by_id.get(row_id)
        # The line may be a pre-mix weighed into each formulation, which is
        # no row of the list at all — so its identity is read off the
        # pre-mixes rather than off `variables`.
        premix_was = next((g for g in self.premixes if g == row_id), None)
        if var is not None or premix_was is not None:
            ids_used.add(row_id)
        made_as_was = ("" if premix_was is None
                       else self.premixes[premix_was]['mode'])
        name = _text_cell(row, wording.NAME_LABEL)
        if not name:
            return None, wording.NAME_REQUIRED_ERROR
        # A row keeping the name it already has is not refused: a project
        # from before Spanish may hold an ingredient named "Nota", and its
        # grid must still save. A new or renamed row is (as the measurement
        # grid does).
        kept = (var is not None or premix_was is not None) and name == row_id
        if not kept and is_reserved_name(name):
            return None, _reserved_name_message(name)
        made_as = ""
        typed_mode = _made_as_cell(row)
        if typed_mode:
            try:
                made_as = self._premix_mode(typed_mode)
            except ValueError as e:
                return None, str(e)
        kind = _text_cell(row, wording.TYPE_LABEL) or wording.KIND_INGREDIENT
        category = 'process' if kind == wording.KIND_SETTING else 'ingredient'
        if made_as and category == 'process':
            # A pre-mix is something you make and then weigh. A mixer speed
            # has no parts, and nothing on the sheets could print them.
            return None, wording.only_an_ingredient_has(wording.MADE_AS_LABEL)
        if made_as == PREMIX_WEIGHED:
            # Weighed, the line stands for its parts and for nothing else:
            # it has no allowed amounts, no unit and no supplier of its own,
            # and every one of those is typed against a part in the fold
            # underneath. Nothing but the name is read here — and a number
            # typed over the word that says so is answered rather than
            # rubbed out in silence.
            if made_as_was == PREMIX_WEIGHED:
                # ...but only where the cells were SHOWING the word. A row
                # switched to weighed in this same save still has the two
                # numbers it had as an ordinary row, and the switch is what
                # takes them away.
                for label in (wording.LOWEST_LABEL, wording.HIGHEST_LABEL):
                    typed_cell = _text_cell(row, label)
                    if typed_cell and typed_cell != wording.SUM_OF_ITS_PARTS:
                        return None, wording.premix_amount_is_its_parts(name)
            return {
                'var': None, 'id': row_id or None, 'name': name,
                'category': 'ingredient', 'low': 0.0, 'high': 0.0,
                'unit': "", 'vendor': "", 'sku': "", 'baseline': None,
                'baseline_moved': False, 'formula': "", 'formula_typed': "",
                'balance': False, 'made_as': made_as,
                'made_as_was': made_as_was, 'is_row': False,
            }, None
        # The formula first, because it decides whether the two cells after
        # it are read at all: a row that is worked out has no Lowest and no
        # Highest of its own.
        # In English, whichever language it was typed in (canonical_formula).
        typed = canonical_formula(
            _text_cell(row, wording.FORMULA_LABEL),
            [v['name'] for v in self.variables] + list(names or ()))
        formula = typed
        if (typed and renames and var is not None
                and typed == str(var.get('formula') or "")):
            # Untouched: the reader renamed a row this formula names and
            # left the formula alone, which is the rename meaning exactly
            # what it says. The cell follows the name.
            formula = _formula_after_renames(
                typed, renames, [v['name'] for v in self.variables])
        form = None
        if formula:
            if category == 'process':
                # It works — the setting leaves the search vector and is
                # worked out like any other row — but a setting is in no
                # sum, so there is nothing for it to be the rest of and
                # nothing the grid's own captions could say about it.
                return None, wording.only_an_ingredient_has(
                    wording.FORMULA_LABEL)
            # The row's OWN name is in the list it is read against, so a
            # cell naming it is refused for what it is rather than for
            # naming an ingredient that is right there on the grid.
            available = list(self._formula_names(name)
                             if names is None else names)
            try:
                form = parse_formula(formula, available,
                                     self.has_formulation_total())
            except FormulaError as e:
                return None, str(e)
            if name in form.names():
                return None, wording.RULE_USES_ITS_OWN_ROW
            trouble = self._rule_names_a_setting(form, rows=names)
            if trouble:
                return None, trouble
            # '= rest' (Fill to total) without a default batch size is let
            # in, as the file door lets it in (0.8.0 e2e fixes B1, review
            # I9). Refusing it here was a loop on a blank project: the size
            # is refused until a row fills to it (02 C2). The reader sets
            # the size after; the row's caption says so meanwhile.
        if made_as_was == PREMIX_WEIGHED:
            row = row.copy()
            parts = self.premixes[premix_was]['parts']
            for column, end in ((wording.LOWEST_LABEL, 0),
                                (wording.HIGHEST_LABEL, 1)):
                if _text_cell(row, column) in ("", wording.SUM_OF_ITS_PARTS):
                    row[column] = sum(by_id[p['name']]['bounds'][end]
                                      for p in parts if p['name'] in by_id)
            if not _text_cell(row, wording.UNIT_LABEL):
                row[wording.UNIT_LABEL] = self.amount_unit
        low, high, range_ok = _range_from_cells(row)
        kept = None if var is None else tuple(float(b) for b in var['bounds'])
        fill = None
        if form is not None and form.rest:
            # The Fill to total row's own two cells ARE read: the range it
            # is held inside (_held_range). A blank cell is no limit on
            # that side.
            if not range_ok:
                return None, _number_cells_refusal(row, _RANGE_CELLS,
                                                   (low, high))
            if low is not None and high is not None and low > high:
                return None, wording.lowest_above_highest(low, high)
            # Said the one way the row stores it, so a save that changes
            # nothing (a 0 typed in Lowest, which the floor already says)
            # moves nothing and retires no Round.
            fill = _normal_fill(low, high)
        if formula:
            # Not read at all, whatever they hold: the row's amount is its
            # formula, and the two cells are rewritten to the word on the
            # next render. It keeps the range it had, so clearing the
            # formula gives the row its amounts back.
            low, high = (0.0, 0.0) if kept is None else kept
        else:
            if not range_ok:
                return None, _number_cells_refusal(row, _RANGE_CELLS)
            if kept is not None and self.has_formula(var):
                # The rule has just been rubbed out, and the two cells still
                # hold what the app wrote into them — the word in Highest,
                # nothing in Lowest. That is not the reader failing to type
                # a number: it is the row coming back to the amounts it had
                # before it was worked out.
                if low is None and _text_cell(
                        row, wording.LOWEST_LABEL) in ("", wording.WORKED_OUT, wording.CALCULATED_RANGE, wording.OLD_CALCULATED_LABEL, wording.OLD_CALCULATED_RANGE):
                    low = kept[0]
                if high is None and _text_cell(
                        row, wording.HIGHEST_LABEL) in ("", wording.WORKED_OUT, wording.CALCULATED_RANGE, wording.OLD_CALCULATED_LABEL, wording.OLD_CALCULATED_RANGE):
                    high = kept[1]
            if low is None or high is None:
                return None, _number_cells_refusal(row, _RANGE_CELLS,
                                                   (low, high))
            # Equal is allowed, and is how a row is FIXED at one amount.
            # Only Lowest ABOVE Highest is a range with nothing in it.
            if low > high:
                return None, wording.lowest_above_highest(low, high)
            # The single-row door's own rule (_check_new_variable), asked
            # here so the refusal lands on the row and before anything is
            # written: a Lowest already on file is let stand.
            if (category == 'ingredient' and low < 0
                    and not (kept is not None and kept[0] == low)):
                return None, wording.lowest_below_zero(low)
        unit = _text_cell(row, wording.UNIT_LABEL)
        if category == 'ingredient' and not unit:
            # An ingredient's amounts are added up, averaged and printed. A
            # blank cell there is not "no unit", it is a sum of nothing. A
            # process setting may have none: a mixer speed of 3 is a 3.
            return None, wording.UNIT_REQUIRED_ERROR
        vendor = (_text_cell(row, wording.VENDOR_LABEL)
                  if wording.VENDOR_LABEL in row else (var or {}).get('vendor', ''))
        sku = (_text_cell(row, wording.SKU_LABEL)
               if wording.SKU_LABEL in row else (var or {}).get('sku', ''))
        if category == 'process' and (vendor or sku):
            return None, wording.only_an_ingredient_has(
                wording.VENDOR_LABEL if vendor else wording.SKU_LABEL)
        baseline, baseline_ok = _number_cell(row, wording.BASELINE_LABEL)
        if not baseline_ok:
            return None, _number_cells_refusal(row, (wording.BASELINE_LABEL,))
        stored = None if var is None else var.get('_absent_value')
        # A Baseline of 0 on an ingredient is no baseline (stable e2752b7):
        # nothing is stored for it, and on a row that carries one it clears
        # it — so it is kept here only where it moves something.
        zero = (category == 'ingredient' and baseline is not None
                and baseline == 0.0)
        if zero and stored is None:
            baseline = None
        # An ingredient takes a Baseline in two places: a row added after
        # results, at the amount every formulation already made used
        # (stable e2752b7), and a row that already carries one, which can be
        # corrected. Anywhere else it reads nothing — a row that was in
        # every formulation at its own recorded amounts has no absent value.
        if (baseline is not None and category == 'ingredient'
                and not (self.X_history and (var is None
                                             or stored is not None))):
            return None, wording.only_a_setting_has(wording.BASELINE_LABEL)
        if (var is not None and self.X_history
                and var.get('category', 'ingredient') != category):
            return None, wording.type_locked(_kind_label(var))
        if var is None and category == 'process' and self.X_history and (
                baseline is None):
            return None, wording.ADD_BASELINE_ERROR
        # A baseline the reader has MOVED is a fact about bakes already
        # done, and has to sit inside the range those bakes are read
        # against. One they have left alone does not: fixing a setting at
        # 190 is a decision about the next round, and refusing it because a
        # past bake ran at 175 refuses something they are entitled to ask
        # for (see add_process_parameter).
        moved = (baseline is not None
                 and (stored is None or float(stored) != baseline))
        if moved and formula:
            # A calculated row is worked out, so there is no amount it was
            # made with; read against its dormant (0, 0) the sentence was
            # "must be between Lowest 0 and Highest 0".
            return None, wording.CALCULATED_ROW_HAS_NO_BASELINE
        if moved and not zero and not (low <= baseline <= high):
            return None, _baseline_outside_message(baseline, low, high)
        return {
            'var': var, 'id': row_id if (var is not None or premix_was is not None) else None,
            'name': name, 'category': category, 'low': low, 'high': high,
            'unit': unit, 'vendor': vendor, 'sku': sku, 'baseline': baseline,
            'baseline_moved': moved, 'formula': formula,
            # What the CELL holds, before the renames were written into it.
            # A rename is not an edit: the row keeps the open round, and the
            # history is not rebuilt for a spelling.
            'formula_typed': typed,
            'balance': bool(form is not None and form.rest),
            'fill': fill,
            'made_as': made_as, 'made_as_was': made_as_was, 'is_row': True,
        }, None

    def _check_grid_deletions(self, deleted, rows, force):
        """Refuse a deletion before anything is written, in the words
        remove_ingredient would have used after the fact.

        A row another row's rule reads is refused earlier still, in
        _plan_ingredient_grid, before the rows are read at all — and for
        every category, because a rule may read a process setting too."""
        errors = []
        for name in deleted:
            if self._var_by_name(name).get('category',
                                           'ingredient') != 'ingredient':
                trouble = self._setting_remove_refusal(name, name in force)
                if trouble:
                    errors.append((None, trouble))
                continue
            trouble = self._ingredient_delete_refusal(name, name in force)
            if trouble:
                errors.append((None, trouble))
        weighed_parts = {p['name'] for _, spec in rows
                         if spec['made_as'] == PREMIX_WEIGHED
                         for p in self.premixes.get(spec['id'], {}).get('parts', [])}
        varying_part = any(v['name'] in weighed_parts
                           and not self.is_fixed(v) and not self.has_formula(v)
                           for v in self.variables)
        if deleted and not varying_part and not any(
                spec['low'] < spec['high'] for _, spec in rows
                if spec['is_row'] and not spec['formula']):
            errors.append((None, LAST_VARYING_ROW_ERROR))
        return errors

    def _ingredient_delete_refusal(self, name, force):
        """Why this ingredient cannot be deleted, or None. The two questions
        remove_ingredient asks, asked without writing — so the grid can
        refuse the whole save rather than half of it."""
        if self.X_history and len(self.recipe_history) != len(self.X_history):
            return wording.amounts_missing_delete(name)
        trouble = self._formula_reads_refusal(name)
        if trouble:
            return trouble
        absent = self._absent_amount(name)
        used = [i for i, r in enumerate(self.recipe_history)
                if float(r.get(name, absent)) != 0.0]
        if used and not force:
            # Name the formulations, not row indexes: a formulation number is
            # what the reader wrote on the sheet, and #0 is not theirs.
            numbers = [int(self.formulation_ids[i])
                       if i < len(self.formulation_ids) else i + 1
                       for i in used]
            return _used_ingredient_message(name, numbers)
        return None

    def _grid_feasibility_error(self, rows, deleted=()):
        """The feasibility question, asked ONCE over the finished grid.

        Two rulings live in these lines. It is asked once rather than per
        row, because a grid is saved whole and a row half way through it is
        not a state the project ever sits in. And it compares BEFORE with
        AFTER, limit by limit, through the same `_broken_by_this_save` the
        single-row door uses: a limit that was already impossible — put out
        of reach before this save, by a file or an older version — is not
        this save's doing, and refusing the save for it would leave the
        reader with no way to edit their way back out.

        It is asked of a save that fixes a row, and of one that moves an
        existing row's Lowest or Highest (stable 940a0ce): a narrowing that
        strands a limit used to be let through, and the next Generate then
        died on an empty search space.
        """
        # A worked-out row is neither pinned nor searched: its Lowest and
        # Highest are not enforced at all, so it is no more fixed than the
        # formula that fills it in.
        fixed = [spec['name'] for _, spec in rows
                 if spec['is_row'] and not spec['formula']
                 and spec['low'] == spec['high']]
        narrowed = [spec['name'] for _, spec in rows
                    if spec['is_row'] and not spec['formula']
                    and spec['var'] is not None
                    and spec['low'] != spec['high']
                    and tuple(float(b) for b in spec['var']['bounds'])
                    != (float(spec['low']), float(spec['high']))]
        if not fixed and not narrowed:
            return None
        # ...and the tail names only what THIS save did. A row pinned at one
        # amount last week is not the cell the reader just changed, and a
        # refusal that names it sends them to the wrong row: "let enough
        # ingredients vary again. Fixed at one amount: Seasoning blend" was
        # the answer to giving another row a calculation.
        before_fixed = {var['name'] for var in self.variables
                        if not self.has_formula(var)
                        and float(var['bounds'][0]) == float(var['bounds'][1])}
        before_calculated = {var['name'] for var in self.variables
                             if self.has_formula(var)}
        changed = [name for name in fixed if name not in before_fixed]
        changed += [spec['name'] for _, spec in rows
                    if spec['is_row'] and spec['formula']
                    and spec['name'] not in before_calculated]
        changed = list(dict.fromkeys(changed))
        if not narrowed:
            return self._broken_by_this_save(
                self._limit_refusals(), self._refusals_with(rows, deleted),
                changed)
        # A row narrowed is not a row fixed, so "Fixing these …" would send
        # the reader to the wrong cell: the lead names every row this save
        # moved instead, and no tail is needed.
        lead = wording.changing_rows(number_list(
            list(dict.fromkeys(changed + narrowed))))
        after = self._refusals_with(rows, deleted, lead)
        if not changed:
            after = _without_the_total(after)
        return self._broken_by_this_save(self._limit_refusals(), after)

    def _refusals_with(self, rows, deleted=(), lead=None):
        """The same question with the finished grid in place, and the project
        put back exactly as it was afterwards.

        Everything a limit reads through a NAME moves with the rows: the
        variables, the ingredients each amount limit lists, and the property
        figures filed per ingredient. Leaving the figures behind made a
        renamed row read as having none, which refused a save that was
        perfectly legal."""
        with self._as_proposed(rows, deleted):
            return self._limit_refusals(lead)

    def _apply_ingredient_plan(self, plan, force=()):
        """Write the plan through the paths the form used, in the one order
        that never trips over a name: what goes, goes first; then the rows
        that stay, in an order that frees and takes names safely; then the
        new ones.

        The per-row fixed check and the last-varying-row refusal stand down
        for the length of this. Both were asked over the finished grid
        already, and asking them again half way through would refuse a save
        for a state nothing ever sees.
        """
        rows, deleted = plan['rows'], plan['deleted']
        by_row = dict(rows)
        round_before = self.pending_batch_no
        removed, changed, added, units = [], [], [], []
        self._in_grid_apply = True
        try:
            # What stops being a pre-mix goes FIRST, and on its own line:
            # the row a portioned pre-mix was is handed straight back to the
            # ordinary list below, at the amounts the grid is showing, which
            # is what "not a pre-mix any more" means to the reader.
            # What each blanked pre-mix's own row was before it went, so the
            # line the reader gets afterwards is the truth: a weighed
            # pre-mix's name was no row at all and becomes one (added), a
            # portioned one's row was already there and usually comes back
            # untouched (nothing to say), and either way the part rows that
            # left are a deletion nothing else would name.
            for name in plan['premix_gone']:
                removed += self.remove_premix(
                    name, force=name in force) or []
            was_rows, was_at = {}, {}
            for name in plan['premix_blanked']:
                var = self._by_name().get(name)
                was_rows[name] = self._row_state(var) if var else None
                # Where the rows this pre-mix put in the list are reading
                # now, so the row it becomes goes back in their place.
                was_at[name] = self._first_row_index(
                    [name] + [p['name'] for p in self.premix_parts(name)])
            rows_before = list(self._by_name())
            for name in plan['premix_blanked']:
                removed += self.remove_premix(
                    name, force=name in force) or []
            for _, spec in rows:
                if spec['id'] in plan['premix_blanked']:
                    self._add_grid_row(spec, spec['id'])
                    removed += spec.pop('_removed', [])
                    self._move_row_to(spec['id'], was_at.get(spec['id']))
                    spec['var'] = self._by_name()[spec['id']]
                    was = was_rows.get(spec['id'])
                    if was is None:
                        added.append(spec['name'])
                    elif (_what_moved(was, self._row_state(spec['var']))
                          or spec['name'] != spec['id']):
                        changed.append(spec['name'])
            # The parts a weighed pre-mix took with it. Asked after the row
            # above has been put back, so a name that was a part and is now
            # the row itself is not counted as gone.
            blanked_away = [name for name in rows_before
                            if name not in self._by_name()]
            deleted = list(deleted) + blanked_away
            # A weighed label becomes a real row through the mode switch
            # before the ordinary row writer can update or rename it.
            for today, _, mode in plan['premix_mode']:
                if mode == PREMIX_PORTIONED:
                    removed += self.set_premix_mode(today, mode) or []
                    for _, spec in rows:
                        if spec['id'] == today:
                            spec['var'] = self._by_name()[today]
            for name in deleted:
                var = self._by_name().get(name)
                if var is None:
                    continue          # a pre-mix above took the row with it
                if var.get('category', 'ingredient') == 'ingredient':
                    removed += self.remove_ingredient(
                        name, force=name in force) or []
                else:
                    self.remove_process_parameter(name, force=name in force)
            for row_no in plan['rename_order']:
                spec = by_row[row_no]
                moved = self._write_ingredient_row(spec)
                removed += spec.pop('_removed', [])
                if spec['id'] and spec['id'] != spec['name']:
                    self.rename_variable(spec['id'], spec['name'])
                    moved = moved | {'other'}
                if 'unit' in moved:
                    units.append(spec['name'])
                if moved - {'unit'}:
                    changed.append(spec['name'])
            for _, spec in rows:
                if spec['var'] is not None or not spec['is_row']:
                    continue
                self._write_ingredient_row(spec)
                removed += spec.pop('_removed', [])
                added.append(spec['name'])
            worked_out, dropped = self._write_grid_formulas(
                [pair for pair in rows if pair[1]['is_row']])
            removed += dropped
            self._write_grid_fill_limits(
                [spec for _, spec in rows if spec['is_row']])
            # Last of all, because a pre-mix adopts the row the lines above
            # have just written — and because a switch reads the history
            # those lines may have rebuilt.
            for was, now in plan['premix_renamed']:
                self.rename_premix(was, now)
            said = []
            for name, mode in plan['premix_made']:
                removed += self.make_premix(name, mode) or []
                said.append(name)
            for _, name, mode in plan['premix_mode']:
                removed += self.set_premix_mode(name, mode) or []
                said.append(name)
        finally:
            self._in_grid_apply = False
        return self._ingredient_grid_messages(
            added, changed, deleted + plan['premix_gone'], units, removed,
            round_before, worked_out, said)

    def _write_grid_formulas(self, rows):
        """The formula cells, written LAST — the names of the rows that
        newly have one, and whatever the writes cost the limits.

        Last, because a formula may name a row this same save adds, and a
        row is added after the rows that stay are written. Each cell goes
        through set_formula / clear_formula, the one door a formula is
        written through: the per-row refusals that door asks are held back
        for the length of a grid Save (`_in_grid_apply`), because the grid
        has already asked them over the finished grid, and everything the
        door owes the project as a whole — the re-encoded history, the open
        round, the total's own limit — happens there, once, for both
        callers.
        """
        new, removed = [], []
        for _, spec in rows:
            var = self._var_by_name(spec['name'])
            was = (str(var.get('formula') or ""), bool(var.get('balance')))
            now = (spec['formula'], spec['balance'])
            if was == now:
                continue
            if spec['formula']:
                removed += self.set_formula(spec['name'],
                                            spec['formula']) or []
                new.append(spec['name'])
            else:
                removed += self.clear_formula(spec['name']) or []
        return new, removed

    def _write_grid_fill_limits(self, specs):
        """The Fill to total row's own Lowest and Highest, as its two cells
        hold them — written after the formulas, because the row may have
        become the Fill to total row in this same save. A change retires
        the open round, as any changed range does."""
        for spec in specs:
            if not spec.get('balance') or spec.get('fill') is None:
                continue
            var = self._by_name().get(spec['name'])
            if var is None or not var.get('balance'):
                continue
            if self._fill_limits(var) == tuple(spec['fill']):
                continue          # the range it already had: nothing moves
            if tuple(spec['fill']) == (None, None):
                var.pop('fill_limits', None)
            else:
                var['fill_limits'] = list(spec['fill'])
            self._drop_pending_batch()
            self.save()

    def _write_ingredient_row(self, spec):
        """One row's answers, through the narrowest door that carries them.

        What comes back is WHAT moved — its unit, its supplier, everything
        else, or nothing — and the door is chosen by that, because the doors
        differ in what they cost. A changed range retires the open round;
        a unit does not (it is how a number is written, not the number), and
        a vendor printed on a sheet does not either. Routing every row
        through add_ingredient would have retired the round for a corrected
        SKU.
        """
        var = spec['var']
        name = spec['id'] or spec['name']
        if var is None:
            self._add_grid_row(spec, spec['name'])
            return {'other'}
        moved = _what_moved(self._row_state(var),
                            self._proposed_row_state(var, spec))
        if not moved:
            # Nothing about the question the model is being asked has moved,
            # so there is nothing for the default batch size, the limits or
            # the open round to answer for. This is also what lets a pure
            # rename keep the open round: rename_variable rewrites its rows
            # in place, where add_ingredient would retire it.
            return moved
        if 'other' in moved:
            if var.get('category', 'ingredient') != spec['category']:
                self.set_variable_type(name, spec['category'])
            self._add_grid_row(spec, name)
        elif 'unit' in moved:
            spec['_removed'] = self.set_variable_unit(name, spec['unit']) or []
        if 'supplier' in moved:
            var = self._var_by_name(name)
            var['vendor'], var['sku'] = spec['vendor'], spec['sku']
            self.save()
        return moved

    def _add_grid_row(self, spec, name):
        """The add path, which is also the edit path: re-adding a name the
        project already has updates its allowed amounts and its unit, so
        every consequence the screen owes fires exactly once."""
        if spec['category'] == 'process':
            self.add_process_parameter(
                name, spec['low'], spec['high'],
                # Only a baseline the reader moved is passed on: an
                # unchanged one is already where it belongs, and handing it
                # back would take the range-fixing path's exemption away.
                baseline=spec['baseline'] if spec['baseline_moved'] else None,
                unit=spec['unit'])
            return
        spec['_removed'] = self.add_ingredient(
            name, spec['low'], spec['high'], unit=spec['unit'],
            keep_lowest=True,
            baseline=spec['baseline'] if spec['baseline_moved'] else None) or []
        var = self._var_by_name(name)
        if (str(var.get('vendor', "")), str(var.get('sku', ""))) != (
                spec['vendor'], spec['sku']):
            var['vendor'], var['sku'] = spec['vendor'], spec['sku']
            self.save()

    def _proposed_row_state(self, var, spec):
        """What _row_state would say about this row once the grid is saved.
        A baseline the grid does not ask for is the one the row already
        carries."""
        if spec['baseline'] is None:
            baseline = var.get('_absent_value')
        elif (spec['category'] == 'ingredient'
              and float(spec['baseline']) == 0.0):
            baseline = None     # a Baseline of 0 clears, and stores nothing
        else:
            baseline = float(spec['baseline'])
        return (spec['name'], spec['category'],
                (float(spec['low']), float(spec['high'])), spec['unit'],
                spec['vendor'], spec['sku'], baseline,
                spec.get('formula_typed', spec['formula']), spec['balance'],
                spec.get('fill') if spec['balance'] else None)

    def _row_state(self, var):
        """Everything one row of the grid says about a variable, as one
        comparable value. None for a row that was not there before."""
        if var is None:
            return None
        return (var['name'], var.get('category', 'ingredient'),
                tuple(float(b) for b in var['bounds']), self._unit_of(var),
                str(var.get('vendor', "")), str(var.get('sku', "")),
                var.get('_absent_value'), str(var.get('formula') or ""),
                bool(var.get('balance')),
                self._fill_limits(var) if var.get('balance') else None)

    def _ingredient_grid_messages(self, added, changed, deleted, units,
                                  removed, round_before, worked_out=(),
                                  premixes=()):
        """One line per consequence, each said once however many rows caused
        it — which is the whole point of applying a grid in one go."""
        messages = []
        new_ingredients = [n for n in added if self._var_by_name(n).get(
            'category', 'ingredient') == 'ingredient']
        if added:
            line = wording.added(number_list(added))
            if new_ingredients and self.has_formulation_total():
                line += " " + wording.total_still_holds(
                    self.batch_total_text(self.formulation_total))
            messages.append(("success", line))
        if changed:
            messages.append(("success", wording.saved(number_list(changed))))
        for name in units:
            # Its own sentence, per row: nothing was converted and nothing
            # was rescored, and this is the only line that says so.
            var = self._var_by_name(name)
            messages.append(("success", wording.unit_changed(
                name, self._unit_of(var),
                var.get('category', 'ingredient') == 'ingredient')))
        if deleted:
            messages.append(("success", wording.deleted(number_list(deleted))))
        if new_ingredients and self.recipe_history:
            # Said of each new ingredient as it was made: none of it, or
            # the amount every formulation already made used.
            absent = [n for n in new_ingredients
                      if '_absent_value' not in self._var_by_name(n)]
            if absent:
                messages.append(("info", wording.formulations_contain_none_of(
                    number_list(absent))))
            for name in new_ingredients:
                var = self._var_by_name(name)
                if '_absent_value' in var:
                    messages.append(("info", wording.formulations_contain_baseline(
                        name, join_unit(wording.num(float(var['_absent_value'])),
                                        self._unit_of(var)))))
        if worked_out and self.recipe_history:
            # What was weighed is what was weighed: a formula arriving today
            # answers for the row from the next round on, and nothing it
            # says rewrites a formulation the bench already made.
            messages.append(("info", wording.formulations_keep_their_amounts(
                number_list(list(worked_out)), len(worked_out) > 1)))
        for name in premixes:
            # The one sentence the reader gets for saying how a pre-mix is
            # made: what the suggestions will vary, and what the bench does
            # with the answer. Said once, at the choice — and never as an
            # empty line, which is what a pre-mix with no parts yet answers.
            line = self.premix_consequence(name)
            if line:
                messages.append(("info", line))
        messages += self.limit_removed_messages(removed)
        if round_before is not None and self.pending_batch_no is None:
            messages.append(("info",
                             wording.batch_discarded_notice(round_before)))
        return messages

    def limit_removed_messages(self, removed):
        """Name every limit an edit has just emptied of meaning, one line
        each. It lives here rather than on the screen because four doors
        reach it — a unit set, a new default unit, a reloaded ingredient
        file and now a grid Save — and all four owe the same sentence."""
        messages = []
        for qc in removed or []:
            if 'metric' in qc:
                # A property limit is an average over the amounts, so it is
                # the ingredients as a whole that stopped sharing a unit.
                messages.append(("warning",
                                 wording.property_limit_removed(qc['metric'])))
            elif qc.get('source') == 'formulation_total':
                total_text = join_unit(wording.num(float(qc.get('total'))),
                                       qc.get('unit') or "")
                messages.append((
                    "warning",
                    wording.formulation_total_gone_unit(total_text)
                    if qc.get('reason') == 'unit'
                    else wording.formulation_total_gone_unreachable(
                        total_text)))
            elif qc.get('reason') == 'percent_unreachable':
                messages.append((
                    "warning",
                    wording.quantity_limit_removed_percent_unreachable(
                        self.limit_label(qc),
                        self.batch_total_text(self.formulation_total))))
            elif qc.get('reason') == 'no_default':
                # The default itself is gone by the time this is read —
                # cleared on purpose, or blanked by a unit split or by
                # amounts that no longer reach it — so there is nothing
                # left for a percent limit to be a percent OF.
                messages.append(("warning", wording.percent_limit_removed(
                    self.limit_label(qc))))
            elif qc.get('reason') == 'missing':
                gone = qc.get('missing') or []
                many = len(gone) > 1
                messages.append(("warning",
                                 wording.quantity_limit_removed_missing(
                                     self.limit_label(qc),
                                     wording.no_longer_ingredients(
                                         number_list(gone) if many else gone[0],
                                         many))))
            else:
                messages.append((
                    "warning", wording.quantity_limit_removed_unit_mismatch(
                        self.limit_label(qc))))
        return messages

    def set_variable_type(self, name, category):
        """Move one row between Ingredient and Process setting.

        Allowed only while nothing has been recorded. A name is the key every
        formulation's amounts are filed under, and an ingredient's column is
        a mass where a setting's is a temperature: swapping them under a
        history would rewrite bakes nobody made. With no history there is
        nothing to rewrite, so the row simply changes its mind — and the
        amount limits are pruned, because a setting is in no sum.
        """
        var = self._var_by_name(name)
        if var.get('category', 'ingredient') == category:
            return []
        if self.X_history:
            raise ValueError(wording.type_locked(_kind_label(var)))
        var['category'] = category
        if category == 'process':
            var.pop('vendor', None)
            var.pop('sku', None)
            self.ingredient_properties.pop(name, None)
            var['unit'] = str(var.get('unit') or "")
        else:
            var.setdefault('vendor', "")
            var.setdefault('sku', "")
        removed = self.prune_amount_limits()
        self._drop_pending_batch()
        self.save()
        return removed

    # -- the measurements grid ------------------------------------------ #

    def set_shares(self, shares):
        """Say what each measurement is worth out of 100, and derive the
        importances from that (spec 1.3).

        The shares ARE the importances. They are scaled proportionally so
        the column adds up to 100 — the reader is typing into a column whose
        sum they can see, and a column of 30, 30, 30 has to mean something —
        and that sum, 100, is then the ceiling every overall score is
        written against: a formulation that hits every goal scores 100, and
        one that is most of the way there reads 88 of 100.

        One scale, everywhere: no second number behind the column, and
        nothing on screen the reader did not type. `True` comes back when
        the scaling moved what was handed in, which is what the caption
        under the grid is about.
        """
        if not self.objectives:
            return False
        values = {}
        for obj in self.objectives:
            value = shares.get(obj['name'])
            if value is None or float(value) <= 0:
                raise ValueError(wording.SHARE_REQUIRED_ERROR)
            values[obj['name']] = float(value)
        total = sum(values.values())
        rebalanced = abs(total - 100.0) > 1e-9
        for obj in self.objectives:
            obj['weight'] = values[obj['name']]
        self._shares_to_100()
        self._recompute_utilities()
        self.save()
        return rebalanced

    def preview_measurement_shares(self, frame):
        """Return the saved whole-percent shares without changing or saving the project."""
        errors, plan = self._plan_measurement_grid(frame)
        if errors:
            return None
        rows = plan['rows']
        stored = self.share_percents()
        typed = {spec['name']: spec['share_of_score'] for _, spec in rows}
        was_called = {spec['name']: spec['id'] or spec['name'] for _, spec in rows}
        moved = {name for name, share in typed.items()
                 if was_called[name] not in stored
                 or abs(stored[was_called[name]] - share) > SHARE_TOLERANCE}
        was_showing = {name: float(stored.get(old, 0)) for name, old in was_called.items()}
        weights = self._rebalanced_shares(typed, moved, was_showing)
        # Preserve saved row order for rounding ties, including renamed rows.
        by_id = {spec['id']: spec for _, spec in rows if spec['obj'] is not None}
        ordered = [by_id[obj['name']] for obj in self.objectives if obj['name'] in by_id]
        ordered += [spec for _, spec in rows if spec['obj'] is None]
        preview = copy.copy(self)
        preview.objectives = [{'name': spec['name'], 'weight': weights[spec['name']]} for spec in ordered]
        return preview.share_percents()

    def apply_measurement_grid(self, frame, archive=None):
        """Write the measurements grid to the project. The same contract as
        apply_ingredient_grid: `(errors, messages)`, and nothing is written
        while there is an error.

        `archive` is called once, after the grid reads clean and before the
        first write, when this save would take something away — a deleted
        measurement, or a change that recalculates every overall score
        already stored. It is the screen's own "keep a copy first", handed
        in rather than asked for, so the grid is read ONCE per save: asking
        the model whether it would rescore and then telling it to save
        planned the whole thing twice, and the second plan is the one that
        counts. Anything it raises comes back out before a word is
        written."""
        errors, plan = self._plan_measurement_grid(frame)
        if errors:
            return errors, []
        if archive is not None and (plan['deleted']
                                    or (self.Y_history
                                        and self._plan_rescores(plan))):
            archive()
        return [], self._apply_measurement_plan(plan)

    def _plan_rescores(self, plan):
        if plan['deleted'] or any(spec['obj'] is None
                                  for _, spec in plan['rows']):
            return True
        stored = self.share_percents()
        for _, spec in plan['rows']:
            if _objective_scoring_state(spec['obj']) != (
                    spec['goal'],
                    None if spec['target'] is None else float(spec['target']),
                    float(spec['min_val']), float(spec['max_val'])):
                return True
            # Under the name it is filed under today: a rename moves the
            # results with it, so it recalculates nothing.
            if abs(float(stored.get(spec['id'] or spec['name'], 0))
                   - float(spec['share_of_score'])) > SHARE_TOLERANCE:
                return True
        return False

    def _plan_measurement_grid(self, frame):
        errors, rows, seen = [], [], {}
        by_id = {o['name']: o for o in self.objectives}
        ids_used = set()
        for row_no, row in _grid_rows(frame):
            if _row_is_blank(row):
                continue
            spec, trouble = self._read_measurement_row(row, by_id, ids_used)
            if trouble:
                errors.append((row_no, trouble))
                continue
            twin = seen.get(spec['name'].lower())
            if twin is not None:
                # Blamed on the row that moved, as on the grid above: the
                # reader typed into one of the two, and asking them to fix
                # the other is asking them to fix a row they never touched.
                blamed = (twin if _row_moved(twin[1]) and not _row_moved(spec)
                          else (row_no, spec))
                errors.append((blamed[0], wording.NAME_ON_TWO_ROWS))
                continue
            seen[spec['name'].lower()] = (row_no, spec)
            rows.append((row_no, spec))
        if errors:
            return errors, None
        # An ingredient or a property is not on this grid and cannot move
        # under it; another MEASUREMENT can, so a name one row is giving up
        # in this same save is free for the next row to take.
        for row_no, spec in rows:
            try:
                self._name_is_free_of_variables(spec['name'])
                self._name_is_free_of_properties(spec['name'])
            except ValueError as e:
                errors.append((row_no, str(e)))
        if errors:
            return errors, None
        deleted = [o['name'] for o in self.measurements_by_importance()
                   if o['name'] not in ids_used]
        # ...which the write order has to make true: a rename onto a name
        # another row is still wearing is refused by the model, so the
        # renames go in an order that frees each name before it is taken.
        order, stuck = _rename_order(rows)
        if stuck is not None:
            return [(stuck[0], wording.MEASUREMENT_EXISTS_ERROR)], None
        return [], {'rows': rows, 'deleted': deleted, 'rename_order': order}

    def _read_measurement_row(self, row, by_id, ids_used):
        row_id = _text_cell(row, GRID_ID)
        obj = by_id.get(row_id)
        if obj is not None:
            ids_used.add(row_id)
        name = _text_cell(row, wording.MEASUREMENT_COLUMN)
        if not name:
            return None, wording.NAME_REQUIRED_ERROR
        if obj is not None and name != obj['name']:
            # A name typed over another is a rename of THAT measurement:
            # every result already recorded is filed under it, and
            # rename_objective moves them together. Asked here, without
            # writing, so a name that is taken refuses the whole save — but
            # not against the OTHER measurements, which are this grid's own
            # rows and may be giving the name up in this same save. The
            # grid's pass over its finished names catches a real collision.
            if is_reserved_name(name):
                return None, _reserved_name_message(name)
            try:
                self._name_is_free_of_variables(name)
                self._name_is_free_of_properties(name)
            except ValueError as e:
                return None, str(e)
        goal_label = _text_cell(row, wording.GOAL_LABEL)
        goal = next((k for k, v in wording.GOAL_LABELS.items()
                     if v == goal_label), goal_label or 'max')
        low, low_ok = _number_cell(row, wording.LOWEST_MEASURABLE_LABEL)
        high, high_ok = _number_cell(row, wording.HIGHEST_MEASURABLE_LABEL)
        if not low_ok or not high_ok or low is None or high is None:
            return None, _number_cells_refusal(
                row, (wording.LOWEST_MEASURABLE_LABEL,
                      wording.HIGHEST_MEASURABLE_LABEL))
        if low >= high:
            return None, wording.scale_ends_error(low, high)
        target, target_ok = _number_cell(row, wording.TARGET_LABEL)
        if not target_ok:
            return None, _number_cells_refusal(row, (wording.TARGET_LABEL,))
        if goal == 'target':
            if target is None:
                return None, TARGET_REQUIRED_ERROR
            if not (low <= target <= high):
                return None, _target_outside_message(target, low, high)
        share, share_ok = _number_cell(row, wording.SHARE_COLUMN)
        if not share_ok:
            return None, _number_cells_refusal(row, (wording.SHARE_COLUMN,))
        if share is None:
            return None, wording.SHARE_REQUIRED_ERROR
        if share <= 0:
            return None, wording.share_not_above_zero(share)
        return {
            'obj': obj, 'id': row_id if obj is not None else None,
            'name': name, 'goal': goal,
            'target': target if goal == 'target' else None,
            'min_val': low, 'max_val': high,
            'unit': _text_cell(row, wording.UNIT_LABEL),
            # Spelled out: a bare 'share' literal is a column header the
            # vocabulary guard refuses, and the guard is right to — the
            # column is "Share of score", never "Share".
            'share_of_score': share,
        }, None

    def _apply_measurement_plan(self, plan):
        messages, rows, deleted = [], plan['rows'], plan['deleted']
        # What the grid was SHOWING before this save: the basis both for
        # which shares the reader moved and for how far the rest give way.
        stored_shares = self.share_percents()
        rescored = self._plan_rescores(plan)
        # 05 N1: a deleted measurement takes its typed results on the open
        # Round with it, and only those; said, never silent.
        lost = {name: sum(name in d.get('results', {})
                          for d in self.result_drafts.values())
                for name in deleted}
        lost = {name: n for name, n in lost.items() if n}
        for name in deleted:
            self.remove_objective(name)
        added, changed = [], []
        by_row = dict(rows)
        # The rows that stay, in an order that frees a name before it is
        # taken; then the new ones, which can then take a name a rename has
        # just given up. The same order the ingredients grid keeps, and for
        # the same reason.
        for row_no in plan['rename_order']:
            spec = by_row[row_no]
            obj = spec['obj']
            # Everything here acts on the row as it is filed TODAY; the
            # rename follows, once it has gone through.
            before = _objective_state(obj)
            self.update_objective(spec['id'], goal=spec['goal'],
                                  target=spec['target'],
                                  min_val=spec['min_val'],
                                  max_val=spec['max_val'], unit=spec['unit'])
            moved_name = spec['id'] != spec['name']
            if moved_name:
                self.rename_objective(spec['id'], spec['name'])
            if moved_name or before != _objective_state(obj):
                changed.append(spec['name'])
        for _, spec in rows:
            if spec['obj'] is not None:
                continue
            self.add_objective(spec['name'], 1.0, spec['goal'],
                               target=spec['target'],
                               min_val=spec['min_val'],
                               max_val=spec['max_val'], unit=spec['unit'])
            added.append(spec['name'])
        typed = {spec['name']: spec['share_of_score'] for _, spec in rows}
        # A renamed row is the same row: its share is compared against what
        # it was showing under its old name, not read as a new one.
        was_called = {spec['name']: (spec['id'] or spec['name'])
                      for _, spec in rows}
        if typed:
            # A row the reader typed a share into is one they have
            # answered — and a row they have just added is always one of
            # those, because there was nothing there to leave alone.
            moved = {name for name, share in typed.items()
                     if was_called[name] not in stored_shares
                     or abs(stored_shares[was_called[name]] - share)
                     > SHARE_TOLERANCE}
            # Keyed by the name each row wears NOW, because that is how
            # `typed` is keyed; a renamed row keeps the share it was
            # showing under its old name.
            was_showing = {name: float(stored_shares.get(old, 0.0))
                           for name, old in was_called.items()}
            # Final review M-7: only a share typed (a row added is one)
            # writes the column. Written back untouched, the tenths on
            # screen replaced the weights stored (33.333 each became 33.4 /
            # 33.3 / 33.3) and every Overall score moved, unannounced, under
            # the suggestions. A row deleted alone writes nothing either
            # (last-fix review R-2): remove_objective has already brought
            # the rest to 100 in proportion, so equal rows stay equal.
            if moved:
                self.set_shares(self._rebalanced_shares(typed, moved,
                                                        was_showing))
            final = self.share_percents()
            if _shares_moved(typed, final):
                # Named, not counted: the reader typed one number and two
                # other rows moved, and a line that said only "Shares
                # adjusted" left them to find out which — in a toast.
                gave_way = [wording.share_adjusted_to(name,
                                                      self.share_text(name))
                            for name in typed
                            if name not in moved
                            and abs(final.get(name, 0.0)
                                    - was_showing.get(name, 0.0)) >= 0.5]
                # Every share typed and none left to give way: all of them
                # moved, so the line says what each one is now.
                scaled = ", ".join(
                    f"{name} " + wording.decimal_mark(
                        f"{final.get(name, 0.0):.1f}".removesuffix(".0"))
                    for name in typed)
                messages.append(("info",
                                 wording.shares_rebalanced(
                                     number_list(gave_way))
                                 if gave_way
                                 else wording.shares_scaled(scaled)))
            # A share moved is a row saved: without this a save that changed
            # nothing but the column of shares had no green line at all, and
            # the sentences that ride on it — the rescore, the best moving,
            # the copy — had nowhere to land.
            changed += [n for n in moved
                        if n not in changed and n not in added]
        if added:
            messages.append(("success", wording.added(number_list(added))))
        if changed:
            messages.append(("success", wording.saved(number_list(changed))))
        if deleted:
            messages.append(("success", wording.measurement_deleted(
                number_list(deleted))))
        if lost:
            messages.append(("info", wording.typed_results_deleted(
                number_list(list(lost)), sum(lost.values()),
                self.pending_batch_no, many=len(lost) > 1)))
        if rescored and self.Y_history:
            # Said once, on the last green line, whatever mix of edits
            # caused it: a rescore is one thing that happened, not four.
            green = [i for i, (kind, _) in enumerate(messages)
                     if kind == "success"]
            if green:
                kind, line = messages[green[-1]]
                messages[green[-1]] = (kind, line + wording.RECALCULATED_SUFFIX)
        return messages

    def _rebalanced_shares(self, typed, moved, stored):
        """What the column should hold once the reader has moved part of it.

        A share they typed is an answer and is kept; the rest give way
        proportionally to make room for it, which is what "rebalances the
        others" means with more than two rows on the grid. When everything
        moved — or when what moved already asks for 100 or more — there is
        nothing left to give way, and the whole column is scaled instead.

        `stored` is what the grid was SHOWING before this save, taken by
        the caller before a word was written. Read off the project instead,
        it would be the column contaminated by the placeholder weight of a
        row this same save has already added: two rows at 50 % each plus a
        new row at 20 came out 41 / 39 / 20, and the reader watched two
        identical rows separate in the one column whose point is that they
        can add it up.
        """
        others = [n for n in typed if n not in moved]
        kept = sum(typed[n] for n in moved)
        if not moved or not others or kept >= 100:
            return dict(typed)
        pool = sum(max(float(stored.get(n, 0.0)), 0.0) for n in others)
        remainder = 100.0 - kept
        out = {n: float(typed[n]) for n in moved}
        for n in others:
            out[n] = (remainder * float(stored.get(n, 0.0)) / pool if pool
                      else remainder / len(others))
        if any(v <= 0 for v in out.values()):
            return dict(typed)
        return out

    # -- the properties grid -------------------------------------------- #
    #
    #  Rows are the ingredients, columns are the properties, and a cell is
    #  that ingredient's figure for that property per 100 g. It is the third
    #  grid on tab 1 and the smallest: it has no rows of its own to add or
    #  delete (the ingredients grid above owns the rows, and `Add a property`
    #  owns the columns), so there is nothing here to confirm and no
    #  deletion to keep a copy before.
    # ------------------------------------------------------------------ #

    def property_grid_frame(self):
        """What the properties grid opens holding.

        No hidden `_id`: a row of this grid is a name the grid cannot
        rename, add or take away, so its name IS its identity. An empty cell
        is a name with no figure, which is not the same as a 0 — the
        caption above the grid says what the app does with one. A portioned
        pre-mix's own row holds no figure of its own, so its PARTS are the
        rows here instead (property_grid_names) — the pre-mix's own figure
        is the roll-up property_value already answers for it.
        """
        key = wording.PROPERTIES_ROW_COLUMN
        # A property that arrived as a CSV column may be called anything at
        # all, the row column's own label included; two columns of one name
        # is a frame nothing can read a cell out of. `add_property` refuses
        # the name (it is reserved), so this only ever catches a file.
        properties = self.grid_properties()
        data = []
        for name in self.property_grid_names():
            row = {key: name}
            for prop in properties:
                row[prop] = (float(self.property_value(name, prop))
                             if self.has_property_value(name, prop)
                             else None)
            data.append(row)
        return _grid_frame(data, [key] + properties)

    def apply_property_grid(self, frame):
        """Write the properties grid. `(errors, messages)`, and while there
        is an error NOTHING has been written — the same contract the two
        grids above keep.

        Every figure goes through `set_property_value`, and only the cells
        that actually moved do: the door is what keeps a property's stored
        capitalisation and what a cleared cell means, and writing every cell
        of an eight-by-six grid on every save would save the project
        forty-eight times to change one number.
        """
        key = wording.PROPERTIES_ROW_COLUMN
        properties = self.grid_properties()
        known = set(self.property_grid_names())
        errors, writes = [], []
        for row_no, row in _grid_rows(frame):
            name = _text_cell(row, key)
            if not name:
                continue                  # the editor's own empty line
            if name not in known:
                errors.append((row_no, wording.no_such_ingredient(name)))
                continue
            for prop in properties:
                value, is_number = _number_cell(row, prop)
                if not is_number:
                    errors.append((row_no,
                                   wording.property_not_a_number(prop)))
                    continue
                writes.append((name, prop, value))
        if errors:
            return errors, []
        moved = False
        for name, prop, value in writes:
            stored = (self.property_value(name, prop)
                      if self.has_property_value(name, prop) else None)
            if stored is None and value is None:
                continue
            if (stored is not None and value is not None
                    and abs(stored - value) < 1e-9):
                continue
            self.set_property_value(name, prop, value)
            moved = True
        if not moved:
            return [], []
        return [], [("success", wording.PROPERTIES_SAVED)]

    def set_bo_config(self, spec):
        """Set expert-selected BO hyperparameters (arm 3). Pass None/{} for the
        library defaults (arm 1). Chosen once at project start, not per iteration."""
        self.bo_config = validate_bo_config(spec)
        self.save()

    def fork(self, new_project_name):
        """Branch the current state into a new project, saved under a new name.
        Used to split one run into adaptive vs non-adaptive at the first re-query:
        both share an identical pre-fork history."""
        clone = FoodOptimizer(new_project_name, storage=self.storage)
        state = self.export_json()
        state['project_name'] = new_project_name
        clone.import_json(state)
        clone.screening_model = None
        clone.save()
        return clone

    def export_trajectory(self):
        """Human-readable optimization trajectory for an expert re-query (adaptive
        arm). The app appends the 'available to add' pool (full CSV minus active)."""
        if not self.Y_history:
            return "No formulations recorded yet."
        # Deliberately the pre-0.8.0-review rule, not best_index(): the
        # highest score among formulations with all their results, scored-
        # without ones included. This text feeds the adaptive expert, which
        # is on the suggestion side, and the owner's rule is that nothing
        # there changes (review fixes, Task 1, M-3).
        full = [i for i in range(len(self.Y_history)) if self.fully_measured(i)]
        best_i = int(max(full, key=lambda i: self.Y_history[i])) if full else None
        active = [v['name'] for v in self.varying_variables()]
        inactive = [
            f"{v['name']} (fixed at {self._fixed_value(v):.3g})"
            for v in self.fixed_variables()
        ]
        all_names = [v['name'] for v in self.variables]
        lines = [f"In play ({len(active)}): {', '.join(active)}"]
        if inactive:
            lines.append(f"Fixed ({len(inactive)}): {', '.join(inactive)}")
        lines.append("")
        for i, y in enumerate(self.Y_history):
            rec = self.recipe_history[i] if i < len(self.recipe_history) else {}
            # Show every variable that was actually used, including ones
            # since fixed, so the expert can see what it contributed.
            comp = ", ".join(f"{k}={rec[k]:.3g}" for k in all_names if rec.get(k))
            res = self.results_history[i] if i < len(self.results_history) else {}
            attrs = ", ".join(f"{k}={v:.3g}" for k, v in res.items())
            mark = "*" if i == best_i else " "
            waiting = self.waiting_on(i)
            score = (f"score {y:.3f}" if self.fully_measured(i)
                     else f"waiting for {', '.join(waiting) or 'results'}")
            lines.append(
                f"{mark} Formulation {self.formulation_ids[i]}: {score} | "
                f"{comp} | results: {attrs}"
            )
        return "\n".join(lines)

    def _build_gp(self, train_X_norm, train_Y, dim, input_tf):
        """Build the GP. With bo_config == None this is byte-identical to the
        original default GP; a config swaps in the expert's kernel/noise."""
        cfg = getattr(self, 'bo_config', None)
        if not cfg:
            return SingleTaskGP(
                train_X_norm, train_Y,
                outcome_transform=Standardize(m=1), input_transform=input_tf,
            )
        kwargs = dict(
            outcome_transform=Standardize(m=1), input_transform=input_tf,
            covar_module=_build_covar(cfg, dim),
        )
        if cfg.get('noise') == 'fixed_tiny':
            yvar = float(max(1e-8, 1e-6 * (train_Y.var().item() + 1e-12)))
            return SingleTaskGP(
                train_X_norm, train_Y,
                train_Yvar=torch.full_like(train_Y, yvar), **kwargs,
            )
        gp = SingleTaskGP(train_X_norm, train_Y, **kwargs)
        if cfg.get('noise') == 'low':
            gp.likelihood.noise_covar.register_prior(
                'noise_prior', GammaPrior(1.1, 50.0), 'raw_noise',
            )
        return gp

    def _build_acqf(self, gp, train_X_norm, train_Y):
        cfg = getattr(self, 'bo_config', None)
        acq = (cfg or {}).get('acquisition', 'qlognei')
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([512]))
        if acq == 'qlogei':
            return qLogExpectedImprovement(
                model=gp, best_f=float(train_Y.max().item()), sampler=sampler,
            )
        if acq == 'qucb':
            return qUpperConfidenceBound(model=gp, beta=0.2, sampler=sampler)
        return qLogNoisyExpectedImprovement(
            model=gp, X_baseline=train_X_norm, sampler=sampler,
        )

    # ------------------------------------------------------------------ #
    #  Persistence: Save / Load / Export / Import
    # ------------------------------------------------------------------ #

    def save(self):
        # Delegates to the storage backend. StorageError (a cloud backend
        # failure) is swallowed into save_error so the user's in-memory work
        # survives; the app shows it as a banner. Local I/O errors propagate.
        self.set_aside = self._live_set_aside()
        try:
            self.storage.save(self.project_name, self.export_json())
        except StorageError as e:
            self.save_error = str(e)
        else:
            self.save_error = None
            self.last_saved_at = datetime.now().astimezone()

    def load(self):
        """Load the project via the storage backend. Sets self.load_error to a
        plain-language message on failure instead of silently producing a
        blank project. Returns True on success, False on failure."""
        self.load_error = None
        try:
            state = self.storage.load(self.project_name)
        except StorageError as e:
            self.load_error = str(e)
            return False
        if state is None:
            self.load_error = wording.project_not_found(self.project_name)
            return False
        try:
            self.import_json(state)
        except Exception:
            self.load_error = wording.project_file_damaged(self.project_name)
            return False
        # Re-save only when the file is behind the current CLASS_VERSION, so an
        # older JSON file is brought up to date once. Up-to-date files are not
        # rewritten: rewriting on every open would bump the mtime and make
        # other open windows see a false conflict. Legacy pickle files are no
        # longer readable (LocalStorage.load refuses them).
        _ver = state.get('CLASS_VERSION', 0)
        if not isinstance(_ver, int):
            _ver = 0
        if self.storage.persist_after_load and _ver < self.CLASS_VERSION:
            self.save()
        return True

    def export_json(self):
        """Export full project state as a JSON-serializable dict."""

        def _make_serializable(obj):
            if isinstance(obj, tuple):
                return list(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        state = {
            'project_name': self.project_name,
            'variables': self.variables,
            'objectives': self.objectives,
            # The pre-mixes, with the round numbers their stored make-ups
            # are filed under written as text: a JSON object's key is a
            # string, and import_json reads them back whole.
            'premixes': {
                str(group): {
                    'mode': str(premix.get('mode', PREMIX_PORTIONED)),
                    'smallest': premix.get('smallest'),
                    'parts': [dict(part) for part in premix.get('parts', [])],
                    'versions': {
                        str(round_no): [dict(part) for part in parts]
                        for round_no, parts
                        in (premix.get('versions') or {}).items()},
                }
                for group, premix in (getattr(self, 'premixes', None)
                                      or {}).items()},
            'ingredient_properties': self.ingredient_properties,
            'property_names': getattr(self, 'property_names', None) or [],
            'constraints': self.constraints,
            'quantity_constraints': self.quantity_constraints,
            'robust': self.robust,
            'X_history': self.X_history,
            'Y_history': self.Y_history,
            'recipe_history': self.recipe_history,
            'results_history': self.results_history,
            'timestamps_history': self.timestamps_history,
            'formulation_ids': self.formulation_ids,
            'batch_history': self.batch_history,
            'notes_history': self.notes_history,
            'skipped': self.skipped,
            'set_aside': self._live_set_aside(),
            'next_formulation_no': self.next_formulation_no,
            'next_batch_number': self.next_batch_number,
            'sobol_seed': getattr(self, 'sobol_seed', None),
            'pending_batch_no': self.pending_batch_no,
            'pending_batch_created': self.pending_batch_created,
            'pending_batch_discarded': self.pending_batch_discarded,
            'pending_batch_total': getattr(self, 'pending_batch_total', None),
            'formulation_total': getattr(self, 'formulation_total', None),
            # Round number -> {ingredient: the lot it was weighed from}.
            'lots': {str(k): {str(i): str(v) for i, v in (row or {}).items()}
                     for k, row in (getattr(self, 'lots', None) or {}).items()},
            # A None value is kept: it is this batch's own record that it
            # was made as generated, which is not the same as no record.
            'batch_totals': {str(k): (None if v is None else float(v))
                             for k, v in self._batch_totals().items()},
            # 0.8.0 BO views: display metadata (review B1, B4).
            'batch_generated_totals': {
                str(k): {str(n): float(t) for n, t in (v or {}).items()}
                for k, v in self._generated_totals().items()},
            'round_generation': {str(k): dict(v)
                                 for k, v in self.generation_records().items()},
            'amount_unit': self.amount_unit,
            'targets_source': getattr(self, 'targets_source', "") or "",
            'bench_records': getattr(self, 'bench_records', {}),
            'custom_records': custom_records.state(self),
            'recorded_fields': {name: self.records(name)
                                for name in RECORD_FIELDS},
            'method': getattr(self, 'method', "") or "",
            'pending_batch': self.pending_batch,
            'result_drafts': self.result_drafts,
            'bo_config': self.bo_config,
            'CLASS_VERSION': self.CLASS_VERSION,
        }
        # Final demo (B5): written only when set, so a project at the
        # assumed 1 point saves exactly as before.
        if getattr(self, 'tasting_noise', None) is not None:
            state['tasting_noise'] = float(self.tasting_noise)
        # Written only when there are some, so a project that never dropped
        # a suggestion saves exactly as before.
        if self._retired():
            state['retired_suggestions'] = [dict(r) for r in self._retired()]
        return json.loads(json.dumps(state, default=_make_serializable))

    @staticmethod
    def validate_state(state):
        """Check a backup dict before importing it. Returns a summary dict
        (name, experiments, ingredients, version) or raises ValueError with a
        message suitable for the UI. import_json assigns attributes one by
        one, so validating first is what keeps a bad file from leaving the
        optimizer half-mutated."""
        bad = wording.NOT_A_COPY
        if not isinstance(state, dict):
            raise ValueError(bad)
        required = {
            'variables': list, 'objectives': list,
            'recipe_history': list, 'results_history': list,
        }
        if not all(k in state for k in required):
            raise ValueError(bad)
        for key, typ in required.items():
            if not isinstance(state[key], typ):
                raise _damaged(f"'{key}' section has the wrong shape")
        for key in ('variables', 'objectives'):
            for item in state[key]:
                if not isinstance(item, dict) or not isinstance(item.get('name'), str):
                    raise _damaged(f"'{key}' section has the wrong shape")
        # 0.8.0: the formulations a measurement does not apply to. Absent on
        # an older file (import_json works it out); present, it is a list of
        # whole numbers or the copy is refused before anything moves.
        key = 'objectives'
        for item in state[key]:
            not_for = item.get('not_for', [])
            if not isinstance(not_for, list) or not all(
                    isinstance(n, int) and not isinstance(n, bool)
                    for n in not_for):
                raise _damaged(f"'{key}' section has the wrong shape")
        # A row worked out from the others carries the text as it was typed
        # and, for the one row that takes whatever is left of the batch
        # size, a flag. import_json reads both straight back into the search
        # vector, so a copy that holds anything else is refused here.
        balanced = []
        copy_names = [item['name'] for item in state['variables']]
        for item in state['variables']:
            if not isinstance(item.get('formula', ""), str):
                raise _damaged("'variables' section has the wrong shape")
            if not isinstance(item.get('balance', False), bool):
                raise _damaged("'variables' section has the wrong shape")
            limits = item.get('fill_limits')
            if limits is not None and not (
                    isinstance(limits, list) and len(limits) == 2
                    and all(b is None or (isinstance(b, (int, float))
                                          and not isinstance(b, bool)
                                          and math.isfinite(b))
                            for b in limits)):
                raise _damaged("'variables' section has the wrong shape")
            if item.get('balance'):
                balanced.append(item['name'])
            # Readable, not just a string: every screen that draws the grid
            # asks the parser what this cell means, and ui_setup calls
            # worked_out_captions BEFORE it draws the Save button. A copy
            # holding '= Nonexistent' rendered the grid, raised under it,
            # and left the reader with no Save to edit their way out with.
            if item.get('formula'):
                try:
                    parse_formula(item['formula'],
                                  [n for n in copy_names if n != item['name']],
                                  True)
                except FormulaError:
                    raise _damaged("'variables' section has the wrong shape")
        if len(balanced) > 1:
            raise ValueError(wording.COPY_TWO_BALANCE_ROWS)
        for key in ('recipe_history', 'results_history'):
            for item in state[key]:
                if not isinstance(item, dict):
                    raise _damaged(f"'{key}' section has the wrong shape")
        # An amount limit's own 'percent' block is optional (0.5.0 wave 2,
        # task 5) — a limit written as a % of batch size rather than a
        # plain amount — but a present one must carry only its own three
        # numbers-or-None. A malformed one would divide the wrong thing by
        # the batch size on the very first render.
        for qc in state.get('quantity_constraints') or []:
            if not isinstance(qc, dict):
                raise _damaged("'quantity_constraints' section has the "
                               "wrong shape")
            # Exactly is the same kind of number as the two beside it, and
            # limit_text prints it with a 'g' format code: a copy holding
            # 'twelve' raised on every render of the Limits section and of
            # the Set-up sheet.
            exactly = qc.get('exactly')
            if exactly is not None and (isinstance(exactly, bool)
                                        or not isinstance(exactly,
                                                          (int, float))):
                raise _damaged("'quantity_constraints' section has the "
                               "wrong shape")
            percent = qc.get('percent')
            if percent is None:
                continue
            if (not isinstance(percent, dict)
                    or set(percent) - {'min', 'max', 'exactly'}
                    or not all(v is None or (isinstance(v, (int, float))
                                             and not isinstance(v, bool))
                              for v in percent.values())):
                raise _damaged("'quantity_constraints' section has the "
                               "wrong shape")
        version = state.get('CLASS_VERSION')
        if not isinstance(version, int):
            raise ValueError(bad)
        if version > FoodOptimizer.CLASS_VERSION:
            raise ValueError(wording.COPY_FROM_A_NEWER_VERSION)
        if len(state['recipe_history']) != len(state['results_history']):
            raise _damaged("formulations and results differ in count")
        # The 0.3.0 identity lists. They are optional (a 0.2.x file has none),
        # but a present-and-malformed one must be refused here: import_json
        # assigns attributes one by one, so a TypeError raised halfway through
        # would leave the optimizer wearing half of a bad backup.
        def _whole(x):
            return isinstance(x, int) and not isinstance(x, bool)

        def _as_int(x):
            """A JSON object's key is a string; 'two' is not a batch number."""
            try:
                return int(x)
            except (TypeError, ValueError):
                return None

        def _number(x):
            """A formulation number: whole and at least 1. This app has never
            issued a 0 or a −1, and a row numbered −1 renders as
            'Formulation -1' for ever after."""
            return _whole(x) and x >= 1

        def _left_out(x):
            """A left-out formulation carries its number, its batch, its
            amounts and its note. history_frame reads all four on every
            render, so one missing key would load, save, and then break the
            All formulations table for good."""
            return (isinstance(x, dict)
                    and _number(x.get('formulation'))
                    and (x.get(ROUND_FIELD) is None
                         or _whole(x.get(ROUND_FIELD)))
                    and isinstance(x.get('recipe'), dict)
                    and isinstance(x.get('note', ""), str))

        identity = {
            'formulation_ids': _number,
            'batch_history': lambda x: x is None or _whole(x),
            # None is accepted as an ELEMENT: import_json coerces it to "",
            # so an older or hand-edited backup with a blank note restores.
            'notes_history': lambda x: x is None or isinstance(x, str),
            'skipped': _left_out,
            'set_aside': _number,
            # A suggestion dropped without a record: its amounts, by name.
            'retired_suggestions': lambda x: isinstance(x, dict),
        }
        for key, ok in identity.items():
            if key not in state:
                continue
            # A section that is present but null is refused, not skipped:
            # import_json iterates it and would raise a TypeError halfway
            # through, leaving the optimizer wearing half of a bad backup.
            if not isinstance(state[key], list) or not all(ok(i) for i in state[key]):
                raise _damaged(f"'{key}' section has the wrong shape")
        if state.get('next_formulation_no') is not None and not _whole(
                state['next_formulation_no']):
            raise _damaged("'next_formulation_no' section has the wrong shape")
        # The pre-mixes. import_json reads them straight back into the
        # flat list of amounts, so a copy that holds a pre-mix made a way
        # this app does not know, a share that is not a number, a part
        # with no name or a make-up filed under something that is not a
        # round number is refused at the door rather than halfway through
        # a restore.
        premixes = state.get('premixes')
        if premixes is not None and not isinstance(premixes, dict):
            raise _damaged("'premixes' section has the wrong shape")
        # One name, one thing — the rule every other name in the project
        # keeps. A pre-mix heads a column of the same tables a measurement
        # and a property do.
        spoken_for = {str(o['name']).strip().lower() for o in state['objectives']
                      if isinstance(o.get('name'), str)}
        spoken_for |= {str(n).strip().lower()
                       for n in (state.get('property_names') or [])
                       if isinstance(n, str)}
        for values in (state.get('ingredient_properties') or {}).values():
            if isinstance(values, dict):
                spoken_for |= {str(m).strip().lower() for m in values}
        for group, premix in (premixes or {}).items():
            if (not isinstance(group, str) or not group.strip()
                    or not isinstance(premix, dict)
                    or premix.get('mode') not in PREMIX_MODES):
                raise _damaged("'premixes' section has the wrong shape")
            if group.strip().lower() in spoken_for:
                raise _damaged("a pre-mix and a measurement or a property "
                               "share one name")
            versions = premix.get('versions') or {}
            if (not isinstance(premix.get('parts'), list)
                    or not isinstance(versions, dict)):
                raise _damaged("'premixes' section has the wrong shape")
            made_up = list(premix['parts'])
            for parts in versions.values():
                if not isinstance(parts, list):
                    raise _damaged("'premixes' section has the wrong shape")
                made_up += parts
            for part in made_up:
                share = (part or {}).get('share', 0.0) if isinstance(
                    part, dict) else None
                if (not isinstance(part, dict)
                        or not isinstance(part.get('name'), str)
                        or not part['name'].strip()
                        or isinstance(share, bool)
                        or not isinstance(share, (int, float))):
                    raise _damaged("'premixes' section has the wrong shape")
            for round_no in versions:
                if not _whole(round_no if isinstance(round_no, int)
                              else _as_int(round_no)):
                    raise _damaged("'premixes' section has the wrong shape")
        # Properties named in the app. A malformed list would reach the
        # property picker and the limits list, so it is refused here.
        names = state.get('property_names')
        if names is not None and (not isinstance(names, list)
                                  or not all(isinstance(n, str) for n in names)):
            raise _damaged("'property_names' section has the wrong shape")
        # Where the targets came from: optional, but a present value must be
        # text — import_json would otherwise store a number or a list as the
        # caption the measurements table shows.
        targets_source = state.get('targets_source')
        if targets_source is not None and not isinstance(targets_source, str):
            raise _damaged("'targets_source' section has the wrong shape")
        # How it is made: the same shape and the same rule. Missing is the
        # answer for every file written before the box existed.
        method = state.get('method')
        if method is not None and not isinstance(method, str):
            raise _damaged("'method' section has the wrong shape")
        # What the project records beside what it asks for: optional, and a
        # present value must be a dict of flags.
        if not custom_records.valid(state.get('custom_records', custom_records.empty())):
            raise _damaged("'custom_records' section has the wrong shape")
        fields = state.get('recorded_fields')
        if fields is not None and (not isinstance(fields, dict)
                                   or any(k not in RECORD_FIELDS or type(v) is not bool
                                          for k, v in fields.items())):
            raise _damaged("'recorded_fields' section has the wrong shape")
        records = state.get('bench_records', {})
        if (not isinstance(records, dict) or any(
                not str(k).isdigit() or not isinstance(rows, list) or any(
                    not isinstance(row, dict) or set(row) != {'sheet', 'cell', 'label', 'value'}
                    or any(not isinstance(value, str) for value in row.values())
                    for row in rows) for k, rows in records.items())):
            raise _damaged("'bench_records' section has the wrong shape")
        # The total a batch was made to. A bad one would silently rewrite
        # every amount tab 3 shows for the best formulation.
        def _total(x):
            return (isinstance(x, (int, float)) and not isinstance(x, bool)
                    and float(x) > 0)

        open_total = state.get('pending_batch_total')
        if open_total is not None and not _total(open_total):
            raise _damaged("'pending_batch_total' section has the wrong shape")
        # The total every suggested formulation is built to. A bad one would
        # be written straight back out as the limit the next batch is held to.
        project_total = state.get('formulation_total')
        if project_total is not None and not _total(project_total):
            raise _damaged("'formulation_total' section has the wrong shape")
        totals = state.get('batch_totals')
        if totals is not None and not isinstance(totals, dict):
            raise _damaged("'batch_totals' section has the wrong shape")
        for key, value in (totals or {}).items():
            # None is a value here: 'this batch was made as generated'.
            if not _whole(key if isinstance(key, int) else _as_int(key)) \
                    or (value is not None and not _total(value)):
                raise _damaged("'batch_totals' section has the wrong shape")
        # The lot numbers: {round: {ingredient: lot}}. import_json walks it
        # and would raise halfway through a restore, leaving the optimizer
        # wearing half of a bad copy.
        lots = state.get('lots')
        if lots is not None and not isinstance(lots, dict):
            raise _damaged("'lots' section has the wrong shape")
        # The names the copy's own variable list holds, and the parts of
        # every pre-mix beside them. A lot filed against an ingredient the
        # copy does not have is a lot nothing can ever show: the Lots sheet
        # would print a name the project never had. A PART is another
        # matter — 0.7.1 offered the parts of a portioned pre-mix in the Lot
        # table and then refused to open the copy the user had saved, so
        # those copies exist and this is the loader that has to keep them.
        named = {v['name'] for v in state['variables']}
        for premix in (state.get('premixes') or {}).values():
            if not isinstance(premix, dict):
                continue
            for parts in [premix.get('parts') or []] + list(
                    (premix.get('versions') or {}).values()):
                named.update(str(part['name']) for part in parts or []
                             if isinstance(part, dict) and 'name' in part)
        for key, written in (lots or {}).items():
            if not _whole(key if isinstance(key, int) else _as_int(key)) \
                    or not isinstance(written, dict) \
                    or not all(isinstance(name, str) and isinstance(lot, str)
                               for name, lot in written.items()):
                raise _damaged("'lots' section has the wrong shape")
            if not set(written) <= named:
                raise _damaged("'lots' section has the wrong shape")
        pending = state.get('pending_batch')
        if pending is not None and not isinstance(pending, list):
            raise _damaged("'pending_batch' section has the wrong shape")
        for item in pending or []:
            if (isinstance(item, dict) and item.get('formulation') is not None
                    and not _number(item['formulation'])):
                raise _damaged("'pending_batch' section has the wrong shape")
        drafts = state.get('result_drafts', {})
        if not isinstance(drafts, dict):
            raise _damaged("'result_drafts' section has the wrong shape")
        open_numbers = {r.get('formulation') for r in pending or []
                        if isinstance(r, dict)}
        for number, draft in drafts.items():
            if (not _number(_as_int(number)) or _as_int(number) not in open_numbers
                    or not isinstance(draft, dict)
                    or not isinstance(draft.get('results'), dict)
                    or not all(isinstance(k, str) for k in draft['results'])
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and np.isfinite(v) for v in draft['results'].values())
                    or not isinstance(draft.get('note'), str)
                    or not isinstance(draft.get('not_scored'), bool)):
                raise _damaged("'result_drafts' section has the wrong shape")
        # A formulation's number is permanent and never reissued. A file that
        # numbers two rows the same breaks that for good — index_of_formulation
        # finds only the first, so deleting one leaves the others behind — and
        # a number the counter never reached would be handed out again.
        stored = [int(n) for n in state.get('formulation_ids') or []]
        stored += [int(s['formulation']) for s in state.get('skipped') or []]
        # The open batch is not a third list of formulations: a batch recorded
        # one sheet at a time keeps its recorded rows, so a pending row may
        # legitimately carry a number the history already holds. Only repeats
        # WITHIN the batch are a fault.
        in_batch = [int(r['formulation']) for r in pending or []
                    if isinstance(r, dict) and r.get('formulation') is not None]
        if len(set(stored)) != len(stored) or len(set(in_batch)) != len(in_batch):
            raise _damaged("two formulations share one number")
        counter = state.get('next_formulation_no')
        if _whole(counter) and any(n >= counter for n in stored + in_batch):
            raise _damaged("a formulation number the counter never issued")
        ingredients = sum(
            1 for v in state['variables']
            if isinstance(v, dict) and v.get('category', 'ingredient') == 'ingredient'
        )
        settings = sum(
            1 for v in state['variables']
            if isinstance(v, dict) and v.get('category') == 'process'
        )
        return {
            'name': state.get('project_name', '(unnamed)'),
            'experiments': len(state['recipe_history']),
            # Everything the backup holds a number for. A left-out formulation
            # keeps its number, its amounts and its note, so a warning that
            # counts only the scored ones undercounts what it is offering.
            'formulations': len(state['recipe_history'])
                            + len(state.get('skipped') or []),
            'ingredients': ingredients,
            'settings': settings,
            'version': version,
        }

    def import_json(self, state):
        """Restore project state from a JSON dict (as produced by export_json)."""
        self.project_name = state.get('project_name', self.project_name)
        self.filename = f"{self.project_name}.pkl"
        self.variables = state.get('variables', [])
        self.objectives = state.get('objectives', [])
        # A project saved before 0.7.0 has no key at all, and {} is exactly
        # right: it is a project where every ingredient is bought whole.
        self.premixes = {
            str(group): {
                'mode': str(premix.get('mode', PREMIX_PORTIONED)),
                # A file written before one pre-mix could be told it needs
                # more than 100 g carries no key, and None is the floor.
                'smallest': (None if premix.get('smallest') is None
                             else float(premix['smallest'])),
                'parts': [self._stored_part(part)
                          for part in (premix.get('parts') or [])],
                'versions': {
                    int(round_no): [self._stored_part(part)
                                    for part in (parts or [])]
                    for round_no, parts
                    in (premix.get('versions') or {}).items()},
            }
            for group, premix in (state.get('premixes') or {}).items()}
        # A project written before a row could be both a part and a row of
        # its own: every row a pre-mix puts in the list is one the pre-mix
        # put there, because until then nothing else could wear the name.
        self._backfill_premix_rows()
        self.ingredient_properties = state.get('ingredient_properties', {})
        self.property_names = [str(p).strip()
                               for p in (state.get('property_names') or [])]
        self.constraints = state.get('constraints', [])
        self.quantity_constraints = state.get('quantity_constraints', [])
        self.robust = state.get('robust', False)
        self.bo_config = validate_bo_config(state.get('bo_config', None))
        self.tasting_noise = valid_tasting_noise(state.get('tasting_noise'))
        self.recipe_history = state.get('recipe_history', [])
        self.results_history = state.get('results_history', [])
        self.timestamps_history = state.get('timestamps_history', [])
        self.formulation_ids = [int(i) for i in state.get('formulation_ids', [])]
        self.batch_history = [None if b is None else int(b)
                              for b in state.get('batch_history', [])]
        self.notes_history = ["" if t is None else str(t)
                              for t in state.get('notes_history', [])]
        self.skipped = [dict(s) for s in state.get('skipped', [])]
        self.retired_suggestions = [dict(r) for r in state.get('retired_suggestions') or []
                                    if isinstance(r, dict)]
        # 0.8.0 review fixes: a file written before it has none.
        self.set_aside = sorted({int(n) for n in state.get('set_aside') or []})
        self.next_formulation_no = int(state.get('next_formulation_no', 1) or 1)
        # A file written before batch numbers were stored has none; it is
        # computed from the batches the file holds, in _backfill_identity.
        try:
            self.next_batch_number = int(state.get('next_batch_number') or 1)
        except (TypeError, ValueError):
            self.next_batch_number = 1
        try:
            stored_seed = state.get('sobol_seed')
            self.sobol_seed = None if stored_seed is None else int(stored_seed)
        except (TypeError, ValueError):
            self.sobol_seed = None
        # A 0.2.x file has no unit at all: it backfills to g rather than
        # reopening as a project whose amounts mean nothing, and says so once
        # on tab 1. A file that HOLDS a blank unit is a deliberate blank and
        # is kept — the key's presence, not its truthiness, is the question.
        self.amount_unit_backfilled = 'amount_unit' not in state
        self.amount_unit = ("g" if self.amount_unit_backfilled
                            else str(state.get('amount_unit') or ""))
        # A file written before this was stored has no key at all; blank is
        # backfilled below in _backfill_identity.
        self.targets_source = str(state.get('targets_source') or "").strip()
        self.method = str(state.get('method') or "").strip()
        self._backfill_recorded_fields(state)
        self.bench_records = state.get('bench_records', {})
        self.custom_records = state.get('custom_records', custom_records.empty())
        self.pending_batch = state.get('pending_batch', None)
        self.result_drafts = {int(n): dict(d) for n, d in
                              state.get('result_drafts', {}).items()}
        self.pending_batch_no = state.get('pending_batch_no', None)
        self.pending_batch_created = state.get('pending_batch_created', None)
        self.pending_batch_discarded = [
            int(n) for n in (state.get('pending_batch_discarded') or [])
        ]
        stored_total = state.get('pending_batch_total')
        self.pending_batch_total = (None if stored_total is None
                                    else float(stored_total))
        # A file written before a project could carry a total has no key at
        # all, and None is exactly right: nothing was ever asked of the sum.
        project_total = state.get('formulation_total')
        self.formulation_total = (None if project_total is None
                                  else float(project_total))
        self.batch_totals = {int(k): (None if v is None else float(v))
                             for k, v
                             in (state.get('batch_totals') or {}).items()}
        self.lots = {int(k): {str(i): str(v) for i, v in (row or {}).items()}
                     for k, row in (state.get('lots') or {}).items()}
        # Display metadata (review B1, B4): a damaged entry is dropped, never
        # a reason to refuse the copy.
        self.batch_generated_totals = _generated_totals_from(
            state.get('batch_generated_totals'))
        self.round_generation = _generation_records_from(state.get('round_generation'))
        while len(self.timestamps_history) < len(self.results_history):
            self.timestamps_history.append(None)  # pre-feature files/backups

        for var in self.variables:
            if 'bounds' in var and isinstance(var['bounds'], list):
                var['bounds'] = tuple(var['bounds'])
            var.setdefault('category', 'ingredient')
            self._migrate_fixed(var)
            # The range a fixed row varied over is read only while the row
            # is still fixed at a usable range. Anything else — a row given a
            # range again by a version that kept no memory, or a damaged
            # value — is dropped here, so it is never mistaken for one later.
            if 'search_range' in var and (
                    not self.is_fixed(var)
                    or self._remembered_range(var) is None):
                var.pop('search_range')
            if var['category'] == 'process':
                # A 0.2.x setting was stored before settings could carry a
                # unit; blank is what it had, and blank is what it keeps.
                var.setdefault('unit', "")
            else:
                # 0.5.0: where an ingredient was bought, printed on the
                # sheets and never read by the model. Blank is what every
                # older project had.
                var.setdefault('vendor', "")
                var.setdefault('sku', "")
                # 0.5.0 wave 2: the Formula cell as it was typed, and the
                # one row that takes whatever is left of the batch size.
                # Blank and False are what every older project had, which
                # is a project where every amount is searched.
                var.setdefault('formula', "")
                var.setdefault('balance', False)
            # A range of its own belongs to the Fill to total row alone: on
            # any other row (a hand-edited file) it would come back the day
            # that row was made the filler, never typed for it.
            if not var.get('balance'):
                var.pop('fill_limits', None)

        for obj in self.objectives:
            obj.setdefault('unit', "")
        self._shares_to_100()

        # Rebuild encoded vectors and utility scores from raw data
        if self.recipe_history and self.variables:
            self.X_history = [self._encode(r) for r in self.recipe_history]
        else:
            self.X_history = state.get('X_history', [])

        # Identity before the scores: which measurements apply to a row is
        # read off its formulation number, and a 0.2.x file has none until
        # _backfill_identity gives it them. And before a 0.2.x pending batch
        # of bare recipes draws its numbers, or it would reuse numbers the
        # backfilled history already owns. Order: identity, then the
        # measurements' not_for, then the scores.
        self._backfill_identity()
        self._migrate_not_for()
        if self.results_history and self.objectives:
            self.Y_history = [self._compute_utility(r, self._number_at(i))
                              for i, r in enumerate(self.results_history)]
        else:
            self.Y_history = state.get('Y_history', [])
        self.set_aside = self._live_set_aside()   # a stale number in a hand-edited file

        # A successful import means the in-memory state is valid again, so a
        # restore-from-backup clears any earlier damaged-file error.
        self.load_error = None

        self.pending_batch = self._number_batch(self.pending_batch)
        if self.pending_batch and self.pending_batch_no is None:
            self.pending_batch_no = self._issue_batch_no()
        if self.pending_batch_no is not None:
            self.pending_batch_no = int(self.pending_batch_no)
