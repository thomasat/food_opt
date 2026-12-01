"""Tab 1 · Set up: what the project can vary and what will be measured.

Three tiers, top to bottom (spec 1.5), and nothing else on the tab:

  1. the ingredients grid, with its Save/Discard while there is an edit in
     hand, its per-row errors and its collapsed `Or upload an ingredients
     file` alternative;
  2. the measurements grid, the same way;
  3. one collapsed `Preparation and records` — Default batch size, the
     Method, what else to record and where the targets came from — then `Ingredient limits (optional)`, holding the two
     limit builders and the current limits, then `Ingredient properties
     (optional)`, the grid those limits read — and one collapsed `Advanced`
     at the very foot, holding the model settings and the two explanations.

Neither tier nests an expander inside itself: Streamlit forbids it, and a
tab that folded the optional half away twice made the reader open two
things to reach one. Exactly one coloured button lives here — `Next: make a
round` at the foot, or a grid's `Save changes`, or the `Yes` of a question
that is up.
"""
import io
import json
import os

import pandas as pd
import streamlit as st

import sample_projects
import storage as storage_backend
import wording
import custom_records
import calculation_editor
from food_bo import (
    GRID_ID, RECORD_FIELDS, WORKBOOK_MIME, grid_signature,
    ingredients_template_workbook,
)
from ui_helpers import read_uploaded_csv
from ui_helpers import (
    COPY_KEPT, ING_ERRORS_KEY, ING_GRID_KEY, ING_PENDING_KEY,
    ING_SAVE_KEY, MEAS_ERRORS_KEY, MEAS_GRID_KEY, MEAS_SAVE_KEY,
    PROP_ERRORS_KEY, PROP_GRID_KEY, TAB_BATCH,
    all_grid_keys, armed_confirmation, armed_deletions_key,
    best_formulation_no,
    best_move_sentence, clear_formulation_total_box, clear_grid, grid_key,
    clear_scale_total, confirm_action, confirmation_open,
    disarm, flash,
    go_to_tab, note_premix_grids, number_format, number_list, other_confirmation,
    park_clear,
    park_grid, parked_grid, plural, premix_errors_key, premix_grid_key,
    premix_save_key,
    open_rows, parked_grid_key, preserve_tab_forms, readiness, rekey_grid, reset_grids,
    saved_ok, table_height, typed_batch_size, unpark_grid,
)

_TEMPLATE_CSV = str(sample_projects.TEMPLATE_CSV)

# The one collapsed expander that maps the words on this tab to the words a
# specialist would use, and the tuple marking its three nested goal lines,
# both live in wording.py; importable from here too, since HOW_IT_WORKS and
# HOW_CLOSENESS are read by name from tests/test_food_bo.py's vocabulary
# guard — they are the two folds allowed to say the specialist words.
from wording import HOW_CLOSENESS, HOW_IT_WORKS  # noqa: E402,F401


# ------------------------------------------------------------------ #
#  Small shared text
# ------------------------------------------------------------------ #

def _unit_suffix(unit):
    return f" ({unit})" if unit else ""


# Where the notice about a round this tab has just retired waits. A toast
# fades, and the round it was about does not come back: the same sentence
# stays under the grid that took it away until a new round is made.
_ROUND_DISCARDED = "_round_discarded_line"
# Set alongside it on the save, cleared by the one run that renders the
# flash. The sentence is queued for the top of the NEXT run and the standing
# line is drawn later in that same run, so without this the app said the
# same thing twice on the run the reader is reading.
_ROUND_DISCARDED_FLASHED = "_round_discarded_flashed"


def _note_discarded_batch(opt, batch_no_before,
                          reason=wording.SETUP_CHANGED_REASON):
    """Say, once above the tabs and then for as long as it is true, that the
    write just now retired the open batch. The batch is named: the flash
    lands above the tabs, away from the table it is about, and the standing
    line is under the grid that did it.

    `reason` is what discarded it. The tab as a whole is the honest answer
    for the ingredient list and the allowed amounts — two ways to
    one place — but the total is one control the reader has just touched,
    and blaming "your set-up" sent them looking for what else they had
    done."""
    if _remember_discarded_round(opt, batch_no_before, reason):
        flash("info", st.session_state[_ROUND_DISCARDED])


def _remember_discarded_round(opt, batch_no_before,
                              reason=wording.SETUP_CHANGED_REASON):
    """Keep the notice for the line that stands under the grid, and say
    whether there was one.

    The grid's own save gets the flash from the model — it is the model that
    knows the round went — so this is the half the screen owes either way.
    Either way a flash IS queued for the next run, and the standing line
    stands down for exactly that run: one sentence, said once, on every run
    it is true.
    """
    if batch_no_before is None or opt.pending_batch_no is not None:
        return False
    st.session_state[_ROUND_DISCARDED] = wording.batch_discarded_notice(
        batch_no_before, reason)
    st.session_state[_ROUND_DISCARDED_FLASHED] = True
    return True


def _discarded_round_line(opt):
    """The standing notice under the grid, while it is still true. It goes
    the moment there is a round again: nothing was lost that the reader
    cannot now see.

    Not on the run the flash is rendered on. The save queues the sentence
    for the top of the next run and this draws it under the grid on every
    run after, so on that one run the page carried it twice."""
    if opt.pending_batch_no is not None:
        st.session_state.pop(_ROUND_DISCARDED, None)
        st.session_state.pop(_ROUND_DISCARDED_FLASHED, None)
        return
    line = st.session_state.get(_ROUND_DISCARDED)
    if not line:
        return
    if st.session_state.pop(_ROUND_DISCARDED_FLASHED, False):
        return              # the flash above the tabs is saying it already
    st.info(line)


def _nothing_made_fits(opt):
    """True when a limit just added excludes every formulation already made."""
    if not opt.recipe_history:
        return False
    return not any(opt._check_constraints(r) for r in opt.recipe_history)


def _report_limit(opt, sentence):
    if not saved_ok(opt):
        return
    # "Formulations already made are kept" only where there are some.
    made = bool(opt.recipe_history or opt.skipped or opt.pending_batch)
    flash("success", f"{sentence} {wording.LIMIT_KEPT}" if made else sentence)
    if _nothing_made_fits(opt):
        flash("warning", wording.NO_FORMULATION_FITS_LIMIT)
    st.rerun()


# ------------------------------------------------------------------ #
#  Sections
# ------------------------------------------------------------------ #

KIND_INGREDIENT = wording.KIND_INGREDIENT
KIND_SETTING = wording.KIND_SETTING

# Units that measure a time or a temperature, lower-cased: a row in one of
# them is almost always a process setting (N16).
_SETTING_UNITS = frozenset({
    "s", "sec", "secs", "second", "seconds", "min", "mins", "minute", "minutes",
    "h", "hr", "hrs", "hour", "hours",
    "°c", "°f", "℃", "℉", "c", "f", "k", "degc", "degf", "deg c", "deg f"})


def setting_unit_rows(frame):
    """[(name, unit)] for each named row typed Ingredient whose Unit is a
    time or a temperature (N16), in the grid's order."""
    if frame is None or wording.UNIT_LABEL not in frame.columns:
        return []
    rows = []
    for _, row in frame.iterrows():
        name = str(row.get(wording.NAME_LABEL) or "").strip()
        unit = str(row.get(wording.UNIT_LABEL) or "").strip()
        kind = row.get(wording.TYPE_LABEL)
        kind = KIND_INGREDIENT if kind is None or kind != kind else str(kind)
        if name and kind == KIND_INGREDIENT and unit.lower() in _SETTING_UNITS:
            rows.append((name, unit))
    return rows


def _unscaled_tail(opt, before):
    """The sentence a unit change owes the open round when it has just split
    the ingredients across units: a batch size needs one unit, so there is no
    longer a box to change it in. Nothing is undone — since 0.5.0 the size
    moves the amounts themselves — so the sentence says the round keeps what
    it has. Empties the box too: a number left in it would go on quietly
    meaning nothing.

    `before` is only asked whether there was a size at all; the number itself
    is not named, because it is not one anything can be typed back to."""
    if before is None or opt.one_amount_unit() is not None:
        return ""
    clear_scale_total()
    if opt.pending_batch_no is None:
        return ""
    return wording.unscaled_tail(opt.pending_batch_no)


# The (project, stored total) tab 1's total box has already been opened for.
# After that an empty box means the user emptied it, which is an answer of its
# own and must reach the file.
_SEEDED_FORMULATION_TOTAL = "_formulation_total_seeded"
# The number the box was last put on screen holding. A widget's own key
# cannot answer this — it holds whatever the browser posted back, which is
# the same thing whether the user typed it or the app seeded it — so the one
# value a returned number can be compared against is tracked here.
_SHOWN_FORMULATION_TOTAL = "_formulation_total_shown"
# What the row written = rest takes at the number the box has just moved to.
# Said under the box, and held for one run because that same change retires
# the open round and the rerun would take the line with it.
_REST_ROW_LINE = "_formulation_total_rest_line"


def _formulation_total_mark(opt, total):
    """What the box is up to date with: whose project it belongs to AND the
    number stored on it. The project alone is not enough — the stored total
    can move under a session that has already drawn the box (a saved copy
    opened, a unit change that cleared it, the sample opened twice) and the
    seed would be skipped every time."""
    return (opt.project_name, total)


def _seed_formulation_total(opt):
    """Open the box at the total the project is stored with.

    The same debt tab 2's `_seed_scale_total` settles, for the same reason: a
    session that did not type the number draws an empty box, and the empty
    box then writes its own blank over the saved total on the very first
    render — here that would take the limit every suggestion is held to with
    it. Assigning a widget's key is legal only before the widget exists,
    which is why this runs first."""
    stored = getattr(opt, 'formulation_total', None)
    mark = _formulation_total_mark(opt, stored)
    # ... and re-seeded whenever the key has gone, whatever the mark says.
    # Streamlit discards the session-state entry of every widget a run did
    # not create, so any rerun raised ABOVE this box (a Cancel in the
    # sidebar, which runs before all three tabs) leaves the mark stamped and
    # the number gone. The box then opened empty over a project that has a
    # total — and an empty box used to mean "the user cleared it".
    if (st.session_state.get(_SEEDED_FORMULATION_TOTAL) == mark
            and "formulation_total" in st.session_state):
        return
    st.session_state[_SEEDED_FORMULATION_TOTAL] = mark
    st.session_state[_SHOWN_FORMULATION_TOTAL] = (
        None if stored is None else float(stored))
    if stored is not None:
        st.session_state["formulation_total"] = float(stored)


def _store_formulation_total(opt, typed, shown):
    """Keep what the box holds with the project, on a change only: this runs
    on every rerun, and a save per rerun would bump the file's mtime and make
    another open window see a false conflict.

    `shown` is the value the box was DRAWN with on this run. The write
    happens only when the two differ — that is, only when the user themselves
    moved the number — never because the box came up holding something else.
    Comparing against the stored total instead read a widget Streamlit had
    just thrown away as an answer of the user's: a Cancel in the sidebar, or
    an ingredient added, and the 100 g every suggestion was held to was gone
    with no message anywhere.

    A refusal is left on screen with the number still in the box — the mark
    is not re-stamped, so the next run does not quietly put the old total
    back over what the user is still typing."""
    stored = getattr(opt, 'formulation_total', None)
    if typed == shown:
        return []
    if typed is None and stored is None:
        return []
    try:
        if typed is None:
            messages = opt.clear_formulation_total()
        else:
            messages = opt.set_formulation_total(typed)
    except ValueError as e:
        st.error(str(e))
        return []
    st.session_state[_SEEDED_FORMULATION_TOTAL] = _formulation_total_mark(
        opt, getattr(opt, 'formulation_total', None))
    st.session_state[_SHOWN_FORMULATION_TOTAL] = typed
    return messages or []


def _formulation_total(opt):
    """The one box that says how big a formulation is.

    It sits under the ingredients table because it is a fact about the
    ingredients, not an optional rule: it writes the limit over every one of
    them that both the space-filling opening and the model obey, and the
    Limits list below shows what it wrote.

    Two projects are offered nothing: one that weighs nothing out, which has
    no total to build to, and one whose ingredients are in different units —
    a sum of 10 g and 40 ml is not a total of anything, and the line that
    says so is the one tab 2 has always shown."""
    if not opt.has_ingredients():
        return
    if opt.one_amount_unit() is None:
        st.caption(wording.for_project(opt, wording.NEEDS_ONE_UNIT))
        return
    _seed_formulation_total(opt)
    st.session_state.setdefault("formulation_total", None)
    # What the box was last put on screen holding. Not its own key: that
    # holds whatever the browser posted back, which reads the same whether
    # the user typed it or the app seeded it a moment ago.
    shown = st.session_state.get(_SHOWN_FORMULATION_TOTAL)
    shown = None if not shown else float(shown)
    batch_no = opt.pending_batch_no
    before = getattr(opt, 'formulation_total', None)
    typed = st.number_input(
        wording.formulation_total_label(opt.one_amount_unit()),
        min_value=0.0, step=1.0,
        placeholder=wording.FORMULATION_TOTAL_PLACEHOLDER,
        key="formulation_total",
        help=wording.FORMULATION_TOTAL_HELP,
    )
    messages = _store_formulation_total(
        opt, None if not typed else float(typed), shown)
    # Rewriting the percent limits, or taking them with it, is this box's
    # own consequence — said right where the number that caused it sits,
    # not queued for a rerun that this render does not make.
    for kind, line in messages:
        getattr(st, kind)(line)
    # And so is what the row written = rest now takes. Amounts in grams do
    # not follow the batch size and that row does, so a project can go from
    # a burger to soup on one keystroke with nothing said about it.
    #
    # Kept in session state for one run rather than printed and forgotten:
    # a changed total retires the open round, and the rerun that ends this
    # render would throw the line away with everything else drawn on it.
    # `render` drops it once a run gets past this point without rerunning.
    if getattr(opt, 'formulation_total', None) != before:
        st.session_state[_REST_ROW_LINE] = opt.batch_size_consequence()
    standing = st.session_state.get(_REST_ROW_LINE)
    if standing:
        st.caption(standing)
    # The open batch was built to the old answer, so a changed total retires
    # it like every other set-up change — with the same notice. The notice
    # lands above the tabs on the NEXT run, so this one is ended here:
    # otherwise the batch vanished from tab 2 with nothing said until the
    # user's next click.
    if batch_no is not None and opt.pending_batch_no is None:
        _note_discarded_batch(opt, batch_no, wording.TOTAL_CHANGED_REASON)
        preserve_tab_forms()
        st.rerun()


# ------------------------------------------------------------------ #
#  The two editable grids
#
#  Nothing is written while the reader types. A grid that differs from the
#  saved project lights its own `Save changes`, with `Discard changes`
#  beside it, and the foot's Continue steps aside — the same rule the
#  per-row editors used to follow, now for the tab as a whole.
#
#  The work of turning an edited frame into writes is in food_bo
#  (apply_ingredient_grid / apply_measurement_grid): it is arithmetic over
#  the model's own objects, and AppTest cannot click a cell, so that is the
#  layer it can be tested at. What is here is the drawing, the one lit
#  button, the confirmation a deleted row owes, and the per-row errors.
# ------------------------------------------------------------------ #

# The grid keys, the key each grid's Save/Discard pair — and its deletion
# question — is drawn under, and where a Save that refused leaves its
# per-row errors for the slot under the grid to show on this same run: all
# named once, in ui_helpers, beside the reset_grids() that has to reach
# every one of them. Re-exported here because this module is where they are
# read.
# The picker the Delete beside the properties grid is armed from.
_PROP_DELETE = "prop_delete"
# The `Delete a property` popover that holds it (S11), whether it is open,
# and the flag a landed delete leaves so the next run draws it shut.
_PROP_DELETE_POPOVER = "prop_delete_popover"
_PROP_DELETE_POPOVER_SHUT = "_prop_delete_popover_shut"
_ING_ERRORS = ING_ERRORS_KEY
_MEAS_ERRORS = MEAS_ERRORS_KEY
_PROP_ERRORS = PROP_ERRORS_KEY


def _number_column(label, help=None, width=None):
    """Every number on these grids is an amount, and an amount is written to
    two decimal places everywhere else in the app."""
    return st.column_config.NumberColumn(label, format=number_format("%.2f"),
                                         help=help, width=width)


def _ingredient_columns(opt, frame):
    """The typed columns. Every label is read off wording — a bare string
    here would be a screen label the vocabulary guard never sees.

    Every column carries a width. The desktop bundle opens at 1280 px, which
    leaves the grid about 820 px, and without widths the browser gave each
    column the same generous share and pushed `Rule` — the column wave 2
    made the headline of this grid — off the right edge, reachable only by
    scrolling the canvas sideways, which nothing on the screen asks for.
    The numbers add up to the space there is, the way the measurements grid
    below already does.
    """
    columns = {
        GRID_ID: None,                    # the hidden row identity
        wording.NAME_LABEL: st.column_config.TextColumn(
            wording.NAME_LABEL, required=True, width=140),
        wording.TYPE_LABEL: st.column_config.SelectboxColumn(
            wording.TYPE_LABEL, options=[KIND_INGREDIENT, KIND_SETTING],
            default=KIND_INGREDIENT, required=True,
            help=wording.VARIABLE_TYPE_HELP, width=105),
        # Right after Type, because it is the other half of what the row IS.
        # Blank is an ordinary ingredient; the two ways a pre-mix is made
        # are the bench's own words for them, and the first is the default
        # because that is how a pilot line works — blend once, scoop into
        # every mix.
        wording.MADE_AS_LABEL: st.column_config.SelectboxColumn(
            wording.MADE_AS_LABEL,
            options=[wording.PREMIX_MADE_AS_BOUGHT_IN,
                     wording.PREMIX_MADE_AS_PORTIONED,
                     wording.PREMIX_MADE_AS_WEIGHED],
            default=wording.PREMIX_MADE_AS_BOUGHT_IN,
            help=wording.MADE_AS_HELP, width=175),
        # Text, not numbers, and only on this grid. A row with a formula
        # has no Lowest and no Highest of its own: both cells read the
        # app's own word for it, and a number column cannot hold a word.
        # The two decimals a number column formatted are written into the
        # cells instead (food_bo._range_cell), and _number_cell reads them
        # back, so a cell holding something that is not a number is still
        # answered by Enter a number.
        wording.LOWEST_LABEL: st.column_config.TextColumn(
            wording.LOWEST_LABEL, width=80, help=wording.INGREDIENT_MIN_HELP),
        wording.HIGHEST_LABEL: st.column_config.TextColumn(
            wording.HIGHEST_LABEL, width=80, help=wording.INGREDIENT_MAX_HELP),
        wording.UNIT_LABEL: st.column_config.TextColumn(
            wording.UNIT_LABEL, default=opt.amount_unit or "g", width=50),
    }
    # Vendor and SKU are specification data, typed once and never looked at
    # again, so they are off until the project asks for them (Preparation and
    # records → Also record). Off, the grid is two columns narrower.
    if wording.VENDOR_LABEL in frame.columns:
        columns[wording.VENDOR_LABEL] = st.column_config.TextColumn(
            wording.VENDOR_LABEL, help=wording.VENDOR_HELP, width=95)
    if wording.SKU_LABEL in frame.columns:
        columns[wording.SKU_LABEL] = st.column_config.TextColumn(
            wording.SKU_LABEL, help=wording.SKU_HELP, width=95)
    if wording.BASELINE_LABEL in frame.columns:
        columns[wording.BASELINE_LABEL] = _number_column(
            wording.BASELINE_LABEL, help=wording.BASELINE_HELP, width=90)
    # Second and wide enough to read a calculation in: one column for one
    # idea, and the idea is the answer to the two columns it replaces. Fill
    # to total is typed here too, so there is no Balance column beside it.
    columns[wording.FORMULA_LABEL] = st.column_config.TextColumn(
        wording.FORMULA_LABEL, width=190, help=wording.FORMULA_HELP)
    return columns


def _measurement_columns():
    return {
        GRID_ID: None,
        wording.MEASUREMENT_COLUMN: st.column_config.TextColumn(
            wording.MEASUREMENT_COLUMN, required=True, width=130),
        wording.GOAL_LABEL: st.column_config.SelectboxColumn(
            wording.GOAL_LABEL, options=list(wording.GOAL_LABELS.values()),
            default=wording.GOAL_LABELS['max'], required=True, width=115),
        wording.TARGET_LABEL: _number_column(wording.TARGET_LABEL, width=75),
        # The full words, not `Lowest` / `Highest`: those two are an
        # ingredient's allowed amounts on the grid directly above, and one
        # word says one thing. The width is what makes the column fit; the
        # header does not have to be shortened to pay for it.
        wording.LOWEST_MEASURABLE_LABEL: _number_column(
            wording.LOWEST_MEASURABLE_LABEL, width=105, help=wording.MEASUREMENT_MIN_HELP),
        wording.HIGHEST_MEASURABLE_LABEL: _number_column(
            wording.HIGHEST_MEASURABLE_LABEL, width=105, help=wording.MEASUREMENT_MAX_HELP),
        wording.UNIT_LABEL: st.column_config.TextColumn(wording.UNIT_LABEL, width=55),
        wording.SHARE_COLUMN: st.column_config.NumberColumn(
            wording.SHARE_COLUMN, min_value=0.0, max_value=100.0,
            # As stored, to one decimal (D5, review M11).
            format=number_format("%.1f"), help=wording.SHARE_HELP, width=145),
    }


def _pending(saved, edited):
    """True while the grid differs from the project it was opened from.

    Read off the two frames rather than off the editor's own record of what
    was typed: a cell typed back to what it already held is not a change,
    and a grid that lit Save over one would ask the reader to save nothing.
    """
    return grid_signature(saved) != grid_signature(edited)



# S2: the ingredient and measurement grids open about six rows tall. At two
# rows, the row being typed into scrolled the one above it out of sight
# behind an inner scrollbar, and a first ingredient looked lost. Each grid
# grows with its saved rows, keeping room for the blank row being typed and
# one more. (Its height is part of the editor's identity in Streamlit, so it
# follows the SAVED rows only: growing it mid-edit would drop the edit.)
GRID_MIN_ROWS = 6


def grid_height(n_saved):
    """The pixel height of a Set up grid holding `n_saved` saved rows."""
    return table_height(max(n_saved + 2, GRID_MIN_ROWS), max_rows=20)


def _opening_frame(grid, saved):
    """(what one grid opens holding, whether that came from the park).

    The project, or the edit it was still holding when a rerun went past it
    without drawing it. Streamlit throws away the session-state entry of
    every widget a run did not create, so the Save on the grid ABOVE took
    this one's edit with it — the banner came down, the Save went, and the
    values on screen were the project's again while the reader believed
    they had been saved."""
    parked = parked_grid(grid, saved)
    return (saved, False) if parked is None else (parked, True)


def _grid_is_pending(grid):
    """True while `grid` has an edit parked — which is what a pending grid
    keeps on every run it is drawn."""
    return parked_grid_key(grid) in st.session_state


def _keep_pending(grid, pending, edited, from_park):
    """Park what this grid is holding, or forget it once there is nothing to
    hold. Called on every run: the run that loses the grid is the run that
    never reaches it."""
    if pending:
        park_grid(grid, edited, keep_mark=from_park)
    else:
        unpark_grid(grid)


def _row_names(frame, column):
    """{row number: what to call that row} for a grid's refusals: its name,
    or, for a row whose name was rubbed out, the name it was saved under —
    "The new row: Enter a name." over a saved row sent the reader looking
    for a row that was not there. Numbered by position, as the model
    numbers the rows it refuses: a deletion higher up leaves the frame's
    own index with a gap, and the name below it was then lost."""
    def text(value):
        if value is None:
            return ""
        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            pass
        return str(value).strip()
    if column not in frame.columns:
        return {}
    return {position: text(row.get(column)) or text(row.get(GRID_ID))
            for position, (_, row) in enumerate(frame.iterrows(), start=1)}


def _grid_errors(slot, key, names=None):
    """The refusals a Save left behind, one line per row, under the grid
    they belong to. A refusal about the grid as a whole has no row and says
    its sentence plainly.

    `names` is {row number: the name in that row} for a grid that shows no
    row numbers — the ingredients grid, whose first column is Name. The
    reader was being addressed as "Row 7:" over a grid with no 7 on it,
    while every success line beside it named the ingredient.
    """
    errors = st.session_state.pop(key, None)
    if not errors:
        return
    with slot.container():
        for row, message in errors:
            if row is None:
                st.error(message)
            elif names is None:
                st.error(wording.row_error(row, message))
            else:
                st.error(wording.named_row_error(
                    names.get(row) or wording.NEW_GRID_ROW, message))


def _save_and_discard(key, grid, lit):
    """`Save changes` and `Discard changes`, side by side. Save is the tab's
    one coloured button while it is the topmost grid with something to save;
    a second grid further down keeps its own pair, grey, so that the tab
    never shows two coloured buttons at once. Both grey while a confirmation
    is on screen: answering that is the one thing to do.

    `key` names the pair of buttons; `grid` is the editor they belong to,
    which is what Discard turns over. They are two different keys, and
    turning over the button's own would have left the edits standing under a
    Discard that appeared to do nothing.
    """
    b1, b2 = st.columns(2)
    with b1:
        save = st.button(wording.SAVE_CHANGES_BUTTON, key=f"{key}__save",
                         type="primary" if lit else "secondary",
                         disabled=confirmation_open(),
                         width="stretch")
    with b2:
        if st.button(wording.DISCARD_CHANGES_BUTTON, key=f"{key}__discard",
                     width="stretch"):
            _discard_grid(grid)
    return save


def _discard_grid(grid):
    """Throw one grid's edit away and rerun. The OTHER grid keeps its own:
    its key turns over so that the frame it parked is what it opens at,
    because this rerun may never reach it to read its record."""
    clear_grid(grid)
    for other in all_grid_keys():
        if other != grid:
            rekey_grid(other)
    st.rerun()


def _variables(opt, storage):
    """Ingredients and process settings, in one editable grid.

    It replaces an add form, a table, a row of five controls and a per-row
    editor — six places asking about one list. A row is typed where it is
    read; a new one goes on the empty line at the bottom; a row taken out is
    a deletion, asked about by name before Save applies it.

    Returns the edit-in-hand flag and the slot the worked-out captions are
    written into. True while there is an edit in hand: `Save changes` is
    then the tab's one lit action and the foot steps aside, exactly as the
    per-row editors used to make it.

    The captions are written LAST, from `render`, because the Default batch
    size box lives further down the page and this one runs first: a caption
    drawn here read "in a 100 g formulation" on the very run the reader
    typed 250 into that box, and only came right after they left the tab
    and came back.
    """
    st.subheader(wording.for_project(opt, wording.VARIABLES_HEADER))
    st.caption(wording.INGREDIENT_GRID_CAPTION, help=wording.INGREDIENT_GRID_HELP)
    st.caption(wording.EDITABLE_TABLE_HELP)
    saved = opt.ingredient_grid_frame()
    opening, from_park = _opening_frame(ING_GRID_KEY, saved)
    hidden = (GRID_ID,) if _baseline_shown(opt, saved) else (GRID_ID, wording.BASELINE_LABEL)
    edited = st.data_editor(
        calculation_editor.display_frame(opening), key=grid_key(ING_GRID_KEY),
        num_rows="dynamic",
        column_config=_ingredient_columns(opt, saved),
        column_order=[wording.NAME_LABEL, wording.FORMULA_LABEL,
                      wording.LOWEST_LABEL, wording.HIGHEST_LABEL, wording.UNIT_LABEL,
                      wording.TYPE_LABEL, wording.MADE_AS_LABEL] +
                     [c for c in saved.columns if c not in hidden + (wording.NAME_LABEL,
                      wording.FORMULA_LABEL, wording.LOWEST_LABEL, wording.HIGHEST_LABEL,
                      wording.UNIT_LABEL, wording.TYPE_LABEL, wording.MADE_AS_LABEL)],
        width="stretch",
        height=grid_height(len(saved)), placeholder="")
    edited = calculation_editor.canonical_frame(edited, opening)
    slot = st.empty()            # where a refused Save writes its rows
    _grid_errors(slot, _ING_ERRORS,
                 names=_row_names(edited, wording.NAME_LABEL))
    # A time or a temperature typed as an Ingredient (N16): asked, never
    # changed for the reader.
    setting_rows = setting_unit_rows(edited)
    if setting_rows:
        st.caption(wording.setting_unit_hint(setting_rows))
    # Every rule shows its consequence in numbers: one line per row that is
    # worked out, saying what the other rows' allowed amounts leave it. The
    # project's own rows, not the edited frame's — it is what has been
    # saved that the model answers for. Filled in by `render`, once the
    # Default batch size box below has had its say.
    captions = st.container()
    pending = _pending(saved, edited)
    _keep_pending(ING_GRID_KEY, pending, edited, from_park)
    # Read by the grid below, which keeps its own pair of buttons grey while
    # this one has something to save: one coloured button per tab.
    st.session_state[ING_PENDING_KEY] = pending
    if pending:
        st.caption(wording.unsaved_grid_caption(wording.VARIABLES_HEADER))
        _save_ingredients(opt, storage, edited)
    else:
        # Nothing to save, so nothing to ask about. A question armed over a
        # deletion that has since been discarded or undone is off screen
        # with no Yes to reach, and every coloured button in the app stays
        # grey behind it.
        _disarm_grid_deletion(ING_SAVE_KEY)
    if st.button(wording.CALCULATION_EDIT_BUTTON, icon=":material/edit:", key="edit_calculation",
                 disabled=confirmation_open() or edited.empty):
        st.session_state[calculation_editor.EDITOR_OPEN] = True
    # Drawn while it is open, not only on the run the button was pressed:
    # the expression box reruns the app on every keystroke, and a dialog
    # rendered from the button alone closed under the reader's hand — with
    # the refusal it had just written in it.
    if st.session_state.get(calculation_editor.EDITOR_OPEN):
        calculation_editor.open_editor(opt, edited.copy())
    staged = st.session_state.pop(calculation_editor.EDITOR_STAGED, None)
    if staged:
        st.success(staged)
    st.caption(wording.CALCULATION_EDIT_HINT, help=wording.CALCULATION_EDIT_HINT_HELP)
    _discarded_round_line(opt)
    if getattr(opt, "amount_unit_backfilled", False):
        # The file this project was saved in predates the unit; its amounts
        # may have been percentages or millilitres, and nothing on screen
        # would otherwise say the g was the app's guess and not the user's.
        st.caption(wording.made_before_units_caption(opt.amount_unit))
    # Directly beneath the grid, in the grid's own order: a pre-mix's parts
    # open under the row that says how it is made.
    if opt.premixes:
        st.markdown(wording.BLEND_COMPOSITIONS_HEADING)
    pending = _premixes(opt, storage) or pending
    return pending, captions


def _round_at_risk(opt, edited, force=()):
    """The sentence a Save owes the open round it is about to take away, or
    "" when the round survives this edit or there is no round.

    Asked BEFORE the write, because a toast afterwards was the first the
    reader heard of it — and a round can hold formulations they typed in by
    hand, which nothing can generate back."""
    no = opt.ingredient_grid_retires_round(edited, force=force)
    if no is None:
        return ""
    rows = opt.pending_batch or []
    own = sum(1 for row in rows if row.get('note'))
    return wording.saving_discards_round(
        no, plural(len(rows), wording.FORMULATION), own)


def _save_ingredients(opt, storage, edited):
    """The one write the ingredients grid makes. A deleted row is confirmed
    by name first, an open round the save would take away is named in the
    same question, and a copy is kept before anything goes."""
    deleted_rows = opt.ingredient_grid_deletions(edited)
    blanked = opt.ingredient_grid_blanked_premixes(edited)
    deletions = deleted_rows + blanked
    force_names = set(deletions)
    for name in deletions:
        if name in opt.premixes:
            force_names.update(p['name'] for p in opt.premix_parts(name))
    warnings = ([wording.delete_rows_warning(number_list(deleted_rows))]
                if deleted_rows else [])
    for name in blanked:
        parts = [p['name'] for p in opt.premix_parts(name)]
        warnings.append(wording.premix_no_longer_a_premix(
            name, number_list(parts), many=len(parts) > 1))
    key = ING_SAVE_KEY
    # Before the colour is read and before the early return: a question that
    # is no longer this grid's question has to come down first, or `lit`
    # reads a confirmation that is about to be taken down anyway.
    _disarm_stale_deletion(key, deletions)
    lit = not confirmation_open()
    # Read here rather than off the tick box below, which is drawn after the
    # question and only while one is up.
    forced = force_names if st.session_state.get("delete_ing_force") else ()
    at_risk = _round_at_risk(opt, edited, force=forced)
    if not deletions:
        _remember_armed_deletions(key, deletions)
        if not at_risk:
            if _save_and_discard(key, ING_GRID_KEY, lit):
                _apply_ingredient_grid(opt, edited)
            return
        # No row is going, but the open round is: the same two-step every
        # other irreversible action on this tab goes through.
        if confirm_action(key, wording.SAVE_CHANGES_BUTTON, at_risk,
                          confirm_label=wording.YES_SAVE_AND_DISCARD,
                          primary=lit, disabled=other_confirmation(key)):
            _apply_ingredient_grid(opt, edited)
        else:
            _discard_beside(key, ING_GRID_KEY)
        return
    confirmed = confirm_action(
        key, wording.SAVE_CHANGES_BUTTON,
        " ".join(p for p in [*warnings, at_risk] if p),
        confirm_label=(wording.YES_DELETE if deleted_rows
                       else wording.YES_SAVE_AND_DISCARD), primary=lit,
        disabled=other_confirmation(key))
    _remember_armed_deletions(key, deletions)
    # Read here, before the tick box below is drawn: the run that confirms
    # is the run that disarms.
    force = bool(st.session_state.get("delete_ing_force", False))
    armed = (armed_confirmation() == key
             and st.session_state.get(f"{key}__pending"))
    # Drawn AFTER confirm_action, because the click that arms the question is
    # only recorded inside it. Rarely needed, and only ever seen while a
    # deletion is armed: deleting an ingredient that was used above 0 would
    # rewrite formulations nobody made.
    if armed:
        st.caption(wording.for_project(opt, wording.DELETE_VS_FIXING_CAPTION))
        st.checkbox(wording.for_project(opt, wording.DELETE_EVEN_IF_USED_CHECKBOX),
                    key="delete_ing_force")
    else:
        # Never carried into the next deletion, or the next project: a tick
        # left behind is one click away from discarding real results.
        st.session_state.pop("delete_ing_force", None)
    if not confirmed:
        _discard_beside(key, ING_GRID_KEY)
        return
    try:
        storage.archive(opt.project_name, "pre_delete", copy=True)
    except storage_backend.StorageError as e:
        st.error(str(e))
        return
    _apply_ingredient_grid(opt, edited,
                           force=force_names if force else ())


def _discard_beside(key, grid):
    """Discard on its own, under a Save that confirm_action has drawn: that
    helper owns its own button row, so the pair cannot sit side by side while
    a deletion is waiting to be confirmed.

    Discarding while the question is up is the reader answering it with
    "none of it": the question goes down with the edit that raised it. Left
    armed, it greyed every coloured button in the app — on every tab — with
    no Yes anywhere to reach."""
    if st.button(wording.DISCARD_CHANGES_BUTTON, key=f"{key}__discard"):
        _disarm_grid_deletion(key)
        _discard_grid(grid)


# What set of rows one grid's deletion question was armed over — one key per
# grid, named in ui_helpers beside the reset that has to pop both.
_armed_deletions_key = armed_deletions_key


def _disarm_grid_deletion(key):
    """Take one grid's deletion question down, and forget what it was about.

    Called wherever the grid stops asking for a deletion: Discard, the row
    put back, the edit undone. Guarded on `disarm` having found something,
    so this can be called on every run of a tab that has no question up
    without touching a question belonging to somebody else."""
    if disarm(key):
        st.session_state.pop(_armed_deletions_key(key), None)


def _disarm_stale_deletion(key, deletions):
    """An armed Save belongs to the rows it was armed over. Put one back on
    the grid — or take the whole edit away — and the question on screen is
    about a different set of rows, so it is taken down rather than answered:
    a "Delete Water?" left standing over a grid that no longer deletes Water
    is one click from deleting something else.

    Asked BEFORE the early return for a grid with no deletions left, because
    no deletions at all is the commonest way for the question to stop being
    the question that is up."""
    armed = st.session_state.get(_armed_deletions_key(key))
    if armed is not None and armed != sorted(deletions):
        _disarm_grid_deletion(key)


def _remember_armed_deletions(key, deletions):
    """...which means remembering them at the moment of arming, and only
    then: the click that arms is recorded INSIDE confirm_action, so nothing
    before it can see the question go up."""
    if armed_confirmation() == key:
        st.session_state[_armed_deletions_key(key)] = sorted(deletions)
    else:
        st.session_state.pop(_armed_deletions_key(key), None)


# 02 M10: the Baseline column is drawn only when it holds something, or
# once a new process setting has asked for one (the project it was asked
# in, so another project does not inherit it).
_BASELINE_ASKED = "_baseline_asked"


def _baseline_shown(opt, saved):
    """True when the ingredients grid shows its Baseline column: a value
    is stored in it, or a save has just asked for one. Read off the saved
    frame, never the edit: the grid's column order is part of the editor's
    identity, and a column appearing mid-edit would throw the edit away."""
    if wording.BASELINE_LABEL not in saved.columns:
        return False
    return (saved[wording.BASELINE_LABEL].notna().any()
            or st.session_state.get(_BASELINE_ASKED) == opt.project_name)


def _apply_ingredient_grid(opt, edited, force=()):
    """Hand the finished grid to the model, and say what it did.

    Every consequence arrives as one message from there, because the model
    is what knows whether the default batch size survived, which limits were
    pruned and whether the open round is still open. The one sentence the
    screen owes on its own is the unit-split tail: it is the only one that
    has a box on this tab to empty as well as something to say.
    """
    scaled = typed_batch_size(opt)
    round_before = opt.pending_batch_no
    # The properties grid is drawn ingredient by ingredient, in this order —
    # a portioned pre-mix's own row stands in for its parts there. A
    # deletion, a rename or a reorder moves who sits in a row it may be
    # holding a pending edit for; a changed Highest does not.
    rows_before = opt.property_grid_names()
    premixes_before = list(opt.premixes)
    errors, messages = opt.apply_ingredient_grid(edited, force=force)
    if errors:
        # st.rerun() does not return: the errors are drawn into the slot
        # under the grid on the run it raises.
        st.session_state[_ING_ERRORS] = errors
        if (any(message == wording.ADD_BASELINE_ERROR for _, message in errors)
                and not _baseline_shown(opt, opt.ingredient_grid_frame())):
            # 02 M10: the refusal asks for a Baseline the grid is not
            # showing. The column appears on a new editor, drawn from the
            # edit parked here, so the row just typed is still there.
            st.session_state[_BASELINE_ASKED] = opt.project_name
            park_grid(ING_GRID_KEY, edited)
            rekey_grid(ING_GRID_KEY)
        st.rerun()
    if not saved_ok(opt):
        return
    # The model has already put the notice in `messages`; this is the copy
    # that stays under the grid after the flash has gone.
    _remember_discarded_round(opt, round_before)
    tail = _unscaled_tail(opt, scaled)
    if tail and messages:
        kind, line = messages[0]
        messages[0] = (kind, f"{line} {tail}")
    for kind, line in messages:
        flash(kind, line)
    clear_grid(ING_GRID_KEY)
    # This rerun happens ABOVE the measurements grid, so Streamlit is about
    # to throw its record away. Turning its key over — and keeping what it
    # parked — is what lets that frame be drawn in its place: the edit, the
    # banner and the Save all stay where the reader left them.
    rekey_grid(MEAS_GRID_KEY)
    if opt.property_grid_names() == rows_before:
        # The rows the properties grid is drawn from have not moved, so it
        # keeps its own edit exactly as the measurements grid does.
        rekey_grid(PROP_GRID_KEY)
    else:
        # They have. That edit is positional, not a record of which
        # ingredient it was typed against, so it is thrown away rather than
        # replayed onto whoever inherited the row — and the reader is told,
        # because a banner promised it was pending.
        if _grid_is_pending(PROP_GRID_KEY):
            flash("info", wording.PROPERTY_FIGURES_SET_ASIDE)
        clear_grid(PROP_GRID_KEY)
    for name in premixes_before:
        # A fold whose pre-mix is made another way now is a different grid
        # — different columns, different rules — so what was typed into the
        # old one is not an edit this one can still draw. One that is only
        # further down the page keeps its edit, exactly as the grids below
        # it do.
        grid = premix_grid_key(name)
        if name in opt.premixes:
            rekey_grid(grid)
        else:
            clear_grid(grid)
            st.session_state.pop(premix_errors_key(name), None)
            st.session_state.pop(
                _armed_deletions_key(premix_save_key(name)), None)
    st.session_state.pop(_armed_deletions_key(ING_SAVE_KEY), None)
    st.rerun()


# ------------------------------------------------------------------ #
#  A pre-mix's parts, in a fold of its own
#
#  Directly under the ingredients grid, in the grid's own order, one
#  `st.expander` per pre-mix. Collapsed is the sparse view: the grid above
#  shows one line per pre-mix and never a line per part, and the parts are
#  one click away for the reader who wants them.
#
#  Named deviation (spec 3.1 asks for indented parts): st.data_editor has
#  no tree, so the parts cannot literally be indented inside the one grid.
#  The alternative considered — one flat grid with a read-only `Part of`
#  column — was refused because a part and an ingredient would then share a
#  row shape while obeying different rules, which is the confusion the fold
#  exists to remove.
#
#  Each fold keeps its own Save/Discard. The first pending grid on the tab
#  owns the coloured Save, including a fold when the grid above is saved.
# ------------------------------------------------------------------ #

def _premix_columns(opt, name):
    """Only the columns the way this pre-mix is made actually needs. A cell
    that is there but means nothing is the thing the fold takes away."""
    weighed = opt.premix_mode(name) == wording.PREMIX_MADE_AS_WEIGHED
    columns = {
        GRID_ID: None,
        wording.PART_LABEL: st.column_config.TextColumn(
            wording.PART_LABEL, required=True),
    }
    if weighed:
        # Weighed, a part IS a row of the list and carries its own allowed
        # amounts. Text for the same reason the grid above uses text.
        columns[wording.LOWEST_LABEL] = st.column_config.TextColumn(
            wording.LOWEST_LABEL)
        columns[wording.HIGHEST_LABEL] = st.column_config.TextColumn(
            wording.HIGHEST_LABEL)
    else:
        columns[wording.PREMIX_SHARE_LABEL] = st.column_config.NumberColumn(
            wording.PREMIX_SHARE_LABEL, min_value=0.0, format=number_format("%.2f"))
    columns[wording.UNIT_LABEL] = (st.column_config.TextColumn(
        wording.UNIT_LABEL, default=opt.amount_unit or "g") if weighed else None)
    if opt.records("vendor"):
        columns[wording.VENDOR_LABEL] = st.column_config.TextColumn(
            wording.VENDOR_LABEL, help=wording.VENDOR_HELP)
    if opt.records("sku"):
        columns[wording.SKU_LABEL] = st.column_config.TextColumn(
            wording.SKU_LABEL, help=wording.SKU_HELP)
    return columns


def _premixes(opt, storage):
    """One fold per pre-mix. True while any of them has an edit in hand."""
    names = opt.premix_grid_order()
    note_premix_grids(names)
    pending = False
    for name in names:
        pending = _premix_grid(opt, storage, name) or pending
        st.session_state[ING_PENDING_KEY] = _ingredients_pending() or pending
    return pending


def _premix_fold_open(name, grid):
    """True while this fold holds something the reader must not lose sight
    of: an edit in hand, a refusal to read, or a cell typed on the run that
    is being drawn now.

    A `st.data_editor` reruns the script on every keystroke, and the fold
    came back shut each time — with `Save changes`, `Discard changes` and
    the "not saved yet" caption all inside it. The screen went back to
    looking finished over an unsaved edit, and entering a four-part pre-mix
    meant reopening the fold nine times.

    The third question is asked of the editor's own record of what was
    typed, which Streamlit writes into session state BEFORE this run: the
    park below is written at the END of the run, so on the very run that
    carries the first keystroke there is nothing parked yet.
    """
    if _grid_is_pending(grid) or st.session_state.get(premix_errors_key(name)):
        return True
    typed = st.session_state.get(grid_key(grid))
    if isinstance(typed, dict):
        return any(typed.get(k) for k in
                   ("edited_rows", "added_rows", "deleted_rows"))
    return False


def _premix_grid(opt, storage, name):
    grid = premix_grid_key(name)
    saved = opt.premix_grid_frame(name)
    with st.expander(wording.premix_grid_title(name),
                     expanded=_premix_fold_open(name, grid)):
        # One caption at the top of the fold, saying what the column under
        # it is and what may go in it. `% of pre-mix` was the one term on
        # the tab with no tooltip, no caption and no line under the grid.
        st.caption(wording.premix_fold_caption(
            opt.premix_mode(name) == wording.PREMIX_MADE_AS_WEIGHED))
        portioned = opt.premix_mode(name) == wording.PREMIX_MADE_AS_PORTIONED
        if (not portioned and name == "Fats and oils"
                and {p['name'] for p in opt.premix_parts(name)} == {"Coconut oil", "Sunflower oil"}
                and all(opt.unit_of(p['name']) == "g" for p in opt.premix_parts(name))):
            st.caption(wording.BLEND_OILS_EXAMPLE)
        amount_entry = False
        quantity = 100.0
        unit = opt.unit_of(name) or opt.amount_unit or "g"
        if portioned:
            basis = (wording.BY_MASS if unit.lower() in ("g", "kg", "mg", "oz", "lb")
                     else wording.shared_unit_basis(unit))
            st.caption(wording.composition_basis_caption(basis))
            amount_entry = st.checkbox(wording.COMPOSITION_ENTRY_LABEL, key=grid + "_amount_entry")
            mode = wording.COMPOSITION_AMOUNTS if amount_entry else wording.COMPOSITION_PERCENTAGES
            if amount_entry:
                st.caption(wording.COMPOSITION_AMOUNTS_HELP)
            quantity = st.number_input(wording.premix_quantity_label(unit), min_value=0.01,
                                       value=100.0, key=grid + "_preview_quantity")
            marker = (mode, quantity)
            if st.session_state.get(grid + "_mode_mark") != marker:
                rekey_grid(grid)
                st.session_state[grid + "_mode_mark"] = marker
        opening, from_park = _opening_frame(grid, saved)
        display = opening.copy()
        config = _premix_columns(opt, name)
        if amount_entry:
            shares = pd.to_numeric(display[wording.PREMIX_SHARE_LABEL], errors="coerce").fillna(0)
            display[wording.PREMIX_SHARE_LABEL] = shares * quantity / (shares.sum() or 100)
            config[wording.PREMIX_SHARE_LABEL] = st.column_config.NumberColumn(
                f"{wording.AMOUNT_COLUMN} ({unit})", min_value=0.0,
                format=number_format("%.2f"))
        st.caption(wording.EDITABLE_TABLE_HELP)
        edited = st.data_editor(
            display, key=grid_key(grid), num_rows="dynamic",
            column_config=config, width="stretch",
            height=table_height(max(len(saved) + 1, 2), max_rows=20), placeholder="")
        if amount_entry:
            shares = pd.to_numeric(edited[wording.PREMIX_SHARE_LABEL], errors="coerce").fillna(0)
            if shares.sum() > 0:
                edited[wording.PREMIX_SHARE_LABEL] = shares / shares.sum() * 100
        if portioned:
            shares = pd.to_numeric(edited[wording.PREMIX_SHARE_LABEL], errors="coerce").fillna(0)
            if shares.sum() > 0:
                amount = f"{wording.AMOUNT_COLUMN} ({unit})"
                preview = pd.DataFrame({wording.PROPERTIES_ROW_COLUMN: edited[wording.PART_LABEL],
                                        wording.PREMIX_SHARE_LABEL: shares / shares.sum() * 100,
                                        amount: shares / shares.sum() * quantity})
                two = lambda value: wording.num(value, 2)  # noqa: E731
                st.dataframe(preview.style.format({wording.PREMIX_SHARE_LABEL: two,
                                                  amount: two}), hide_index=True, placeholder="")
        slot = st.empty()
        _grid_errors(slot, premix_errors_key(name),
                     names=_row_names(edited, wording.PART_LABEL))
        if wording.PREMIX_SHARE_LABEL in edited.columns:
            # The column the reader is typing in, with its own sum under it:
            # the shares are scaled to 100 at the Save, and this is what
            # they add up to now.
            st.caption(wording.premix_parts_total(
                _share_text(opt.premix_parts_total(edited))))
        pending = _pending(saved, edited)
        _keep_pending(grid, pending, edited, from_park)
        if pending:
            st.caption(wording.unsaved_grid_caption(
                wording.premix_grid_title(name)))
            _save_premix(opt, storage, name, edited)
        else:
            _disarm_grid_deletion(premix_save_key(name))
    return pending


def _share_text(total):
    """A share as the app writes one: two decimals, and no trailing pair of
    zeros on a number that has none to write."""
    text = f"{float(total):.2f}".rstrip("0").rstrip(".")
    return f"{wording.decimal_mark(text)} %"


def _save_premix(opt, storage, name, edited):
    """Save the parts, highlighting the first pending grid on this tab."""
    deletions = opt.premix_grid_deletions(name, edited)
    key = premix_save_key(name)
    grid = premix_grid_key(name)
    _disarm_stale_deletion(key, deletions)
    lit = not _ingredients_pending() and not confirmation_open()
    force_key = f"delete_part_force__{name}"
    if not deletions:
        st.session_state.pop(force_key, None)
        _remember_armed_deletions(key, deletions)
        if _save_and_discard(key, grid, lit):
            _apply_premix_grid(opt, storage, name, edited)
        return
    confirmed = confirm_action(
        key, wording.SAVE_CHANGES_BUTTON,
        wording.delete_rows_warning(number_list(deletions)),
        confirm_label=wording.YES_DELETE, primary=lit,
        disabled=other_confirmation(key))
    _remember_armed_deletions(key, deletions)
    force = bool(st.session_state.get(force_key, False))
    armed = (armed_confirmation() == key
             and st.session_state.get(f"{key}__pending"))
    if armed:
        st.caption(wording.for_project(opt, wording.DELETE_VS_FIXING_CAPTION))
        st.checkbox(wording.for_project(opt, wording.DELETE_EVEN_IF_USED_CHECKBOX), key=force_key)
    else:
        st.session_state.pop(force_key, None)
    if not confirmed:
        _discard_beside(key, grid)
        return
    try:
        storage.archive(opt.project_name, "pre_delete", copy=True)
    except storage_backend.StorageError as e:
        st.error(str(e))
        return
    _apply_premix_grid(opt, storage, name, edited,
                       force=set(deletions) if force else ())


def _apply_premix_grid(opt, storage, name, edited, force=()):
    """Hand one pre-mix's finished parts grid to the model, and say what it
    did. Every consequence arrives as one message from there, exactly as the
    ingredients grid's do."""
    round_before = opt.pending_batch_no
    errors, messages = opt.apply_premix_grid(name, edited, force=force)
    if errors:
        st.session_state[premix_errors_key(name)] = errors
        st.rerun()
    if not saved_ok(opt):
        return
    _remember_discarded_round(opt, round_before)
    for kind, line in messages:
        flash(kind, line)
    clear_grid(premix_grid_key(name))
    # This rerun happens above every grid further down the page, and
    # Streamlit throws away the record of a widget the run did not create.
    # Turning their keys over is what lets the frames they parked be drawn
    # in their place, so their edits and their banners stay where they were.
    for other in all_grid_keys():
        if other != premix_grid_key(name):
            rekey_grid(other)
    st.session_state.pop(armed_deletions_key(premix_save_key(name)), None)
    st.rerun()


def _load_label(opt):
    """What the button under an uploaded file does. It does not add to the
    list, it replaces it — every ingredient not in the file is dropped — and
    a button that said Load over a project's own eight ingredients did not
    say so."""
    return (wording.REPLACE_INGREDIENTS_BUTTON if opt.has_ingredients()
            else wording.LOAD_INGREDIENTS_BUTTON)


def _read_ingredients_file(uploaded):
    """An ingredient list in either shape: the template workbook's first
    sheet, or a comma-separated file with the same columns."""
    if str(getattr(uploaded, "name", "")).lower().endswith(".xlsx"):
        return _read_ingredients_workbook(uploaded)
    return read_uploaded_csv(uploaded)


def _read_ingredients_workbook(uploaded):
    """The workbook's first sheet, read twice (0.8.0 e2e fixes B1, review
    I9): the values a spreadsheet saved, and its formulas. A Calculation
    cell holding `= rest` is a spreadsheet formula, and read for its saved
    value it came back blank, so the row loaded as an ordinary ingredient
    with no limits (03 I8). That column is read as written; every other
    cell keeps its saved value, and a formula with none saved (a file
    written by a script) is handed on as written, for the loader to name
    (wording.import_spreadsheet_formula)."""
    from openpyxl import load_workbook
    data = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
    values = load_workbook(io.BytesIO(data), data_only=True).worksheets[0]
    formulas = load_workbook(io.BytesIO(data), data_only=False).worksheets[0]
    rows = []
    for saved, typed in zip(values.iter_rows(values_only=True),
                            formulas.iter_rows(values_only=True)):
        rows.append([t if isinstance(t, str) and t.startswith("=") and (v is None or calc)
                     else v
                     for v, t, calc in zip(saved, typed, _calculation_columns(rows, saved))])
    rows = [r for r in rows if any(c is not None and str(c).strip() for c in r)]
    if not rows:
        return pd.DataFrame()
    header = [str(c).strip() if c is not None else f"Unnamed: {k}"
              for k, c in enumerate(rows[0])]
    return pd.DataFrame(rows[1:], columns=header)


def _calculation_columns(rows, saved):
    """For one row of the sheet, whether each cell is in the Calculation
    column (any of its headings), by the header row read first."""
    head = rows[0] if rows else saved
    names = {*(w.lower() for w in wording.accepted("FORMULA_LABEL")), "rule", "formula"}
    return [str(c or "").strip().lower() in names for c in head]


def _upload_ingredients(opt):
    """The ingredient file, folded away: typing one ingredient is the common
    case, and a file is the shortcut for a project that already has one."""
    st.caption(wording.INGREDIENTS_FILE_CAPTION, help=wording.INGREDIENTS_FILE_HELP)
    uploaded = st.file_uploader(
        wording.UPLOAD_INGREDIENTS_FILE_LABEL, type=["xlsx", "csv"],
        # Keyed to the project: a file uploader cannot be emptied from session
        # state, so a shared key handed the next project the sheet this one
        # loaded, with a live Load ingredients under it.
        key=f"ingredients_file_{opt.project_name}",
        # The caption above lists the columns; the one thing it does not say
        # is what a blank Unit cell means, which is this project's own unit.
        help=wording.blank_unit_cell_help(opt.amount_unit),
    )
    if os.path.exists(_TEMPLATE_CSV):
        st.download_button(
            wording.DOWNLOAD_TEMPLATE,
            data=ingredients_template_workbook(_TEMPLATE_CSV),
            file_name=wording.INGREDIENTS_TEMPLATE_FILE_NAME,
            mime=WORKBOOK_MIME, key="ingredients_template")
    df = None
    if uploaded is not None:
        try:
            df = _read_ingredients_file(uploaded)
        except Exception:
            st.error(wording.ingredients_file_unreadable(uploaded.name))
    # The file itself is left alone. Taking it out of the uploader changed
    # the widget's identity, which shut every open expander on the page under
    # the user's hands; remembering which file was loaded stops a second Load
    # just as well.
    mark = None if uploaded is None else (
        getattr(uploaded, "file_id", None) or f"{uploaded.name}:{uploaded.size}")
    if df is not None and mark == st.session_state.get("_ingredients_loaded"):
        st.caption(wording.FILE_ALREADY_LOADED_CAPTION)
    elif df is not None:
        st.dataframe(df, hide_index=True, height=table_height(len(df)), placeholder="")
        if st.button(_load_label(opt), key="load_ingredients"):
            batch_no = opt.pending_batch_no
            try:
                removed = opt.load_ingredients_from_csv(df)
            except ValueError as e:
                st.error(str(e))
            else:
                if saved_ok(opt):
                    st.session_state["_ingredients_loaded"] = mark
                    flash("success", wording.loaded(plural(len(df), wording.INGREDIENT)))
                    # The new file can rename a unit or drop an ingredient a
                    # limit was written against.
                    _flash_removed_limits(opt, removed)
                    _note_discarded_batch(opt, batch_no)
                    # The file replaces the list outright, so every row on
                    # this tab is a different row now and no pending edit
                    # typed against the old one can be replayed onto it.
                    reset_grids()
                    st.rerun()


def _flash_removed_limits(opt, removed):
    """Name every ingredient limit an edit just emptied of meaning, one line
    each. Four doors reach it — a unit set on one ingredient, a new default
    unit, a reloaded ingredient file and a grid Save — so the sentences
    themselves live on the model and all four say them alike. What is left
    here is the one thing only a screen can do: empty the box the number the
    project has just lost is still sitting in."""
    for kind, line in opt.limit_removed_messages(removed):
        flash(kind, line)
    if any(qc.get('source') == 'formulation_total' for qc in removed or []):
        clear_formulation_total_box()


def _limit_who(opt, qc):
    """How one ingredient limit is named inside a sentence — 'the total of
    each formulation', 'all ingredients' or 'Water + Oil'. The same list
    _limit_label heads the row with, in the register a sentence needs."""
    if qc.get('source') == 'formulation_total':
        return wording.FORMULATION_TOTAL_LOWER
    if isinstance(qc.get('name'), str) and qc['name'].strip():
        return qc['name'].strip()
    if _limit_label(opt, qc) == wording.ALL_INGREDIENTS_LABEL:
        return wording.ALL_INGREDIENTS_LOWER
    return " + ".join(qc['ingredients'])


def _delete_limit(opt, storage, key, who, remove):
    """One limit's Delete: named, confirmed and copied first, exactly as
    every other Delete in the app is.

    It was a bare `Delete limit`, drawn once per limit with nothing on it to
    say which, and it removed the limit on the click — the only destructive
    button in the app with no question and no copy behind it."""
    if not confirm_action(key, wording.DELETE_THIS_LIMIT,
                          wording.delete_limit_warning(who),
                          confirm_label=wording.YES_DELETE,
                          disabled=other_confirmation(key)):
        return
    try:
        storage.archive(opt.project_name, "pre_delete", copy=True)
    except storage_backend.StorageError as e:
        st.error(str(e))
        return
    remove()
    if saved_ok(opt):
        flash("success", wording.limit_deleted(who))
        st.rerun()


def _limit_label(opt, qc):
    """How one ingredient limit is named on screen — 'Total of each
    formulation', 'All ingredients' or 'Water + Oil'. It lives on the
    optimizer: the list under Limits, the line that reports a limit removed
    and the workbook's Set-up sheet all read from there, so they name it
    alike."""
    return opt.limit_label(qc)


_TARGETS_SOURCE_OPEN = "_targets_source_open"
_TARGETS_SOURCE_BOX = "targets_source_box"


def _targets_source_editor(opt):
    with st.popover(wording.TARGET_REFERENCES_LABEL):
        _targets_source_contents(opt)


def _targets_source_contents(opt):
    """The optional note on where the measurement targets came from: a
    caption once it is set, and a button that opens a one-line box to set or
    change it. Its Save is always secondary — unlike the measurement editor,
    opening this box does not take the foot's lit Continue away. Cancel
    closes it without saving, same word and same act as the measurement
    editor's own Cancel."""
    if opt.targets_source:
        st.markdown(wording.targets_from_caption(opt.targets_source))
    if st.session_state.get(_TARGETS_SOURCE_OPEN):
        st.session_state.setdefault(_TARGETS_SOURCE_BOX, opt.targets_source)
        text = st.text_input(wording.TARGETS_SOURCE_LABEL,
                             key=_TARGETS_SOURCE_BOX,
                             placeholder=wording.TARGETS_SOURCE_PLACEHOLDER)
        b1, b2 = st.columns(2)
        with b1:
            if st.button(wording.SAVE_BUTTON, key="save_targets_source",
                         width="stretch"):
                opt.set_targets_source(text)
                if saved_ok(opt):
                    st.session_state.pop(_TARGETS_SOURCE_OPEN, None)
                    st.rerun()
        with b2:
            if st.button(wording.CANCEL, key="cancel_targets_source",
                         width="stretch"):
                st.session_state.pop(_TARGETS_SOURCE_OPEN, None)
                st.session_state.pop(_TARGETS_SOURCE_BOX, None)
                st.rerun()
    else:
        # Edit when there is a note above it, Add when there is not: a bare
        # "Edit this note" over nothing names a note the reader cannot see.
        label = (wording.TARGETS_SOURCE_BUTTON if opt.targets_source
                 else wording.ADD_TARGETS_SOURCE_BUTTON)
        if st.button(label, key="edit_targets_source"):
            st.session_state[_TARGETS_SOURCE_OPEN] = True
            st.rerun()


# The chips are drawn whole (S13), and a very long field name wraps inside
# its chip instead of running past the box: the chip as wide as the box at
# most, its text on as many lines as it needs.
_RECORD_CHIP_STYLE = (
    "<style>.st-key-record_fields [data-baseweb='tag']"
    "{max-width: 100%; height: auto;}"
    ".st-key-record_fields [data-baseweb='tag'] span"
    "{max-width: 100%; white-space: normal; overflow-wrap: anywhere;"
    " overflow: visible; text-overflow: clip;}</style>")


def _record_key(field):
    return f"record_{field}"


def _also_record(opt):
    """One optional selector; hiding a field preserves existing records."""
    key = "record_fields"
    definitions = custom_records.fields(opt, enabled=False)
    by_id = {f['id']: f for f in definitions}
    standard = [f for f in RECORD_FIELDS if f != 'actual']
    options = standard + list(by_id)
    st.session_state.setdefault(key, [f for f in standard if opt.records(f)]
                                + [f['id'] for f in definitions if f['enabled']])

    if any(f not in options for f in st.session_state[key]):
        st.session_state[key] = [f for f in st.session_state[key] if f in options]

    def _save():
        selected = set(st.session_state.get(key, []))
        changed = False
        for field in standard:
            changed = opt.set_records(field, field in selected) or changed
        custom_records.set_enabled(opt, selected)
        if saved_ok(opt):
            flash("success", wording.RECORDS_UPDATED)

    names = [f['name'] for f in definitions]
    # S13: a chip shows its whole field name; Streamlit cuts a chip at a
    # fixed width ("Water temperatu…").
    st.html(_RECORD_CHIP_STYLE)
    st.multiselect(wording.ALSO_RECORD_LABEL, options, key=key,
                   format_func=lambda field: (wording.RECORD_SCOPE_LABELS[field] if field in standard
                       else wording.record_chip(
                               by_id[field]['name'], by_id[field]['scope'], opt,
                               name_twice=names.count(by_id[field]['name']) > 1)),
                   help=wording.ALSO_RECORD_HELP, on_change=_save,
                   placeholder=wording.CHOOSE_OPTIONS_PLACEHOLDER)
    if opt.records("lot"):
        st.caption(wording.LOT_LOCATION_HELP)
    st.caption(wording.RECORDING_GUIDANCE, help=wording.RECORDING_GUIDANCE_HELP)
    custom_records.setup(opt)
    def _save_actual():
        opt.set_records('actual', st.session_state['record_actual'])
        saved_ok(opt)
    st.session_state.setdefault('record_actual', opt.records('actual'))
    # Its "?" says what it does; the same words as a caption under it
    # were the same sentence twice (N19).
    st.checkbox(wording.ACTUAL_RECORD_OPTION, key='record_actual',
                help=wording.ACTUAL_RECORD_HELP, on_change=_save_actual)


_METHOD_BOX = "method_box"


def _method_editor(opt):
    """How the formulation is made, in the order the bench does it: one text
    area, saved the moment it loses focus, printed on the Round sheet.

    A text area rather than the targets note's one-line box with its own
    Add/Edit pair: a method is six lines, and the page that carries it to
    the bench prints them one to a row. It saves on change, which is what
    every other box in this tier does, and the flash is the only line it
    owes.
    """
    st.session_state.setdefault(_METHOD_BOX, getattr(opt, 'method', "") or "")

    def _save():
        typed = str(st.session_state.get(_METHOD_BOX) or "").strip()
        had = bool(getattr(opt, 'method', ""))
        if typed == (getattr(opt, 'method', "") or ""):
            return
        opt.set_method(typed)
        if saved_ok(opt):
            flash("success",
                  wording.METHOD_SAVED if typed
                  else (wording.METHOD_CLEARED if had else wording.METHOD_SAVED))

    st.text_area(wording.METHOD_LABEL, key=_METHOD_BOX,
                 help=wording.METHOD_HELP,
                 placeholder=wording.METHOD_PLACEHOLDER,
                 on_change=_save)


def _measurements(opt, storage):
    """The measurements, in a grid of their own.

    Share of score is the column that is typed into (spec 1.3): change one
    and the rest give way proportionally so the column still adds up to 100,
    and the app derives the importances from it. There is no Importance
    column any more, on this screen or on any sheet.

    Returns True while there is an edit in hand, for the same reason the
    grid above does.
    """
    st.subheader(wording.MEASUREMENTS_HEADER)
    # One line (spec 2026-09-30 §5, audit V18); the rest is behind each
    # column's "?".
    st.caption(wording.MEASUREMENT_GOAL_CAPTION, help=wording.MEASUREMENT_GOAL_HELP)
    st.caption(wording.EDITABLE_TABLE_HELP)
    saved = opt.measurement_grid_frame()
    opening, from_park = _opening_frame(MEAS_GRID_KEY, saved)
    edited = st.data_editor(
        opening, key=grid_key(MEAS_GRID_KEY),
        num_rows="dynamic",
        column_order=[wording.MEASUREMENT_COLUMN, wording.GOAL_LABEL,
                      wording.TARGET_LABEL, wording.SHARE_COLUMN,
                      wording.UNIT_LABEL, wording.LOWEST_MEASURABLE_LABEL,
                      wording.HIGHEST_MEASURABLE_LABEL],
        column_config=_measurement_columns(), width="stretch",
        height=grid_height(len(saved)), placeholder="")
    preview = opt.preview_measurement_shares(edited)
    if preview:
        typed = dict(zip(edited[wording.MEASUREMENT_COLUMN], edited[wording.SHARE_COLUMN]))
        adjusted = any(abs(float(typed.get(name, value)) - value) > 0.001 for name, value in preview.items())
        st.caption(wording.SHARE_SAVED_TOTAL if adjusted else wording.SHARE_TOTAL)
        if adjusted:
            st.caption(wording.SHARE_PREVIEW_HELP)
            st.dataframe(pd.DataFrame({wording.MEASUREMENT_COLUMN: list(preview),
                                       wording.SHARE_COLUMN: list(preview.values())}), hide_index=True, placeholder="")
    slot = st.empty()
    # Named, like the grid above: a measurement is what the reader calls
    # its row, and "Row 3:" sent them counting.
    _grid_errors(slot, _MEAS_ERRORS,
                 names=_row_names(edited, wording.MEASUREMENT_COLUMN))
    pending = _pending(saved, edited)
    _keep_pending(MEAS_GRID_KEY, pending, edited, from_park)
    if pending:
        st.caption(wording.unsaved_grid_caption(wording.MEASUREMENTS_HEADER))
        _save_measurements(opt, storage, edited, lit=not _ingredients_pending())
    else:
        _disarm_grid_deletion(MEAS_SAVE_KEY)
    return pending


def _ingredients_pending():
    """True when the grid above this one already has an edit in hand. Its
    Save is then the coloured one: a tab shows one at a time, and the one
    higher up the page is the one the reader is looking at."""
    return st.session_state.get(ING_PENDING_KEY, False)


def _save_measurements(opt, storage, edited, lit=True):
    """The one write the measurements grid makes. A deleted row is confirmed
    by name first, exactly as one on the grid above is."""
    deletions = opt.measurement_grid_deletions(edited)
    key = MEAS_SAVE_KEY
    _disarm_stale_deletion(key, deletions)
    lit = lit and not confirmation_open()
    if not deletions:
        _remember_armed_deletions(key, deletions)
        if _save_and_discard(key, MEAS_GRID_KEY, lit):
            _apply_measurement_grid(opt, storage, edited)
        return
    confirmed = confirm_action(
        key, wording.SAVE_CHANGES_BUTTON,
        wording.delete_measurement_warning(number_list(deletions),
                                           many=len(deletions) > 1),
        confirm_label=wording.YES_DELETE, primary=lit,
        disabled=other_confirmation(key))
    _remember_armed_deletions(key, deletions)
    if not confirmed:
        _discard_beside(key, MEAS_GRID_KEY)
        return
    _apply_measurement_grid(opt, storage, edited)


def _apply_measurement_grid(opt, storage, edited):
    """Write the measurements grid.

    A copy is kept before every deletion on this tab, history or not, and
    before any save that recalculates a score already stored — not before
    every save: a unit corrected on one row is not something to keep a copy
    of, and a copy per keystroke is a copy of nothing. Which of those it is
    is the model's answer, handed in as a callback so the grid is read once
    per save rather than planned twice.
    """
    before = best_formulation_no(opt)
    copied = []

    def keep_a_copy():
        storage.archive(opt.project_name, "pre_edit", copy=True)
        copied.append(True)

    try:
        errors, messages = opt.apply_measurement_grid(edited,
                                                      archive=keep_a_copy)
    except storage_backend.StorageError as e:
        st.error(str(e))
        return
    if errors:
        st.session_state[_MEAS_ERRORS] = errors
        st.rerun()
    if not saved_ok(opt):
        return
    move = best_move_sentence(before, best_formulation_no(opt))
    green = [i for i, (kind, _) in enumerate(messages) if kind == "success"]
    if green:
        # The copy and the best moving are facts about the save as a whole,
        # so they land once, on its last green line.
        kind, line = messages[green[-1]]
        messages[green[-1]] = (kind, " ".join(
            p for p in (line, move, COPY_KEPT if copied else "") if p))
    for kind, line in messages:
        flash(kind, line)
    clear_grid(MEAS_GRID_KEY)
    # Above the properties grid, so its record is about to be dropped:
    # turning its key over is what lets the frame it parked be drawn in its
    # place. Its rows are the ingredients, which this save does not touch.
    rekey_grid(PROP_GRID_KEY)
    st.session_state.pop(_armed_deletions_key(MEAS_SAVE_KEY), None)
    st.rerun()


def _add_property(opt):
    """Name a property in the app. A property used to arrive only as an extra
    column in an ingredient CSV, which meant a project without one could not
    limit sodium at all without going back to a spreadsheet."""
    a1, a2 = st.columns([3, 1])
    with a1:
        st.session_state.setdefault("prop_new", "")
        typed = st.text_input(wording.ADD_PROPERTY_LABEL,
                              key="prop_new",
                              # The name carries the unit: nothing else on the
                              # screen can say whether 450 is mg or a percent.
                              placeholder=wording.ADD_PROPERTY_PLACEHOLDER)
    with a2:
        # Grey, like every other Add on this tab: the one coloured button is
        # Continue at the foot.
        if st.button(wording.ADD_PROPERTY_BUTTON, key="add_property"):
            try:
                added = opt.add_property(typed)
            except ValueError as e:
                st.error(str(e))
            else:
                if saved_ok(opt):
                    flash("success", wording.property_added(added))
                    park_clear("prop_new", "")
                    # The grid below gains a column; a record of edits made
                    # against the old set of columns would be replayed onto
                    # the new one.
                    clear_grid(PROP_GRID_KEY)
                    st.rerun()


def _property_columns(properties):
    """The row column is the ingredient's name and cannot be typed into: the
    grid above owns the rows. Every other column is a property, and every
    cell under it is one figure."""
    columns = {wording.PROPERTIES_ROW_COLUMN: st.column_config.TextColumn(
        wording.PROPERTIES_ROW_COLUMN, disabled=True)}
    for prop in properties:
        columns[prop] = _number_column(prop)
    return columns


def _apply_property_grid(opt, edited):
    """Hand the finished properties grid to the model, and say what it did.

    One green line for the save as a whole, and none at all when nothing
    moved: a grid saved unchanged has written nothing to report.
    """
    errors, messages = opt.apply_property_grid(edited)
    if errors:
        st.session_state[_PROP_ERRORS] = errors
        st.rerun()
    if not saved_ok(opt):
        return
    for kind, line in messages:
        flash(kind, line)
    clear_grid(PROP_GRID_KEY)
    st.rerun()


def _delete_property(opt, storage, properties):
    """A property goes from a picker and one Delete, not from a Delete per
    row: the list is beside a grid that already names every property across
    its head, and a column of Delete buttons said each name twice.

    Drawn inside the `Delete a property` popover under the grid (S11), the
    picker above its Delete rather than beside it: in a column beside the
    picker, "Delete Sodium (mg per 100 g)" wrapped a word to a line."""
    # Assigned before the widget is created, which is the only moment
    # Streamlit allows it: the property the picker was left on may have just
    # been deleted, and a select box whose stored value is not in its options
    # refuses to draw at all.
    if st.session_state.get(_PROP_DELETE) not in properties:
        st.session_state.pop(_PROP_DELETE, None)
    prop = st.selectbox(wording.DELETE_PROPERTY_PICK_LABEL, properties,
                        placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER,
                        key=_PROP_DELETE)
    key = f"rm_prop_{prop}"
    # The question belongs to the property it was armed over. Pick another
    # and the question on screen is about one the picker no longer shows, so
    # it is taken down rather than left arming every coloured button away.
    armed = armed_confirmation()
    if armed != key and str(armed or "").startswith("rm_prop_"):
        disarm(armed)
    limits = sum(1 for c in opt.constraints
                 if str(c['metric']).strip().lower() == prop.lower())
    limits_text = plural(limits, wording.LIMIT) if limits else None
    confirmed = confirm_action(
        key, wording.delete_button(prop),
        wording.delete_property_warning(prop, limits_text),
        confirm_label=wording.YES_DELETE,
        disabled=other_confirmation(key))
    if not confirmed:
        return
    try:
        storage.archive(opt.project_name, "pre_delete", copy=True)
        gone_limits = opt.remove_property(prop)
    except (ValueError, storage_backend.StorageError) as e:
        st.error(str(e))
        return
    if saved_ok(opt):
        gone = (wording.limit_went_with_it(plural(len(gone_limits),
                                                  wording.LIMIT))
                if gone_limits else "")
        flash("success", wording.property_deleted(prop, gone))
        st.session_state[_PROP_DELETE_POPOVER_SHUT] = True
        # The grid has lost a column; a record of edits against the old one
        # would write a figure into a property that no longer exists.
        clear_grid(PROP_GRID_KEY)
        st.rerun()


def _properties(opt, storage):
    """Ingredient properties (optional), a fold of its own under the limits
    (S11): rows are the ingredients, columns
    are the properties, and a cell is that ingredient's figure per 100 g
    (spec 1.5). It replaces a fold holding a picker and one box per property
    — one ingredient at a time, with no way to read the column down.

    `Save properties` is a SECONDARY button that applies on the click, where
    the two grids above light a primary `Save changes` and hand the foot's
    Continue aside. Two reasons, and both are about the one lit button. This
    grid lives inside a collapsed expander, so a primary Save here would be
    the tab's coloured button hidden inside a fold — the reader would see a
    grey Continue and nothing lit anywhere. And a third pending flag would
    have to be threaded through the topmost-grid rule to keep the count at
    one. The unsaved line below still says nothing is written while typing;
    what is typed survives until it is saved or the project changes.

    The fold's own name is its heading; a "Properties" heading inside it
    said it twice. A project with no property yet still gets the fold, with
    only its New property box: that box is the one place a property is
    named, and the limit builder above points here.
    """
    properties = opt.grid_properties()
    # Every property the project knows, the row-column name included: a
    # property named "Ingredient" can only have arrived as a column of an
    # old ingredient file (the app itself refuses that name for a new one),
    # and it deletes the same way as any other even though it never shows
    # on the grid above.
    all_properties = opt.properties()
    names = opt.property_grid_names()
    if properties and names:
        # Property names carry their own basis as often as not ("Fat per
        # 100 g"), and a caption that then adds ", per 100 g" said it twice.
        said_already = all("per 100 g" in prop.lower() for prop in properties)
        st.caption(wording.properties_grid_caption(said_already))
        saved = opt.property_grid_frame()
        # The third grid on this tab keeps its edit the same way the two
        # above it do: a Save or a Discard up there reruns before this one
        # is drawn, and Streamlit throws away the entry of a widget the run
        # never created. It carries a banner of its own, so it has to be
        # able to keep what the banner promises.
        st.caption(wording.EDITABLE_TABLE_HELP)
        opening, from_park = _opening_frame(PROP_GRID_KEY, saved)
        edited = st.data_editor(
            opening, key=grid_key(PROP_GRID_KEY), num_rows="fixed",
            column_config=_property_columns(properties),
            width="stretch",
            height=table_height(max(len(saved), 1), max_rows=20), placeholder="")
        slot = st.empty()
        _grid_errors(slot, _PROP_ERRORS,
                     names=_row_names(edited, wording.PROPERTIES_ROW_COLUMN))
        pending = _pending(saved, edited)
        _keep_pending(PROP_GRID_KEY, pending, edited, from_park)
        if pending:
            st.caption(wording.unsaved_grid_caption(
                wording.PROPERTIES_NAME))
        if st.button(wording.SAVE_PROPERTIES_BUTTON, key="save_properties",
                     disabled=confirmation_open()):
            _apply_property_grid(opt, edited)
    _add_property(opt)
    if all_properties:
        # Assigned before the popover is drawn, the only moment Streamlit
        # allows it: a delete that landed shuts it.
        if st.session_state.pop(_PROP_DELETE_POPOVER_SHUT, False):
            st.session_state[_PROP_DELETE_POPOVER] = False
        with st.popover(wording.DELETE_PROPERTY_POPOVER, key=_PROP_DELETE_POPOVER,
                        on_change=_delete_popover_toggled):
            _delete_property(opt, storage, all_properties)


def _delete_popover_toggled():
    """Shutting `Delete a property` while its question is up is a Cancel.
    Left armed, the question would sit unseen inside a shut popover, with
    every coloured button on the tab grey behind it."""
    if st.session_state.get(_PROP_DELETE_POPOVER):
        return
    armed = armed_confirmation()
    if str(armed or "").startswith("rm_prop_"):
        disarm(armed)


def _property_limits(opt):
    """The finished-product limit, and the properties it is written
    against. Ingredients only: a property is a value each ingredient carries,
    and a process setting is weighed into nothing."""
    st.markdown(wording.FINISHED_PRODUCT_LIMIT_HEADING)
    # Per 100 g of what you make, not a total that grows with the formulation:
    # the same limit then means the same thing at 100 g and at 10 kg. Written
    # in the unit the ingredients are actually in. While the ingredients
    # differ, there is no 100 of anything yet — but that is already said
    # once, by the Default batch size box above (wording.NEEDS_ONE_UNIT), so
    # nothing is drawn here rather than saying it again in different words.
    unit = opt.one_amount_unit()
    if unit is not None:
        st.caption(wording.per_100_caption(unit or 'g'))
    properties = opt.grid_properties()
    if not properties:
        # The grid that names one is in the fold below, so the line points
        # at it rather than leaving an empty picker on screen.
        st.caption(wording.NO_PROPERTIES_YET_CAPTION)
        return
    metric = st.selectbox(wording.INGREDIENT_PROPERTY_LABEL, properties,
                          placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER,
                          key="prop_metric")
    st.caption(wording.LIMIT_BOUND_HELP, help=wording.LIMIT_BOUND_DETAIL)
    p1, p2 = st.columns(2)
    with p1:
        st.session_state.setdefault("prop_min", None)
        st.number_input(wording.per_100_box_label(wording.AT_LEAST_LABEL,
                                                 unit or 'g'),
                        placeholder=wording.NO_LIMIT_PLACEHOLDER,
                       key="prop_min")
    with p2:
        st.session_state.setdefault("prop_max", None)
        st.number_input(wording.per_100_box_label(wording.AT_MOST_LABEL,
                                                 unit or 'g'),
                        placeholder=wording.NO_LIMIT_PLACEHOLDER,
                       key="prop_max")
    if st.button(wording.ADD_PROPERTY_LIMIT_BUTTON, key="add_property_limit"):
        low, high = st.session_state["prop_min"], st.session_state["prop_max"]
        if low is None and high is None:
            st.error(wording.ENTER_LOWEST_HIGHEST_ERROR)
        else:
            try:
                opt.add_constraint(metric, min_val=low, max_val=high)
            except ValueError as e:
                st.error(str(e))
            else:
                _report_limit(opt, wording.limit_added_on(metric))


def _limit_gap_tail(opt, metric):
    """'· Water has no figure for it and counts as 0.' — the ingredients
    this limit is silently reading as zeroes. A limit that looks satisfied
    because half the formulation was never given a figure is the one way this
    arithmetic lies."""
    gaps = opt.ingredients_without_property(metric)
    if not gaps:
        return ""
    many = len(gaps) > 1
    return wording.limit_gap_tail(number_list(gaps) if many else gaps[0], many)


def _limits(opt, storage):
    """Limits, inside Ingredient limits (optional): the two limit builders
    and the limits already set. The fold's name is the heading; a second
    "Limits (optional)" inside it said it twice (S11).
    """
    # A limit is a sum, and a sum only has a unit when the ingredients share
    # one. When they do not, the labels stay bare and the limit itself is
    # refused in words that name the ingredient to re-enter.
    unit = opt.one_amount_unit() or ""
    # Both kinds of limit are about what you weigh out, so a project that
    # weighs nothing out — a fermentation run of settings alone — is not
    # offered the section at all. A setting's own Lowest and Highest are its
    # bounds.
    if not opt.has_ingredients():
        return
    # "of your ingredients", not "from your ingredient file": a property
    # is named in the app as often as it arrives in a file, and the grid
    # that names one is in the fold below this one.
    st.caption(wording.for_project(opt, wording.LIMITS_CAPTION),
               help=wording.for_project(opt, wording.LIMITS_HELP))

    _property_limits(opt)

    # A limit written before 0.3.0 was a total, and the file does not say
    # so; the same stored number now means a per-100 g average. Said once,
    # above the list, and only while such a limit is still there.
    if any(c.get('basis') != 'per_100' for c in opt.constraints):
        st.caption(wording.old_limit_basis_caption(opt.one_amount_unit() or 'g'))

    for i, constraint in enumerate(opt.constraints):
        c1, c2 = st.columns([3, 1])
        with c1:
            bounds = ([wording.at_least(constraint['min'])]
                      if constraint['min'] is not None else [])
            bounds += ([wording.at_most(constraint['max'])]
                       if constraint['max'] is not None else [])
            st.text(f"{constraint['metric']}: {' and '.join(bounds)}"
                    + _limit_gap_tail(opt, constraint['metric']))
        with c2:
            _delete_limit(opt, storage, f"rm_constr_{i}",
                          constraint['metric'],
                          lambda i=i: opt.remove_constraint(i))

    names = opt.quantity_limit_choices()

    # ONE amount limit, on the ingredients the user names. The total
    # over ALL of them is not written here — it is the Default batch size
    # box at the top of this expander, and this picker asks for a choice
    # like every other picker in the app.
    st.markdown(wording.LIMIT_ON_CHOSEN_INGREDIENTS_HEADING)
    picked = st.multiselect(wording.INGREDIENTS_TO_LIMIT_LABEL, names,
                            key="qty_pick",
                            placeholder=wording.CHOOSE_MANY_PLACEHOLDER)
    # % of batch size is a Unit choice beside the plain one, offered only
    # while there is a default batch size to be a percent OF — without one
    # there is nothing the choice could mean.
    percent_offered = opt.has_formulation_total()
    # One control for one idea: "Limit is" asks what SHAPE this limit is,
    # and only the boxes that shape needs are drawn. Three number boxes side
    # side asked the reader to pick a combination and then refused the ones
    # that do not exist.
    k1, k2 = st.columns(2)
    with k1:
        st.session_state.setdefault("qc_kind", wording.LIMIT_KIND_AT_MOST)
        kind = st.selectbox(wording.LIMIT_KIND_LABEL, wording.LIMIT_KINDS,
                            placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER,
                            key="qc_kind")
    with k2:
        if percent_offered:
            st.session_state.setdefault("qc_unit", unit)
            chosen_unit = st.selectbox(
                wording.LIMIT_WRITTEN_AS_LABEL,
                [unit, wording.PERCENT_OF_BATCH_SIZE_UNIT],
                placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER, key="qc_unit")
        else:
            st.session_state.pop("qc_unit", None)
            chosen_unit = unit
    is_percent = chosen_unit == wording.PERCENT_OF_BATCH_SIZE_UNIT
    box_unit = "%" if is_percent else unit
    between = kind == wording.LIMIT_KIND_BETWEEN
    st.session_state.setdefault("qc_min", None)
    st.session_state.setdefault("qc_max", None)
    if between:
        q1, q2 = st.columns(2)
        with q1:
            st.number_input(
                f"{wording.AT_LEAST_LABEL}{_unit_suffix(box_unit)}",
                placeholder=wording.NO_LIMIT_PLACEHOLDER, key="qc_min")
        with q2:
            st.number_input(
                f"{wording.AT_MOST_LABEL}{_unit_suffix(box_unit)}",
                placeholder=wording.NO_LIMIT_PLACEHOLDER, key="qc_max")
    else:
        st.session_state.setdefault("qc_one", None)
        st.number_input(f"{kind}{_unit_suffix(box_unit)}",
                        placeholder=wording.NO_LIMIT_PLACEHOLDER,
                        key="qc_one")
    # Nothing picked is no longer "every ingredient": the total over all
    # of them has its own box above, and a picker that quietly meant all
    # eight while showing none was the harder half of that one idea to read.
    if st.button(wording.ADD_INGREDIENT_LIMIT_BUTTON, key="add_amount_limit",
                 disabled=not picked) and picked:
        one = st.session_state.get("qc_one")
        low = st.session_state["qc_min"] if between else (
            one if kind == wording.LIMIT_KIND_AT_LEAST else None)
        high = st.session_state["qc_max"] if between else (
            one if kind == wording.LIMIT_KIND_AT_MOST else None)
        exact = None if between or kind != wording.LIMIT_KIND_EXACTLY else one
        if low is None and high is None and exact is None:
            st.error(wording.limit_number_needed(kind))
        else:
            try:
                opt.add_chosen_quantity_constraint(picked, min_val=low, max_val=high,
                                            exactly=exact, percent=is_percent)
            except ValueError as e:
                st.error(str(e))
            else:
                _report_limit(opt,
                              wording.limit_added_on(" + ".join(picked)))

    for i, qc in enumerate(getattr(opt, "quantity_constraints", [])):
        if qc.get('source') == 'formulation_total':
            # Not listed at all. The default batch size is answered in its
            # own box at the top of this expander, with a help line that
            # says what it does; a third mention here, read-only, with a
            # caption telling the reader to go back up and empty a box, was
            # the one the reader could not act on where it stood.
            continue
        l1, l2 = st.columns([3, 1])
        with l1:
            # One line per limit, written by the optimizer: a limit sums
            # ingredients that share a unit, so it is written in that
            # unit ("at most 400 g", never a bare 400).
            st.text(opt.limit_text(qc))
        with l2:
            _delete_limit(opt, storage, f"rm_qc_{i}", _limit_who(opt, qc),
                          lambda i=i: opt.remove_quantity_constraint(i))


def _option_label(option):
    """A model option as its dropdown shows it; the value kept is the id."""
    return wording.MODEL_OPTION_LABELS.get(option, option)


def _prior_label(option):
    """A lengthscale prior option as its dropdown shows it: its words agree
    with the prior's own noun (feminine in Spanish)."""
    return wording.LENGTHSCALE_PRIOR_OPTION_LABELS.get(option, _option_label(option))


def _advanced(opt):
    """The bottom tier (spec 1.5): the model settings and the two
    explanations, in one small fold at the very foot of the tab.

    The explanations are plain markdown lists rather than folds of their own
    — Streamlit cannot nest an expander in an expander, and three things to
    open before the first sentence is the state this tier exists to end.
    """
    with st.expander(wording.ADVANCED_EXPANDER):
        st.markdown(wording.HOW_IT_WORKS_HEADING)
        st.markdown("\n".join("- " + line for line in HOW_IT_WORKS))
        st.markdown(wording.for_project(opt, wording.HOW_FORMULATIONS_CHOSEN_HEADING))
        st.caption(wording.STANDARD_VS_EXPERT_CAPTION)
        current = getattr(opt, "bo_config", None)
        # The radio's label is collapsed: the section it is the only control
        # in already names it, and a heading repeated as a label reads as two
        # things.
        mode = st.radio(wording.for_project(opt, wording.HOW_FORMULATIONS_CHOSEN_LABEL),
                        [wording.STANDARD_DEFAULT_OPTION, wording.EXPERT_SELECTED_OPTION],
                        index=1 if current else 0, key="bo_cfg_mode",
                        horizontal=True, label_visibility="collapsed")
        if mode == wording.STANDARD_DEFAULT_OPTION:
            if current is not None and st.button(wording.REVERT_TO_STANDARD_BUTTON,
                                                 key="bo_revert"):
                opt.set_bo_config(None)
                if saved_ok(opt):
                    flash("success", wording.USING_DEFAULT_MODEL_SETTINGS)
                    st.rerun()
        else:
            b1, b2 = st.columns(2)
            with b1:
                kernel = st.selectbox(wording.KERNEL_LABEL,
                                      wording.KERNEL_OPTIONS,
                                      format_func=_option_label,
                                      placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER,
                                      key="bo_kernel")
                prior = st.selectbox(wording.LENGTHSCALE_PRIOR_LABEL,
                                     wording.LENGTHSCALE_PRIOR_OPTIONS,
                                     format_func=_prior_label,
                                     placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER,
                                     key="bo_prior")
            with b2:
                noise = st.selectbox(wording.NOISE_LABEL,
                                     wording.NOISE_OPTIONS,
                                     format_func=_option_label,
                                     placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER,
                                     key="bo_noise")
                acq = st.selectbox(wording.ACQUISITION_LABEL,
                                   wording.ACQUISITION_OPTIONS,
                                   format_func=_option_label,
                                   placeholder=wording.CHOOSE_AN_OPTION_PLACEHOLDER,
                                   key="bo_acq")
            st.caption(wording.FIXED_TINY_NOISE_CAPTION)
            if st.button(wording.APPLY_EXPERT_SETTINGS_BUTTON, key="bo_apply"):
                opt.set_bo_config({"kernel": kernel, "lengthscale_prior": prior,
                                   "noise": noise, "acquisition": acq})
                if saved_ok(opt):
                    flash("success", wording.MODEL_SETTINGS_UPDATED)
                    st.rerun()
            if st.checkbox(wording.PASTE_EXPERT_SETTINGS_CHECKBOX, key="bo_paste"):
                text = st.text_area(
                    wording.EXPERT_SETTINGS_JSON_LABEL,
                    value='{"kernel": "matern52", "lengthscale_prior": "default", '
                          '"noise": "default", "acquisition": "qlognei"}',
                    key="bo_json",
                )
                if st.button(wording.APPLY_PASTED_SETTINGS_BUTTON, key="bo_apply_json"):
                    try:
                        opt.set_bo_config(json.loads(text))
                    except Exception as e:
                        st.error(wording.invalid_json(e))
                    else:
                        if saved_ok(opt):
                            flash("success", wording.MODEL_SETTINGS_UPDATED)
                            st.rerun()
        # Only under Standard: with the boxes on screen this line repeats
        # what they already show, four values at a time.
        if current and mode == wording.STANDARD_DEFAULT_OPTION:
            st.caption(wording.for_project(opt, wording.IN_USE_PREFIX
                       + ", ".join(f"{k}: {v}" for k, v in current.items())))

        with st.popover(wording.SCORING_DETAILS_CHECKBOX):
            # The formula line moved here from under the measurements grid
            # (spec 2026-09-30 §5, audit V18).
            if opt.objectives:
                st.caption(opt.score_function_line())
            st.markdown(wording.HOW_CLOSENESS_HEADING)
            st.markdown("\n".join("- " + line for line in HOW_CLOSENESS))


# What counts as a limit still being written: anything typed into the
# ingredient-limit form, or into the property-limit form beside it. Read on
# every run, before the expander is drawn. The New property box is the
# properties fold's (_properties_in_hand).
_LIMIT_FORM_KEYS = ("qty_pick", "qc_min", "qc_max", "qc_one",
                    "prop_min", "prop_max")


def _limit_half_written():
    """True while a limit form holds something the reader has typed, so the
    tier it lives in stays open across the rerun its own pickers cause."""
    for key in _LIMIT_FORM_KEYS:
        value = st.session_state.get(key)
        if value is None or value == "" or value == []:
            continue
        return True
    return False


def _properties_in_hand():
    """True while the properties fold holds something unfinished — an
    unsaved edit in its grid, the refusals its Save left, a name typed into
    New property, `Delete a property` open, or a property delete waiting on
    its Yes — so the fold stays open across the rerun that work causes
    (S11)."""
    armed = str(armed_confirmation() or "")
    # The click that arms a delete is filed under its button's key before
    # the fold is drawn (see confirm_action), so the arming run counts too.
    arming = any(str(k).startswith("rm_prop_") and str(k).endswith("__btn")
                 and st.session_state.get(k) is True
                 for k in list(st.session_state.keys()))
    return (armed.startswith("rm_prop_") or arming
            or bool(st.session_state.get(_PROP_DELETE_POPOVER))
            or st.session_state.get(parked_grid_key(PROP_GRID_KEY)) is not None
            or bool(st.session_state.get(_PROP_ERRORS))
            or bool(st.session_state.get("prop_new")))


# The project whose properties fold has had work in hand this session. Once
# it has, the fold is drawn open for the rest of the session: Streamlit shuts
# an open fold whose `expanded` turns from True to False, so a rule that let
# go the moment the work was done shut the fold under the reader's hand —
# on Cancel, on closing `Delete a property`, on the Save itself. The reader
# can still shut it by hand.
_PROP_FOLD_KEPT_OPEN = "_prop_fold_kept_open"


def _properties_fold_open(opt):
    name = getattr(opt, "project_name", None)
    if _properties_in_hand():
        st.session_state[_PROP_FOLD_KEPT_OPEN] = name
    return st.session_state.get(_PROP_FOLD_KEPT_OPEN, object()) == name


def _more_settings(opt, storage):
    """Shared preparation and records, separated from optional ingredient limits.

    Keep the limits section open while a limit is being entered, and the
    properties section while its grid or delete is in hand.
    """
    with st.expander(wording.MORE_SETTINGS_EXPANDER):
        _formulation_total(opt)
        # v3: no Tasting noise here. The app keeps it internal, at its
        # default (insights.assumed_noise: 1 point unless Repeats measure
        # it); nothing on Set up speaks of noise or of when to stop.
        _method_editor(opt)
        _also_record(opt)
        _targets_source_editor(opt)
    if opt.has_ingredients():
        with st.expander(wording.INGREDIENT_LIMITS_EXPANDER,
                         expanded=_limit_half_written()):
            _limits(opt, storage)
        # Its own fold, directly under the limits (S11): the limits fold
        # read as three sections deep with the grid at its foot.
        with st.expander(wording.INGREDIENT_PROPERTIES_EXPANDER,
                         expanded=_properties_fold_open(opt)):
            _properties(opt, storage)


def _foot_label(opt):
    """Where the foot goes, said as it is (spec 2026-09-30 §5, audit V5,
    review M16): back to the open Round, the way Results says it, or on to
    Make a round. It never generates anything itself."""
    if opt.pending_batch:
        return wording.back_to_batch_label(opt.pending_batch_no, len(open_rows(opt)))
    return wording.NEXT_MAKE_A_ROUND


def _foot(opt, pending=False):
    ready, missing = readiness(opt, here=True)
    # While a confirmation is armed, its "Yes" is the one coloured button and
    # answering it is the one thing to do; moving on can wait a click. An
    # unsaved grid is the same case: its `Save changes` is the lit one, and
    # Continue would leave the tab and throw the edit away.
    lit = ready and not confirmation_open() and not pending
    if st.button(wording.for_project(opt, _foot_label(opt)),
                 type="primary" if lit else "secondary",
                 disabled=not lit, key="continue_to_batch") and lit:
        go_to_tab(TAB_BATCH)
    if not ready:
        st.caption(missing)


def render(opt, storage):
    # A new project's one top line says the first step (spec 2026-09-30 §5,
    # audit V4); Import is lit beside the grid until there is a row.
    empty = not opt.variables
    if empty:
        st.caption(wording.setup_first_line(
            settings_only=not opt.has_ingredients() and bool(opt._process_settings())))
    elif not opt.X_history and not opt.pending_batch:
        st.caption(wording.for_project(opt, wording.PROCESS_STUDY_INTRO if not opt.has_ingredients() and opt._process_settings()
                   else wording.SETUP_INTRO))
    pending, captions = _variables(opt, storage)
    st.divider()
    pending = _measurements(opt, storage) or pending
    st.divider()
    _more_settings(opt, storage)
    # Past the one rerun tab 1 raises from inside Preparation and records, so the line
    # that box left behind has been on screen and is done with.
    st.session_state.pop(_REST_ROW_LINE, None)
    # Written now, not where they appear: the Default batch size box is in
    # Preparation and records, and a caption drawn before it read the old number on
    # the very run the reader changed it.
    with captions:
        # Every calculated row says what its calculation comes to, in
        # numbers, at the size those numbers are read against; then the one
        # line that says how to write one, whether or not any row has.
        # The one Calculation line is the grid's own (audit V19): the
        # second one here said it again.
        for line in opt.worked_out_captions():
            st.caption(line)
        help_col, import_col = st.columns(2)
        with help_col:
            if opt.has_ingredients():
                with st.popover(wording.RULE_GUIDE_LABEL, width="stretch"):
                    st.markdown(wording.RULE_GUIDE)
                    with st.expander(wording.CALCULATION_SYNTAX_LABEL):
                        st.markdown(wording.CALCULATION_SYNTAX_DETAILS)
        with import_col:
            lit = empty and not confirmation_open() and not pending
            with st.popover(wording.UPLOAD_INGREDIENTS_EXPANDER, width="stretch",
                            type="primary" if lit else "secondary"):
                _upload_ingredients(opt)
    _advanced(opt)
    st.divider()
    _foot(opt, pending)
