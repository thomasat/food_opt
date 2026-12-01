"""Small Streamlit UI patterns shared across app.py.

Why this exists: Streamlit discards everything rendered in a run that ends in
st.rerun(), so `st.success("Saved"); st.rerun()` shows nothing. The audit found
14 such sites. flash() queues the message in session state; render_flash() at
the top of the script shows it on the next run.
"""
import csv
import io
import json
import re
from datetime import datetime

import pandas as pd
import streamlit as st

import sample_projects
import wording
# join_unit, goal_line and the two number formatters live in food_bo (they are
# pure data formatting, and closeness_details, the batch table and the
# what-is-it-trying column all need them there); the tab modules import them
# from here so there is one import site for screen helpers.
from food_bo import (  # noqa: F401  (re-exported)
    amount_range_placeholder, entry_label, fmt_amount, fmt_setting, goal_line,
    join_unit, label_with_unit, number_list, outside_message, scale_outside_message,
    unit_after_number,
)
# Every word below lives in wording.py; these three names stay importable
# from here because ui_setup.py, ui_results.py and app.py already do
# `from ui_helpers import TAB_BATCH` and the like.
from wording import COPY_KEPT, TAB_BATCH, TAB_RESULTS, TAB_SETUP  # noqa: F401

# food_bo's goal words ('Prefer higher values', the workbook's and Set up's
# Goal option) said as the Results headers and the score fold say them:
# 'Higher is better' / 'Lower is better'. A target stays 'Target 6 N'.
_GOAL_SHOWN = {
    wording.GOAL_LABELS['max']: wording.SCORE_GOAL_HIGHER,
    wording.GOAL_LABELS['min']: wording.SCORE_GOAL_LOWER,
}


def goal_shown(goal):
    """A measurement's goal for a screen: `goal` is the objective dict or
    food_bo's goal text (closeness_details' 'goal'). 'Higher is better',
    'Lower is better' or the target, e.g. 'Target 6 N'."""
    text = goal_line(goal) if isinstance(goal, dict) else goal
    return _GOAL_SHOWN.get(text, text)


_FLASH_KEY = "_flash_messages"
# The sticky messages on screen now (0.8.0 e2e fixes B3, review I10): what
# render_flash showed with sticky=True, the tab it showed them on, and where.
_STICKY_KEY = "_flash_sticky"
# Set for one run by a rerun the app makes itself (app_rerun).
APP_RERUN_KEY = "_app_rerun"


def flash(kind, message, sticky=False, place=None):
    """Queue a message for the top of the NEXT run. Call right before st.rerun().

    kind: "success" | "info" | "warning" | "error"

    `sticky` (0.8.0 e2e fixes B3, review I10): the message stays on screen
    through the reruns the app makes itself (app_rerun: Insights' poller
    and keep_up as fits land took a "Round 6 recorded." down after about
    2.8 s, 01 O3) and comes down at the user's next action: any rerun the
    app did not make (a click, a widget, a fold that reruns), the next
    flash or go_to_tab. `place`: the keyed slot it is drawn in
    (render_flash(place=…)), None for the top of the page.
    """
    if kind not in ("success", "info", "warning", "error"):
        raise ValueError(f"unknown flash kind {kind!r}")
    # The next message replaces the one that stayed.
    st.session_state.pop(_STICKY_KEY, None)
    st.session_state.setdefault(_FLASH_KEY, []).append((kind, message, bool(sticky), place))


def _shown_tab():
    """The tab this run draws: a move go_to_tab asked for lands on it."""
    return st.session_state.get("_pending_tab") or st.session_state.get("main_tab")


def render_flash(box=None, place=None):
    """Show and clear queued messages, and return the container they went into.

    The messages always render inside one container, so the page keeps the
    same shape whether or not a message is showing. Rendering them as bare
    top-level elements shifted everything below by one slot on the run that
    cleared them, which made the browser rebuild the tabs and drop the user
    back to the first tab (seen right after opening a project and clicking
    Generate).

    Pass the container back to drain messages queued LATER in the same run —
    the sidebar runs after this point and can discard an unmakeable batch,
    and that notice belongs above the tabs on this run, not the next one.
    Such a second drain never draws the sticky messages again.

    `place`: draw only the messages queued for that slot (flash(place=…));
    None, the top of the page. With nothing queued for it, the sticky
    messages shown there last are drawn again on a rerun the app made
    itself (app_rerun); the top-of-page call, first in every run, takes
    them down on any other run with nothing newly queued, which is the
    user's next action (review I10; integration of the e2e fixes).
    """
    again = box is None
    box = st.container() if box is None else box
    queue = [_entry(item) for item in st.session_state.pop(_FLASH_KEY, [])]
    mine = [q for q in queue if q[3] == place]
    later = [q for q in queue if q[3] != place]
    if later:
        st.session_state[_FLASH_KEY] = later
    if again and place is None:
        # The run's first call decides: a run the app made keeps them; a
        # run that carries a newly queued message is that action's own
        # (flash() already took the older ones down); any other run is
        # the user's next action, which takes them down.
        app_made = st.session_state.pop(APP_RERUN_KEY, False)
        if not app_made and not queue:
            st.session_state.pop(_STICKY_KEY, None)
    stay = st.session_state.get(_STICKY_KEY)
    if stay is not None and stay["tab"] != _shown_tab():
        st.session_state.pop(_STICKY_KEY, None)
        stay = None
    with box:
        if mine:
            for kind, message, _, _ in mine:
                getattr(st, kind)(message)
            kept = [(k, m, p) for k, m, s, p in mine if s]
            if kept:
                items = [i for i in (stay or {}).get("items", []) if i[2] != place] + kept
                st.session_state[_STICKY_KEY] = {"tab": _shown_tab(), "items": items}
        elif again and stay is not None:
            for kind, message, where in stay["items"]:
                if where == place:
                    getattr(st, kind)(message)
    return box


def _entry(item):
    """A queued message as (kind, message, sticky, place), whatever shape it
    was queued in (a session from before sticky messages held pairs)."""
    item = tuple(item)
    return item + (False, None)[len(item) - 2:] if len(item) < 4 else item


def saved_ok(opt):
    """True when the write that just ran reached the file. A green 'Added ...'
    over a change that never saved is a lie, so every handler asks first."""
    if getattr(opt, "save_error", None):
        st.error(opt.save_error)
        return False
    return True


ARMED_KEY = "_armed_confirmation"


def armed_confirmation():
    """The key of the one confirmation that is armed, or None.

    One key rather than a scan of every `{key}__pending` flag. A scan answers
    differently depending on where in the script it is asked from — a flag is
    only set once its own confirm_action has run — so two confirmations could
    end up armed on one frame, each with its own coloured Yes and its own
    copy of the project. This key is the single answer everything reads."""
    return st.session_state.get(ARMED_KEY)


RESTORE_KEY = "_restore_candidate"


def restore_armed():
    """True while a checked saved copy is waiting for `Yes, replace`.

    Restore is the one confirmation that is not a confirm_action: it is drawn
    by hand in the sidebar because it has a file to read and a summary to
    show first. It is still a confirmation — it replaces the project and keeps
    a copy — so it counts as one everywhere ARMED_KEY does, and the rest of
    the app dims behind it."""
    return st.session_state.get(RESTORE_KEY) is not None


def _confirmation_arming():
    """True on the run that is PUTTING a confirmation up, before any
    confirm_action has recorded it.

    Streamlit files a button's value in session state under its own key
    before the button is created, so a click that is about to arm a
    question has already arrived by the time the script starts. Without
    this, everything drawn ABOVE the confirm_action that will arm — a
    grid's `Save changes`, the foot's Continue — was still drawn coloured
    on that one run, beside the coloured Yes below it. confirm_action makes
    the same reading about its own trigger; this is the same reading for
    the rest of the tab.
    """
    if armed_confirmation() is not None:
        return False
    return any(str(key).endswith("__btn") and value is True
               for key, value in st.session_state.items())


def confirmation_open():
    """True while a confirmation is armed — or is being armed on this very
    run. Its "Yes" is the lit button, and a tab never shows two coloured
    buttons at once, so every tab's own primary steps aside while one is on
    screen."""
    return (armed_confirmation() is not None or restore_armed()
            or _confirmation_arming())


def other_confirmation(key):
    """True while a DIFFERENT confirmation is armed. Two armed at once would
    put two coloured Yes buttons on the tab, each keeping its own copy, so
    arming one greys the other's button until it is answered."""
    armed = armed_confirmation()
    return (armed is not None and armed != key) or restore_armed()


def disarm(key):
    """Take down a confirmation whose question has gone off screen, and say
    whether there was one. Call it from the SAME call site that armed it.

    A confirmation is armed by one click and answered on a later run, so the
    control it belongs to has to still be on screen to draw its Cancel. Empty
    the picker it was armed on — or change the row — and ARMED_KEY stays set
    with nothing anywhere to answer it: every coloured button in the app goes
    grey behind a question the user cannot reach. Only the armed key's own
    site may do this; disarming another's would take a Yes off the screen
    while the user was reading it."""
    if armed_confirmation() != key:
        return False
    st.session_state.pop(f"{key}__pending", None)
    st.session_state.pop(ARMED_KEY, None)
    return True


def confirm_action(key, button_label, warning, confirm_label=wording.YES_CONTINUE,
                   disabled=False, preserve=False, primary=False, help=None):
    """Two-step confirmation for an irreversible action.

    Renders `button_label`. After it is clicked, shows `warning` above a
    primary confirm button and a Cancel button (a placeholder reserves the
    warning's position above the button row, and is filled only on runs
    where the user has not just confirmed, so the confirming run's element
    tree carries no warning). Returns True only on the run in which the user
    clicks the confirm button; the caller then performs the action, flashes
    a message, and reruns. `key` must be unique per call site. `preserve` is
    for a confirmation whose Cancel reruns ABOVE one of the tab forms — a
    sidebar one, whose rerun never reaches the tabs at all, and tab 2's
    `Generate a different batch`, which is asked before the result grid is
    drawn into its reserved slot. Streamlit discards the session-state entry
    of every widget a run did not create, so without it the Cancel empties
    the sheet the user has already half-recorded.

    `help` is the trigger's "?" (spec 2026-09-30 §4: Move to Not scored).

    `primary` colours the trigger. Every confirmation in the app is reached
    from a grey button — the coloured one is the Yes it leads to — except
    the grids' own `Save changes`, which IS the tab's one lit action while
    there is an edit in hand and happens to have a deleted row in it. Once
    the question is up, the Yes below is the coloured one and the trigger
    goes grey with everything else, so the tab never shows two.
    """
    pending_key = f"{key}__pending"
    btn_key = f"{key}__btn"
    # The click that puts the question up has already arrived by the time
    # the script runs, and Streamlit files it in session state under the
    # button's own key BEFORE the button is drawn. So the trigger knows, at
    # the moment it is drawn, whether the Yes below is about to be the
    # coloured one — without that, the one run that arms a question drew two
    # coloured buttons.
    arming = (bool(st.session_state.get(btn_key))
              and armed_confirmation() in (None, key))
    up_already = (armed_confirmation() == key
                  and st.session_state.get(pending_key))
    lit = primary and not (arming or up_already)
    if st.button(button_label, key=btn_key, disabled=disabled,
                 type="primary" if lit else "secondary", help=help):
        # One at a time. A click that arrives while another confirmation is
        # armed — a second click in the same frame, or a click already in
        # flight against a button this frame draws greyed — is ignored rather
        # than lighting a second Yes beside the first.
        if armed_confirmation() in (None, key):
            st.session_state[ARMED_KEY] = key
            st.session_state[pending_key] = True
    if armed_confirmation() != key or not st.session_state.get(pending_key):
        return False
    slot = st.empty()                      # reserves the position above the buttons
    c1, c2 = st.columns(2)
    with c1:
        confirmed = st.button(confirm_label, key=f"{key}__yes", type="primary",
                              width="stretch")
    with c2:
        if st.button(wording.CANCEL, key=f"{key}__no", width="stretch"):
            st.session_state[pending_key] = False
            st.session_state.pop(ARMED_KEY, None)
            if preserve:
                # This rerun happens above one of the tab forms; park what
                # they hold so the next run puts it back.
                preserve_tab_forms()
            st.rerun()
    if confirmed:
        st.session_state[pending_key] = False
        st.session_state.pop(ARMED_KEY, None)
        return True
    slot.warning(warning)                  # only on runs where the user has not confirmed
    return False


# The tab forms a rerun would otherwise throw away. Streamlit discards the
# session-state entry of every widget a run did not create, so a control that
# reruns from ABOVE one of these forms empties it: a Cancel in the sidebar
# (which runs before all three tabs) blanked the result grid and the open
# correction, and the `Whole batch` pick on tab 3 blanked the "already made"
# form directly beneath it.
_TAB_FORM_PREFIXES = ("own_", "past_", "correct_")
# The tab-form boxes whose keys fit none of those prefixes: the radio that
# chooses between typing a past formulation in and reading one off a CSV, the
# formulation total the open batch is shown and printed at, and how many
# formulations the next Generate will ask for. Named rather than swept in by
# prefix, because `add_past_formulation` beside the radio is a BUTTON, and a
# button's value cannot be assigned at all.
#
# Losing the formulation total is not a blank box: the batch table and the
# sheets silently go back to as-generated, and the bench weighs out different
# numbers from the ones that were on screen a click ago. Tab 1's own total
# box and the where-the-targets-come-from box are here for the same reason —
# both sit below the sidebar, so every sidebar Cancel ran above them.
_TAB_FORM_KEYS = ("add_past_mode", "scale_total", "how_many",
                  "formulation_total", "targets_source_box")
_GRID_KEY_RE = re.compile(r"^f\d+_")      # f7_Firmness, f7_note, f7_leave_out


def preserve_tab_forms():
    """Park every tab-form box at the value it is holding, so the next run
    puts it back. Call immediately before an st.rerun() raised anywhere above
    one of those forms. Parked, not merely left alone: an assignment made
    before the widget is created is the one way a value reaches the browser
    again."""
    for key in [k for k in st.session_state if isinstance(k, str)]:
        if (key.startswith(_TAB_FORM_PREFIXES) or key in _TAB_FORM_KEYS
                or _GRID_KEY_RE.match(key)):
            park_clear(key, st.session_state[key])


# Where a move between tabs lands (spec 2026-09-30-bo-views §5; 04 §5):
# "top", or the key of a container on the tab moved to. app.py scrolls there
# once, after the tabs are drawn, and forgets it.
SCROLL_KEY = "_scroll_to"
# The data_key Insights was last opened with (app.py): Make a round's E3
# link is not offered again until the data changes (04 §3, ping-pong).
INSIGHTS_OPENED_KEY = "_insights_opened"
# Review guide: the Round whose results were just saved (Save results or
# Save uploaded results, whole Round or part), until 4 · Review is opened.
# While it is set, Results' one lit button is "Review Round N" and the
# Review tab carries a dot.
REVIEW_DUE_KEY = "_review_due"
# The dot itself: CSS on the fourth tab's button, so its label (the tabs
# widget's value) never changes.
REVIEW_DOT_STYLE = """<style>
[data-testid="stTabs"] [role="tablist"] > button[role="tab"]:nth-of-type(4) p::after {
  content: " \\2022"; color: var(--st-primary-color, #ff4b4b);
}
</style>"""
# Screen readers read Streamlit's Material icon as its ligature text: every
# fold was heard as "keyboard_arrow_right New project" (the Windows UI
# Automation walk, 0.9.0). Drawn on every run as the sidebar's last element,
# the script hides each fold's icon from assistive tech (aria-hidden), now
# and as folds appear; the arrow still shows. Its own slot takes no space.
A11Y_MARK = "fo-a11y"
A11Y_SCRIPT = f"""<style>
[data-testid="stElementContainer"]:has([data-{A11Y_MARK}]) {{ display: none; }}
</style><span data-{A11Y_MARK}></span><script>
(function () {{
  const doc = window.parent.document;
  if (doc.body.dataset.foA11y) return;            // once per page
  doc.body.dataset.foA11y = "1";
  const quiet = () => doc.querySelectorAll(
    'summary [data-testid="stIconMaterial"]:not([aria-hidden])'
  ).forEach((icon) => icon.setAttribute("aria-hidden", "true"));
  quiet();
  new MutationObserver(quiet).observe(doc.body, {{childList: true, subtree: true}});
}})();
</script>"""
# Ftue fix C: a keyed expander carries no st-key- class in the page
# (Streamlit 1.55), so a fold the page scrolls to sits in a keyed container
# of its own: "Add a formulation to this round" (keyed, so it can be opened).
ADD_OWN_KEY = "add_own_fold"
ADD_OWN_PLACE = "add_own_place"


def go_to_tab(label, section="top"):
    """Move to another tab and rerun, landing at its top (or, `section`, at
    the container of that key). This is the ONLY
    way a flow changes tabs, and it is called from eight handlers only:
    Next: make a batch, Back to set up, Save results, Save uploaded
    results, Start the next batch, Change a measurement or an ingredient,
    Change the total, and opening a project. A set-up edit, Generate, a
    correction or a plain rerun must never call it, and neither must a
    handler whose write failed. Links the user clicks may open Insights
    (ask_tab); no flow moves there on its own.

    The move is deferred: the tabs widget already exists on this run, so
    assigning its key now would raise, and a write the frontend never asked
    for is ignored anyway. We park the target in "_pending_tab" and rerun;
    app.py drains it into "main_tab" BEFORE st.tabs renders, which is the one
    moment the widget takes a value from session state. A move made by the
    app used to land where the last tab was scrolled (after Save results,
    ~1,400 px down: 04 §1), so it now asks app.py to scroll to the top.
    The sticky messages already on screen come down (review I10); one
    queued by the same handler (Save results' own) is drawn on arrival."""
    st.session_state["_pending_tab"] = label
    st.session_state[SCROLL_KEY] = section
    st.session_state.pop(_STICKY_KEY, None)
    st.rerun()


def review_due(opt):
    """Review guide: the Round whose results were just saved, until 4 ·
    Review is opened (REVIEW_DUE_KEY), or None. Only a Round this project
    holds results for."""
    no = st.session_state.get(REVIEW_DUE_KEY)
    if no is None or no not in {int(b) for b in opt.batch_history if b is not None}:
        return None
    return no


def ask_tab(label, section="top", fold=None, state=None):
    """on_click of a link to another tab (spec 2026-09-30-bo-views §5; 04
    §5): the move, where to land (`section`: "top" or a container's key)
    and a fold to open (`fold`: a keyed expander's key; set before it is
    drawn, it opens). `state`: entries the tab moved to reads on arrival.
    A callback, not go_to_tab's
    st.rerun(): it runs before the script, so no half-typed form on the tab
    left is lost."""
    st.session_state["_pending_tab"] = label
    st.session_state[SCROLL_KEY] = section
    if fold:
        st.session_state[fold] = True
    for key, value in (state or {}).items():
        st.session_state[key] = value


def scroll_script(section, nonce):
    """The one-shot script app.py runs after the tabs are drawn (04 §5):
    scroll the page to its top, or bring the container keyed `section`
    into view, retrying for two seconds while Insights fills in. `nonce`
    makes each run's script new, so the browser runs it again.

    Ftue fix C: the container lands just under the app's header bar, not
    behind it (the Why fold's heading sat under the 60 px bar), and it is
    kept there for 8 seconds while the screen above it still fills in
    (a Round's predictions arriving moved the Add fold 55-430 px down after
    the landing), until the reader scrolls, clicks or types."""
    target = "" if section == "top" else f".st-key-{section}"
    return f"""<script>/* {nonce} */
(function go(n) {{
  const sel = {json.dumps(target)};
  const find = (q) => document.querySelector(q) || window.parent.document.querySelector(q);
  const main = find('[data-testid="stMain"]');
  if (!sel) {{ if (main) main.scrollTop = 0; return; }}
  const el = find(sel);
  if (!el) {{ if (n > 0) setTimeout(() => go(n - 1), 100); return; }}
  if (!main) {{ el.scrollIntoView({{block: "start"}}); return; }}
  const doc = main.ownerDocument;
  let stop = false;
  const quit = () => {{ stop = true; }};
  for (const kind of ["wheel", "touchstart", "keydown", "mousedown"])
    doc.addEventListener(kind, quit, {{once: true, capture: true}});
  (function follow(k) {{
    if (stop) return;
    const now = find(sel);
    if (now) {{
      const head = find('[data-testid="stHeader"]');
      const below = head ? head.getBoundingClientRect().height + 8 : 0;
      const off = now.getBoundingClientRect().top - main.getBoundingClientRect().top - below;
      if (Math.abs(off) > 2) main.scrollTop += off;
    }}
    if (k > 0) setTimeout(() => follow(k - 1), 100);
  }})(80);
}})(20);</script>"""


def open_rows(opt):
    """Rows of the open batch that have not been recorded yet. Three screens
    count them — the line under the title, the result grid on tab 2 and the
    foot of tab 3 — and they must agree."""
    recorded = {int(i) for i in opt.formulation_ids}
    recorded.update(int(r['formulation']) for r in opt.skipped)
    return [r for r in (opt.pending_batch or [])
            if r['formulation'] not in recorded]


def plural(n, word):
    """'1 formulation', '3 formulations' — never '1 formulation(s)'. The
    plural rule is the language's own (wording.plural)."""
    return wording.plural(n, word)


def number_format(printf):
    """A grid NumberColumn's `format`: `printf` ("%.2f") in English. In
    Spanish "localized", because a printf format always writes a point; the
    webview's own locale then writes "1,5" (spec §8)."""
    return "localized" if wording.LANGUAGE == "es" else printf


# Vega's number locale for Spain: a decimal comma and a point every three
# digits, as the webview writes them in the grids.
_SPANISH_CHART_LOCALE = {"number": {"decimal": ",", "thousands": ".",
                                    "grouping": [3], "currency": ["", " €"]}}


def localize_chart(chart):
    """`chart` with the language's number format for its axes, tooltips and
    format() labels. English: the same chart. Spanish: a decimal comma,
    added beside whatever config the chart already has (Altair's own
    configure() would replace it)."""
    if wording.LANGUAGE != "es":
        return chart
    import altair as alt
    out = chart.copy(deep=["config"])
    if out.config is alt.Undefined:
        out.config = alt.Config()
    out.config["locale"] = _SPANISH_CHART_LOCALE
    return out


def blank_amounts_message(opt, blank):
    """The refusal for a formulation typed with empty amount boxes, naming
    them. 0 is offered as the way to leave one out only while every blank
    row allows 0: a row whose Lowest is above 0 cannot be left out."""
    by_name = {var['name']: var for var in opt.variables}
    zero_allowed = all(
        float(by_name[name]['bounds'][0]) <= 0
        for name in blank if name in by_name)
    return wording.enter_amounts_for(number_list(blank), n=len(blank),
                                     zero_allowed=zero_allowed)


def scale_error(obj, value, label=None):
    """The refusal for a measured value outside its range, or '' when it fits.
    Results are never clamped: a firmness of 12 on a 0-10 range is either a
    typo or a range that is too narrow, and silently storing 10 hides both.

    `label` names the cell when the line is shown away from its box —
    'Formulation 4: Firmness' under a grid of several rows."""
    if value is None:
        return ""
    low, high = float(obj['min_val']), float(obj['max_val'])
    if low <= float(value) <= high:
        return ""
    return scale_outside_message(label or obj['name'], value, low, high,
                                 obj.get('unit'))


def bounds_caution(opt, name, value, scale=1.0):
    """The line for an amount outside what the project allows, or '' when it
    fits. Built by the same helper that refuses an out-of-range measurement,
    so the two sentences read alike.

    It is a warning, not a refusal, wherever it is shown: an imported amount
    is a fact about work already done, and a formulation of the user's own is
    a formulation they mean to make. Both teach the model more than a blank.
    """
    return opt.bounds_caution(name, value, scale)


def table_height(n_rows, max_rows=12):
    """Pixel height that shows up to max_rows rows of a st.dataframe without an
    inner scrollbar (35 px per row plus the header). Zero rows still get one
    row's height, so an empty table is not a sliver."""
    return 38 + 35 * max(1, min(int(n_rows), max_rows)) + 2


def saved_line(saved_at):
    """'Saved 14:32 · automatically, to this Mac', carrying the date when the
    last save was not today."""
    now = datetime.now().astimezone()
    if saved_at.date() == now.date():
        when = f"{saved_at:%H:%M}"
    else:
        when = f"{wording.day_month(saved_at)} {saved_at:%H:%M}"
    return wording.saved_line(when)


def copy_when(saved_at):
    """When one saved copy was made, for the line that offers it back:
    'today 21:58', or '12 Sep 21:58' once it is not today's."""
    now = datetime.now().astimezone()
    return wording.copy_when(f"{saved_at:%H:%M}",
                             today=saved_at.date() == now.date())


def clear_selection(key):
    """Ask for a select box to be emptied on the NEXT run.

    Popping a widget's key does not reach the browser: it keeps the old value
    and sends it back with the next click, so a row closed by Close reopened
    under the user's finger and swallowed that click. Assigning None instead is
    refused once the widget exists on this run. So the request is parked here
    and honoured by take_clear() just before the widget is created."""
    st.session_state[f"_clear_{key}"] = True


def park_clear(key, value):
    """Same request, for a box that empties to something other than None: a
    text box to "", a tick box to False, a number box to the value it opens
    with. This is what makes a project switch really empty the set-up and
    result forms in the browser — popping the key alone leaves the mounted
    widget to post its old value straight back."""
    st.session_state[f"_clear_{key}"] = ("value", value)


# The round screen's Batch size box. Named here rather than on tab 2,
# because tab 1 reads it too — a grid Save has to know whether the round it
# may be about to retire was being made to a size — and two screens reaching
# for one box by two spellings is a box neither of them owns.
BATCH_SIZE_KEY = "scale_total"


def typed_batch_size(opt):
    """What the Batch size box holds, or None while it is empty.

    Always None while the ingredients are not all in one unit: the box is
    not offered then, and a value left behind in it must not go on quietly
    meaning something on a screen nobody can see it acting on. A size of
    nothing is not a size either, so anything at or below zero reads as
    empty.
    """
    if opt.one_amount_unit() is None:
        return None
    value = st.session_state.get(BATCH_SIZE_KEY)
    if value is None or float(value) <= 0:
        return None
    return float(value)


def clear_scale_total():
    """Empty the round screen's own `Batch size` box for the next round.

    Parked, not popped. Popping a widget's key does not reach the browser —
    the mounted box posts its old value straight back — so a regenerated
    round came up re-sized to the size the round before it was made to, and
    the sheets were printed for it. The parked value lands before the box is
    drawn again (drain_clears).

    Call it AFTER preserve_tab_forms() wherever both are used: that parks
    every tab form at what it is still holding, which would put the old size
    back.
    """
    park_clear("scale_total", None)


def clear_formulation_total_box():
    """Empty Set up's `Default batch size` box.

    Parked for the same reason the round screen's is: popping a widget's key
    does not reach the browser, so a box left holding a size the project no
    longer has would write it straight back on the next run — and the notice
    saying the default went would be followed by the default coming back."""
    park_clear("formulation_total", None)


def take_clear(key, fresh=None):
    """Honour a pending clear. Call immediately BEFORE the widget is created.
    `fresh` is what a plain clear_selection should leave behind when the right
    empty value is only known here (the amount-unit box holds the newly opened
    project's unit)."""
    parked = st.session_state.pop(f"_clear_{key}", None)
    if parked is None:
        return
    if isinstance(parked, tuple) and parked and parked[0] == "value":
        st.session_state[key] = parked[1]
    else:
        st.session_state[key] = fresh


def drain_clears(fresh=None):
    """Honour every parked clear, at the one moment in a run when it is legal:
    the previous run's widgets are gone and this run's have not been created
    yet. app.py calls this once, just before the tabs render, which is what
    makes a project switch really empty the forms in the browser.

    `fresh` names the value for a plain clear_selection where only the caller
    knows it (the amount-unit box holds the newly opened project's unit).
    """
    fresh = fresh or {}
    for key in [k for k in st.session_state
                if isinstance(k, str) and k.startswith("_clear_")]:
        name = key[len("_clear_"):]
        take_clear(name, fresh.get(name))


def best_formulation_no(opt):
    """The number of the best formulation, or None. Three tabs name it —
    `Start from Best so far`, the biggest-changes line and every 'Best
    moved' sentence — and they must all mean the same formulation."""
    return opt.best_formulation_no()


def flash_waiting(opt, numbers, sticky=False):
    """One line per set of measurements the formulations just saved still
    wait for — 'Formulations 7–12 saved · waiting for Cook loss.' — not one
    per formulation. Queued after the round's own line, and as sticky as
    it is."""
    groups = {}
    for no in numbers:
        index = opt.index_of_formulation(no)
        if index is not None and not opt.fully_measured(index):
            groups.setdefault(tuple(opt.waiting_on(index)), []).append(no)
    for names, group in groups.items():
        flash("info", wording.saved_waiting(group, number_list(names)), sticky=sticky)


def waiting_text(opt, index):
    """What formulation `index` waits for, named — or None when it has
    all its results."""
    if opt.fully_measured(index):
        return None
    return number_list(opt.waiting_on(index))


def best_move_sentence(before, after):
    """'Best moved from Formulation 3 to Formulation 7.' or '' when it stayed."""
    if before is None or after is None or before == after:
        return ""
    return wording.best_moved(before, after)


def readiness(opt, here=False):
    """(ready, the missing item named) for the foot button on tab 1 and the
    Generate button on tab 2. Ready means something to vary — an ingredient
    OR a process setting — and at least one measurement.

    A fermentation project varies incubation temperature, time and culture
    dose and weighs nothing out; holding it incomplete until it listed an
    ingredient asked it to invent one."""
    if not opt.variables:
        return False, wording.NEED_A_VARIABLE
    if not opt.objectives:
        return False, wording.NEED_A_MEASUREMENT
    missing = opt.premix_readiness_error(here=here)
    if missing:
        return False, missing
    return True, ""


def landing_tab(opt):
    """Where opening a project lands: set-up while it is incomplete, the batch
    while one is unrecorded, set-up again while nothing has been made, and
    results once the project holds some. The two yogurt samples are the
    exception: once they hold recorded results they land on 4 · Review,
    where a demo starts, even with a Round open. (The example setup holds
    none, so it lands on set-up by the rule.)

    A project with no formulations sent the user to an empty Results tab, and
    the sample project skipped its own set-up entirely. Confirming the set-up
    is the step before making anything, so that is where those land. A
    not-scored formulation counts as one the project holds: it has a
    number, its amounts and a note, and tab 3 lists it."""
    if (sample_projects.is_yogurt(getattr(opt, "project_name", None))
            and opt.X_history):
        return wording.TAB_INSIGHTS
    ready, _ = readiness(opt)
    if not ready:
        return TAB_SETUP
    if opt.pending_batch:
        return TAB_BATCH
    if not opt.X_history and not opt.skipped:
        return TAB_SETUP
    return TAB_RESULTS


def _grid_nonce(name):
    return f"_{name}_nonce"


def grid_key(name):
    """The key tab 1's editable grid `name` is mounted under on this run.

    It carries a counter, and that is not decoration. A data editor's value
    cannot be assigned from session state AT ALL — Streamlit refuses the
    write outright, so the park-and-assign discipline every other box on the
    page uses is not available here — and its session-state entry is a
    record of what was typed (this cell changed, this row was added), not a
    frame. Left standing after a save, that record would add the new row a
    second time on the next run. So the only way to throw it away is to draw
    a NEW editor: turning the counter over does that, and Streamlit drops
    the state of the widget the run did not create.
    """
    return f"{name}_{st.session_state.get(_grid_nonce(name), 0)}"


def clear_grid(name):
    """Throw away what has been typed into one editable grid, by turning its
    key over and forgetting the frame parked for it. Called by Discard
    changes and by every Save that lands."""
    rekey_grid(name)
    unpark_grid(name)


def rekey_grid(name):
    """Turn one grid's key over WITHOUT forgetting what it was holding.

    For the grid the run is about to rerun past without drawing: its own
    record is gone either way (Streamlit keeps no widget a run did not
    create), and the frame parked for it is what it opens at next. The key
    has to move for that frame to be read — see parked_grid.
    """
    st.session_state[_grid_nonce(name)] = (
        st.session_state.get(_grid_nonce(name), 0) + 1)


# ------------------------------------------------------------------ #
#  Tab 1's three editable grids, named once
#
#  The keys live here rather than in ui_setup because reset_grids() below
#  is what every door that replaces a project's variable list calls, and
#  app.py reaches it through this module. ui_setup imports them back.
# ------------------------------------------------------------------ #
ING_GRID_KEY = "ingredient_grid"
MEAS_GRID_KEY = "measurement_grid"
PROP_GRID_KEY = "property_grid"
GRID_KEYS = (ING_GRID_KEY, MEAS_GRID_KEY, PROP_GRID_KEY)

# The Save/Discard pair each of the two full grids is drawn under. The
# properties grid has a plain button of its own and no deletion question.
ING_SAVE_KEY = "save_ingredient_grid"
MEAS_SAVE_KEY = "save_measurement_grid"
SAVE_KEYS = (ING_SAVE_KEY, MEAS_SAVE_KEY)

# Where a Save that refused parks its per-row errors until the slot under
# the grid draws them. Listed as a tuple so a fourth grid cannot be
# forgotten the way _property_grid_errors was.
ING_ERRORS_KEY = "_ingredient_grid_errors"
MEAS_ERRORS_KEY = "_measurement_grid_errors"
PROP_ERRORS_KEY = "_property_grid_errors"
GRID_ERROR_KEYS = (ING_ERRORS_KEY, MEAS_ERRORS_KEY, PROP_ERRORS_KEY)

# Which grid already has an edit in hand, read by the grid below it so that
# only one Save is coloured.
ING_PENDING_KEY = "_ingredient_grid_pending"

# 0.7.0 · a pre-mix's own parts grid. There is one per pre-mix and the set
# moves as the reader works, so the keys are made from the name rather than
# written down — and the names drawn on the last run are remembered, because
# reset_grids() has to reach every one of them and a project switch happens
# before the new project's folds are drawn.
PREMIX_GRID_PREFIX = "premix_grid__"
PREMIX_SAVE_PREFIX = "save_premix_grid__"
PREMIX_ERRORS_PREFIX = "_premix_grid_errors__"
_PREMIX_GRIDS = "_premix_grid_names"


def premix_grid_key(name):
    return f"{PREMIX_GRID_PREFIX}{name}"


def premix_save_key(name):
    return f"{PREMIX_SAVE_PREFIX}{name}"


def premix_errors_key(name):
    return f"{PREMIX_ERRORS_PREFIX}{name}"


def note_premix_grids(names):
    """Remember which pre-mixes have a fold on screen. Called on every run
    that draws them, so the record is never of a project that has gone."""
    st.session_state[_PREMIX_GRIDS] = list(names)


def premix_grid_names():
    return list(st.session_state.get(_PREMIX_GRIDS, []))


def all_grid_keys():
    """Every editable grid on tab 1, the pre-mix folds included. What a
    Discard on one of them has to turn over, so the others keep theirs."""
    return list(GRID_KEYS) + [premix_grid_key(n) for n in premix_grid_names()]


# What set of rows one grid's deletion question was armed over. ONE KEY PER
# GRID: shared, the second grid's bookkeeping ran after the first's on every
# run and popped the record out from under it.
_ARMED_DELETIONS = "_grid_deletions_armed"


def armed_deletions_key(key):
    return f"{key}__{_ARMED_DELETIONS}"


def parked_grid_key(name):
    """Where one grid's edited frame waits while a rerun it did not cause
    goes past it."""
    return f"_{name}_parked"


def park_grid(name, frame, keep_mark=False):
    """Keep one grid's edited frame, and the key it was typed under, so a
    rerun the grid was never drawn on does not throw the edit away.

    A Save on the grid ABOVE reruns before this one is drawn, and Streamlit
    throws away the session-state entry of every widget a run did not
    create — so without this the other grid's edit is gone and its banner
    with it, and the tab reported as saved work that never reached the
    project.

    The nonce is parked with the frame because the editor's own record is
    POSITIONAL, and a frame already holding an added row, drawn again under
    the same key that record belongs to, would add it a second time. So the
    frame is only ever read back after the key has turned over — which is
    exactly when the record is gone.
    """
    parked = st.session_state.get(parked_grid_key(name))
    # `keep_mark` is the run that drew the grid FROM the park: the frame is
    # still the only record of the edit, so it keeps the mark that says so.
    # Re-stamping it with the key it has just been drawn under would have
    # made it unreadable on the very next run, and the edit would have
    # lasted exactly one screen.
    nonce = (parked[0] if keep_mark and parked is not None
             else st.session_state.get(_grid_nonce(name), 0))
    st.session_state[parked_grid_key(name)] = (nonce, frame)


def parked_grid(name, saved):
    """The parked frame for `name` when it is the only record of the edit,
    else None.

    Two questions. Has the key turned over since it was parked? Until it
    has, the editor's own record is still live and is what carries the
    edit. And does the frame still fit the project — the same columns? A
    save elsewhere can add or drop one (the Baseline column arrives with
    the first recorded formulation), and an edit typed against the old
    shape is not one this grid can still draw.
    """
    parked = st.session_state.get(parked_grid_key(name))
    if parked is None:
        return None
    nonce, frame = parked
    if nonce >= st.session_state.get(_grid_nonce(name), 0):
        return None
    if list(frame.columns) != list(saved.columns):
        st.session_state.pop(parked_grid_key(name), None)
        return None
    return frame


def unpark_grid(name):
    st.session_state.pop(parked_grid_key(name), None)


def reset_grids():
    """Throw away every pending edit on tab 1 and every question armed over
    one.

    Called by each door that replaces the project's variable list — a
    project switch, Start this project over, Open a saved copy → Yes,
    replace, and an ingredients file that replaces the list. A data
    editor's session-state entry is POSITIONAL (row 0's Lowest changed),
    not a record of which ingredient it was typed against, so a record left
    standing writes one project's number onto whatever now sits in that
    row. Turning every key over is the only way to drop it.
    """
    for name in all_grid_keys():
        clear_grid(name)
        unpark_grid(name)
    for key in SAVE_KEYS:
        st.session_state.pop(armed_deletions_key(key), None)
    for key in GRID_ERROR_KEYS:
        st.session_state.pop(key, None)
    for name in premix_grid_names():
        st.session_state.pop(armed_deletions_key(premix_save_key(name)), None)
        st.session_state.pop(premix_errors_key(name), None)
    st.session_state.pop(_PREMIX_GRIDS, None)
    st.session_state.pop(ING_PENDING_KEY, None)


_NUMBER_CELL = re.compile(
    r"^[+-]?(\d+|\d{1,3}(\.\d{3})+|\d{1,3}(,\d{3})+)([.,]\d+)?([eE][+-]?\d+)?$")
_DOT_THOUSANDS = re.compile(r"^[+-]?[1-9]\d{0,2}(\.\d{3})+$")
_EXPORT_ESCAPE = re.compile(r"^'[=+\-@\t\r]")


def _number_format(text, sep):
    """(decimal, thousands, text positions) for pd.read_csv, judged from the
    numeric columns only: a dot decimal anywhere wins (with comma thousands,
    1,234.5, in a ';' file holding no comma decimal or dot thousands); else a
    ';' file with a comma decimal or dot thousands (1.250) reads European;
    else plain dots."""
    rows = list(csv.reader(io.StringIO(text), delimiter=sep))[1:]
    columns = {}
    for row in rows:
        for position, cell in enumerate(row):
            columns.setdefault(position, []).append(cell.strip())
    dot = european = comma_thousands = False
    text_positions = set()
    for position, cells in columns.items():
        cells = [cell for cell in cells if cell]
        if not all(_NUMBER_CELL.match(cell) for cell in cells):
            text_positions.add(position)
            continue
        for cell in cells:
            has_dot, has_comma = "." in cell, "," in cell
            if has_dot and has_comma:
                if cell.rfind(".") > cell.rfind(","):
                    dot = comma_thousands = True
                else:
                    european = True
            elif has_dot:
                if _DOT_THOUSANDS.match(cell):
                    european = True
                else:
                    dot = True
            elif has_comma:
                european = True
    if sep != ";":
        return ".", None, text_positions
    if dot:
        # Comma thousands only when no cell reads European; mixed, a 2,5
        # would become 25, so leave 1,234.5 as text instead.
        thousands = "," if comma_thousands and not european else None
        return ".", thousands, text_positions
    if european:
        return ",", ".", text_positions
    return ".", None, text_positions


def _unescape_export(cell):
    """The CSV export's leading ' before = + - @ tab CR, taken off again."""
    if isinstance(cell, str) and _EXPORT_ESCAPE.match(cell):
        return cell[1:]
    return cell


def read_uploaded_csv(uploaded):
    """An uploaded CSV, read the way the spreadsheet that wrote it meant:
    UTF-8 (with or without the BOM Excel adds) or Windows' cp1252; commas,
    semicolons or tabs between columns; numbers judged from numeric columns
    only (decimal commas and dot thousands in ';' files); and the export's
    escape apostrophe before = + - @ taken off text cells and headers."""
    raw = uploaded.getvalue()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    lines = text.splitlines()
    try:
        sep = csv.Sniffer().sniff("\n".join(lines[:5]), delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","
    decimal, thousands, text_positions = _number_format(text, sep)
    df = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal, thousands=thousands)
    if thousands and text_positions:
        # pandas applies thousands= to every column, so a text column such as
        # 26.10.2026 would read as 26102026: take those from a plain read.
        plain = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)
        offset = 0 if isinstance(df.index, pd.RangeIndex) else df.index.nlevels
        for position in sorted(text_positions):
            if offset <= position < offset + df.shape[1]:
                df.isetitem(position - offset, plain.iloc[:, position - offset])
    for column in df.columns:
        if pd.api.types.is_string_dtype(df[column].dtype):
            df[column] = df[column].map(_unescape_export)
    # The export escapes its header cells the same way.
    df.columns = [_unescape_export(c) for c in df.columns]
    return df


# ------------------------------------------------------------------ #
#  Switching language (spec 2026-11-30-spanish-desktop §3, §4, §18)
# ------------------------------------------------------------------ #
# The desktop shells set FOODOPT_LANGUAGE (always), FOODOPT_OPEN_TAB (only on
# the relaunch that follows a switch) and FOODOPT_BUSY_FILE. The web app sets
# none of them, so it draws no link and writes no file.
import contextlib  # noqa: E402
import os  # noqa: E402

_LINK_SLOT_KEY = "_language_link_slot"
# Small, grey and underlined (the approved mock-up). Picked out by its href,
# which nothing else in the app has; a style-only st.html takes no space.
_LINK_STYLE = """<style>
a[href^="?foodopt_language="] {
  color: inherit !important; opacity: 0.6; font-size: 0.8rem;
  text-decoration: underline; text-underline-offset: 2px;
}
</style>"""


def _tab_labels():
    """The four tabs, in the order the shells number them (0-3)."""
    return [TAB_SETUP, TAB_BATCH, TAB_RESULTS, wording.TAB_INSIGHTS]


def _open_tab_index():
    """Where the reader is: the open tab's number, 0 with no project open."""
    if not st.session_state.get("_loaded_project"):
        return 0
    labels = _tab_labels()
    tab = st.session_state.get("main_tab")
    return labels.index(tab) if tab in labels else 0


def _draw_language_link(slot, busy=False):
    to = "en" if wording.LANGUAGE == "es" else "es"
    label = (wording.LANGUAGE_LINK_TO_ENGLISH if to == "en"
             else wording.LANGUAGE_LINK_TO_SPANISH)
    if busy:
        # Greyed out, and no link to click, while a Round is generated (§18).
        slot.markdown(f":gray[:small[{label}]]", text_alignment="right")
    else:
        slot.markdown(f"[{label}](?foodopt_language={to}&foodopt_tab={_open_tab_index()})",
                      text_alignment="right")


def language_link():
    """The desktop apps' language link, at the very top of the sidebar:
    'Español' in English, 'English' in Spanish. Nothing on the web app
    (FOODOPT_LANGUAGE unset). Clicking it opens ?foodopt_language=..., which
    the shell intercepts, never loads, and answers by relaunching in that
    language on tab foodopt_tab."""
    if not os.environ.get("FOODOPT_LANGUAGE"):
        return
    st.html(_LINK_STYLE)
    slot = st.empty()
    st.session_state[_LINK_SLOT_KEY] = slot
    _draw_language_link(slot)


def redraw_language_link():
    """Draw the link again, in its place at the top of the sidebar, once this
    run's tab is settled: the landing rule and a move go_to_tab asked for
    both land after the sidebar is drawn."""
    slot = st.session_state.get(_LINK_SLOT_KEY)
    if slot is not None and os.environ.get("FOODOPT_LANGUAGE"):
        _draw_language_link(slot)


def relaunch_tab():
    """The tab label FOODOPT_OPEN_TAB names (0-3), or None: the shell sets it
    only on the relaunch that follows a switch of language."""
    value = os.environ.get("FOODOPT_OPEN_TAB", "").strip()
    labels = _tab_labels()
    if value.isdigit() and int(value) < len(labels):
        return labels[int(value)]
    return None


@contextlib.contextmanager
def busy_marker():
    """While a Round is generated: FOODOPT_BUSY_FILE exists, so the shell
    ignores a switch of language, and the link is greyed out (§18). Best
    effort: a file that cannot be written or removed never stops Generate."""
    path = os.environ.get("FOODOPT_BUSY_FILE")
    made = False
    if path:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
            made = True
        except OSError:
            pass
    slot = st.session_state.get(_LINK_SLOT_KEY) if os.environ.get("FOODOPT_LANGUAGE") else None
    if slot is not None:
        _draw_language_link(slot, busy=True)
    try:
        yield
    finally:
        if made:
            try:
                os.remove(path)
            except OSError:
                pass
        if slot is not None:
            _draw_language_link(slot)
