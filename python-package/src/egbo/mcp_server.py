"""egbo as an MCP server, for Claude Desktop and Claude Code (stdio).

Every tool loads one project file, does one thing and saves it. Tools run one
at a time under a lock, so calls Claude makes in parallel can't lose each
other's changes.
"""
import argparse
import functools
import threading
import warnings
from typing import Literal

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
    from pydantic import BaseModel
except ModuleNotFoundError as e:  # installed without the extra
    raise ModuleNotFoundError("Install with the mcp extra: egbo[mcp]") from e

from egbo import _projects
from egbo._projects import load_project, open_project
from egbo.optimizer import COLD_START_RUNS

INSTRUCTIONS = (
    "egbo suggests formulations to make next from tasting results. Record only "
    "scores the user reported: never invent, estimate or fill in a result. "
    "Before record_results, show the user the rows you will record and wait "
    "for their yes; recording is permanent. You may suggest adding or removing "
    "ingredients; ask before making the change. To remove an ingredient, fix "
    "it at 0. Projects are saved in ~/Documents/EGBO.")

server = MCPServer("egbo", instructions=INSTRUCTIONS)

_lock = threading.Lock()
READ = ToolAnnotations(read_only_hint=True)
CHANGE = ToolAnnotations(read_only_hint=False, destructive_hint=False)
PERMANENT = ToolAnnotations(read_only_hint=False, destructive_hint=True)


def _tool(annotations: ToolAnnotations):
    """Register a tool: one call at a time, egbo errors passed to Claude,
    egbo warnings appended as notes."""
    def register(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            with _lock, warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    text = fn(*args, **kwargs)
                except KeyError as e:
                    raise ToolError(str(e.args[0]) if e.args else str(e)) from e
                except ValueError as e:
                    raise ToolError(str(e)) from e
            notes = [f"Note: {w.message}" for w in caught
                     if issubclass(w.category, UserWarning)]
            return "\n".join([text, *notes])
        server.tool(annotations=annotations)(run)
        return run
    return register


def _num(x) -> str:
    """2 decimals, trailing zeros dropped: 4.85, 3, 0.19."""
    text = f"{float(x):.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _bounds(lowest, highest) -> str:
    if lowest is not None and highest is not None:
        return f"{_num(lowest)} to {_num(highest)}"
    if lowest is not None:
        return f"at least {_num(lowest)}"
    return f"at most {_num(highest)}"


def _dropped(open_before: int, opt) -> list[str]:
    gone = open_before - len(opt.pending())
    return [f"Dropped {gone} open formulations."] if gone > 0 else []


def _change(project, change, summary: str) -> str:
    """Apply change(opt) to the project and say what happened."""
    with open_project(project) as opt:
        open_before = len(opt.pending())
        change(opt)
        return "\n".join([summary, *_dropped(open_before, opt)])


# ------------------------------------------------------------------ projects

@_tool(CHANGE)
def new_project(name: str) -> str:
    """Create an empty project. Add ingredients and measurements next."""
    name = _projects.create_project(name)
    return f"Created '{name}' in {_projects.projects_dir()}."


@_tool(READ)
def list_projects() -> str:
    """List projects with how many results are recorded and open."""
    names = _projects.list_projects()
    if not names:
        return "No projects yet."
    lines = []
    for name in names:
        try:
            opt = load_project(name)
        except Exception:
            lines.append(f"{name} — can't be read")
            continue
        lines.append(f"{name} — {len(opt.history())} recorded, "
                     f"{len(opt.pending())} open")
    return "\n".join(lines)


# --------------------------------------------------------------------- setup

@_tool(CHANGE)
def add_ingredient(project: str, name: str, lowest: float, highest: float,
                   keep_lowest: bool = False,
                   baseline: float | None = None) -> str:
    """Add an ingredient with the range to vary it over, or change an
    existing one's range. Mid-project, earlier formulations count as having
    none of it (or `baseline`, the amount they all used)."""
    return _change(project, lambda o: o.add_ingredient(
        name, lowest, highest, keep_lowest=keep_lowest, baseline=baseline),
        f"{name.strip()}: {_bounds(lowest, highest)}.")


@_tool(CHANGE)
def add_process_parameter(project: str, name: str, lowest: float,
                          highest: float, baseline: float | None = None,
                          step: float | None = None) -> str:
    """Add a process setting such as mix time or temperature. Once results
    exist it needs `baseline`, the value earlier formulations used."""
    return _change(project, lambda o: o.add_process_parameter(
        name, lowest, highest, baseline=baseline, step=step),
        f"{name.strip()}: {_bounds(lowest, highest)}.")


@_tool(CHANGE)
def add_measurement(project: str, name: str, weight: float,
                    goal: Literal["max", "min", "target"] = "max",
                    target: float | None = None,
                    scale_min: float | None = None,
                    scale_max: float | None = None) -> str:
    """Add something the panel scores, e.g. creaminess. Weight is relative
    importance. Scale defaults to 0–10. goal: max, min, or target."""
    def change(o):
        o.add_objective(name, weight, goal=goal, target=target,
                        min_val=scale_min, max_val=scale_max)
    aim = {"max": "higher is better", "min": "lower is better",
           "target": f"aim for {_num(target) if target is not None else '?'}"}
    scale = _bounds(0 if scale_min is None else scale_min,
                    10 if scale_max is None else scale_max)
    return _change(project, change,
                   f"{name.strip()}: weight {_num(weight)}, {aim[goal]}, "
                   f"scale {scale}.")


@_tool(CHANGE)
def fix_ingredient(project: str, name: str, value: float) -> str:
    """Stop varying an ingredient or setting and hold it at `value`. Fix an
    ingredient at 0 to remove it. Its history stays."""
    return _change(project, lambda o: o.fix(name, value),
                   f"{name} fixed at {_num(value)}.")


@_tool(CHANGE)
def set_range(project: str, name: str, lowest: float, highest: float) -> str:
    """Change the range of an ingredient or setting; also un-fixes it."""
    return _change(project, lambda o: o.set_range(name, lowest, highest),
                   f"{name}: {_bounds(lowest, highest)}.")


@_tool(CHANGE)
def set_total(project: str, total: float | None) -> str:
    """Make all ingredients add up to `total` (e.g. 100). None removes it."""
    if total is None:
        return _change(project, lambda o: o.clear_formulation_total(),
                       "No formulation total.")
    return _change(project, lambda o: o.set_formulation_total(total),
                   f"Ingredients add up to {_num(total)}.")


@_tool(CHANGE)
def add_limit(project: str, ingredients: list[str],
              lowest: float | None = None,
              highest: float | None = None) -> str:
    """Limit the summed amount of some ingredients."""
    return _change(project, lambda o: o.add_quantity_constraint(
        ingredients, min_val=lowest, max_val=highest),
        f"{' + '.join(ingredients)}: {_bounds(lowest, highest)}.")


@_tool(CHANGE)
def add_property_limit(project: str, property: str,
                       values_per_100g: dict[str, float],
                       lowest: float | None = None,
                       highest: float | None = None) -> str:
    """Limit a property of the whole formulation, e.g. fat, from each
    ingredient's value per 100 g (mass-weighted average)."""
    def change(o):
        o.set_property_values(property, values_per_100g)
        o.add_constraint(property, min_val=lowest, max_val=highest)
    return _change(project, change,
                   f"{property}: {_bounds(lowest, highest)} per 100 g.")


# -------------------------------------------------------------------- rounds

class ResultRow(BaseModel):
    """One tasted formulation: its number from suggest_batch, or for the
    user's own formulation its recipe; and a score for every measurement."""
    formulation: int | None = None
    recipe: dict[str, float] | None = None
    results: dict[str, float]


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _amounts(opt, recipe: dict) -> list[str]:
    return [_num(recipe[v.name]) if v.name in recipe else "—"
            for v in opt.variables]


def _pending_table(opt) -> str:
    return _table(["#", *(v.name for v in opt.variables)],
                  [[str(row["formulation"]), *_amounts(opt, row["recipe"])]
                   for row in opt.pending()])


def _history_table(opt, rows: list[dict]) -> str:
    measures = [o.name for o in opt.objectives]
    return _table(
        ["#", *(v.name for v in opt.variables), *measures, "score"],
        [[str(r["formulation"]), *_amounts(opt, r["recipe"]),
          *(_num(r["results"][m]) if m in r["results"] else "—"
            for m in measures),
          _num(r["score"])] for r in rows])


@_tool(CHANGE)
def suggest_batch(project: str, count: int) -> str:
    """Suggest `count` formulations to make next. Replaces any open
    suggestions not yet recorded."""
    with open_project(project) as opt:
        opt.ask(count)
        return _pending_table(opt)


def _recipe_for(opt, row: ResultRow) -> dict:
    if (row.formulation is None) == (row.recipe is None):
        raise ValueError("give a formulation number or a recipe, not both"
                         if row.recipe is not None else
                         "give a formulation number or a recipe")
    if row.recipe is not None:
        return row.recipe
    open_rows = {r["formulation"]: r["recipe"] for r in opt.pending()}
    if row.formulation in open_rows:
        return open_rows[row.formulation]
    if row.formulation in opt.formulation_ids:
        raise ValueError(f"formulation {row.formulation} is already recorded")
    listed = (", ".join(str(n) for n in open_rows) if open_rows
              else "none")
    raise ValueError(f"no open formulation {row.formulation}; open: {listed}")


@_tool(PERMANENT)
def record_results(project: str, rows: list[ResultRow]) -> str:
    """Record tasting results. Permanent. Only scores the user reported;
    show them the rows and get their yes first. Use the formulation number
    from suggest_batch; give a recipe only for the user's own formulation.
    If any row is refused, nothing is recorded."""
    with open_project(project) as opt:
        done = []
        for k, row in enumerate(rows, 1):
            try:
                number = opt.tell(_recipe_for(opt, row), row.results)
            except ValueError as e:
                raise ValueError(f"Row {k}: {e}") from e
            done.append(f"#{number} score {_num(opt.scores[-1])}")
        return f"Recorded {len(done)}: " + ", ".join(done)


@_tool(READ)
def show_pending(project: str) -> str:
    """Formulations suggested but not yet recorded."""
    opt = load_project(project)
    return _pending_table(opt) if opt.pending() else "No open formulations."


@_tool(READ)
def show_history(project: str) -> str:
    """Every recorded formulation with its results and score."""
    opt = load_project(project)
    history = opt.history()
    return _history_table(opt, history) if history else "No results recorded yet."


@_tool(READ)
def best_so_far(project: str, count: int = 3) -> str:
    """The recorded formulations predicted best (from 5 results on; before
    that, the highest scores)."""
    opt = load_project(project)
    history = opt.history()
    if not history:
        return "No results recorded yet."
    best = [history[i] for i in opt.finalists(count)]
    title = ("Predicted best" if len(history) >= COLD_START_RUNS
             else "Best scores so far")
    return f"{title}\n\n" + _history_table(opt, best)


# ---------------------------------------------------------------------- main

def _check() -> None:
    """Load PyTorch and run one suggestion, so the first launch from Claude
    doesn't wait on downloads."""
    from egbo import Optimizer
    opt = Optimizer(seed=0)
    opt.add_ingredient("A", 0, 1)
    opt.add_objective("Taste", weight=1)
    opt.ask(1)
    print("egbo is ready")


def main(argv: list[str] | None = None) -> None:
    """egbo-mcp: serve egbo over stdio; --check to warm up and exit."""
    parser = argparse.ArgumentParser(
        prog="egbo-mcp", description="egbo for Claude Desktop and Claude Code")
    parser.add_argument("--check", action="store_true",
                        help="load everything once, print 'egbo is ready'")
    if parser.parse_args(argv).check:
        _check()
        return
    server.run("stdio")


if __name__ == "__main__":
    main()
