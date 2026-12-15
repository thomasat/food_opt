# egbo

Suggests formulations to try next, from your tasting results. You choose what varies.

## Install

Python 3.11 or newer. Needs PyTorch wheels: Apple Silicon Macs, Windows, Linux; not Intel Macs.

```
pip install "git+https://github.com/thomasat/food_opt#subdirectory=python-package"
```

To match the desktop app's suggestions exactly (needs Python 3.12 or newer):

```
pip install -c https://raw.githubusercontent.com/thomasat/food_opt/main/python-package/egbo-pins.txt "git+https://github.com/thomasat/food_opt#subdirectory=python-package"
```

## A round

```python
from egbo import Optimizer

opt = Optimizer(seed=0)
opt.add_ingredient("Pea protein", 2, 8)       # name, lowest, highest
opt.add_ingredient("Coconut oil", 0, 5)
opt.add_objective("Creaminess", weight=2)     # 0–10 scale, higher is better
opt.add_objective("Sweetness", weight=1, goal="target", target=6)

batch = opt.ask(3)                            # 3 formulations to make
tasted = [{"Creaminess": 7, "Sweetness": 5},  # one result per formulation
          {"Creaminess": 4, "Sweetness": 8},
          {"Creaminess": 6, "Sweetness": 6}]
for recipe, result in zip(batch, tasted):
    opt.tell(recipe, result)
opt.save("pilot.json")

opt = Optimizer.load("pilot.json")            # next session
opt.fix("Coconut oil", 2)                     # expert step: stop varying it
batch = opt.ask(3)
```

## Methods

| Method | Does |
|---|---|
| `add_ingredient(name, min_val, max_val, keep_lowest=, baseline=)` | Add an ingredient, or change its range |
| `add_process_parameter(name, min_val, max_val, baseline=, step=)` | Add a setting, e.g. mix time |
| `add_objective(name, weight, goal=, target=, min_val=, max_val=)` | Goal `"max"`, `"min"` or `"target"` |
| `fix(name, value)` / `set_range(name, min_val, max_val)` | Stop varying / vary again |
| `add_quantity_constraint([names], min_val=, max_val=)` | Limit a sum of amounts |
| `set_formulation_total(total)` | All ingredients add up to this |
| `set_property_values(metric, {ingredient: value})` | Values per 100 g |
| `add_constraint(metric, min_val=, max_val=)` | Limit a property of the formulation |
| `ask(n)` / `tell(recipe, results)` | Get a batch / record one result |
| `history()` / `pending()` | Recorded rows / suggestions not yet recorded |
| `finalists(k=3)` | Positions in `history()` of the k rows predicted best |
| `save(path)` / `Optimizer.load(path)` | Keep the project in a JSON file |

## Good to know

- Score: each measurement counts 0–1 on its scale (`min_val`..`max_val`, default 0–10), times its weight. A result off its scale is refused.
- `tell()` can't be undone. Re-running that notebook cell records the rows again.
- `ask()` again replaces the suggestions not yet recorded.
- Rounded amounts are fine: a recipe that matches no suggestion counts as your own formulation.
- A property limit applies to the mass-weighted average, per 100 g.

## Use from Claude

Chat with Claude, and Claude runs egbo for you.

### Mac

Apple Silicon Macs only.

1. Install uv (once), in Terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Download egbo (about 1 GB, once). Wait for `egbo is ready`:

```bash
~/.local/bin/uvx --python 3.13 --from "egbo[mcp] @ git+https://github.com/thomasat/food_opt#subdirectory=python-package" egbo-mcp --check
```

3. Claude Desktop: Settings → Developer → Edit Config, add this, then restart Claude. Replace `YOU` with your Mac user name (Claude Desktop needs the full path).

```json
{
  "mcpServers": {
    "egbo": {
      "command": "/Users/YOU/.local/bin/uvx",
      "args": ["--python", "3.13", "--from", "egbo[mcp] @ git+https://github.com/thomasat/food_opt#subdirectory=python-package", "egbo-mcp"]
    }
  }
}
```

Claude Code instead:

```bash
claude mcp add egbo -- uvx --python 3.13 --from "egbo[mcp] @ git+https://github.com/thomasat/food_opt#subdirectory=python-package" egbo-mcp
```

Projects are saved in `~/Documents/EGBO`.

### Windows

No Git needed.

1. Install uv (once), in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

2. Download egbo (about 1.5 GB, once). Wait for `egbo is ready`:

```powershell
~\.local\bin\uvx.exe --python cpython-3.13-windows-x86_64-none --from "egbo[mcp] @ https://github.com/thomasat/food_opt/archive/refs/heads/main.zip#subdirectory=python-package" egbo-mcp --check
```

3. Claude Desktop: Settings → Developer → Edit Config, add this, then restart Claude (File → Exit, then open it again).

```json
{
  "mcpServers": {
    "egbo": {
      "command": "uvx",
      "args": ["--python", "cpython-3.13-windows-x86_64-none", "--from", "egbo[mcp] @ https://github.com/thomasat/food_opt/archive/refs/heads/main.zip#subdirectory=python-package", "egbo-mcp"]
    }
  }
}
```

Claude Code instead:

```powershell
claude mcp add egbo -- uvx --python cpython-3.13-windows-x86_64-none --from "egbo[mcp] @ https://github.com/thomasat/food_opt/archive/refs/heads/main.zip#subdirectory=python-package" egbo-mcp
```

Projects are saved in `Documents\EGBO` (on OneDrive, if Windows keeps Documents there).

## Tests

From the repository root:

```
pip install -e "python-package[test]" && pytest python-package/tests
```

MIT license.
