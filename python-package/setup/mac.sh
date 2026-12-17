#!/bin/sh
# Sets up Food Optimizer in Claude Desktop on a Mac.
# Installs uv if needed, then connects Food Optimizer to Claude Desktop.
# Usage: curl -LsSf https://raw.githubusercontent.com/thomasat/food_opt/main/python-package/setup/mac.sh | sh
SOURCE="${EGBO_SOURCE:-egbo[mcp] @ https://github.com/thomasat/food_opt/archive/refs/heads/main.zip#subdirectory=python-package}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != "1" ]; then
  echo "This needs a Mac with Apple silicon (M1 or newer)." >&2
  exit 1
fi

if [ ! -d "$HOME/Library/Application Support/Claude" ]; then
  echo "Install Claude Desktop and open it once, then run this command again." >&2
  exit 1
fi

UVX="$(command -v uvx)"
if [ -z "$UVX" ]; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh -s -- --quiet
  UVX="${XDG_BIN_HOME:-$HOME/.local/bin}/uvx"
fi
if [ ! -x "$UVX" ]; then
  echo "Couldn't install uv. Check your internet connection and run the command again." >&2
  exit 1
fi

echo "Downloading Food Optimizer (about 1.5 GB, several minutes)..."
export PYTHONWARNINGS=ignore  # library notices would read as errors
exec "$UVX" --python 3.13 --from "$SOURCE" egbo-mcp --setup
