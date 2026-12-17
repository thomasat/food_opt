# Sets up Food Optimizer in Claude Desktop on Windows.
# Installs uv if needed, then connects Food Optimizer to Claude Desktop.
# Usage: powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/thomasat/food_opt/main/python-package/setup/windows.ps1 | iex"
$source = $env:EGBO_SOURCE
if (-not $source) {
    $source = 'egbo[mcp] @ https://github.com/thomasat/food_opt/archive/refs/heads/main.zip#subdirectory=python-package'
}

function Install-FoodOptimizer {
    # Claude Desktop writes its settings file when it first opens.
    $settings = @(
        "$env:LOCALAPPDATA\Claude-Data\*\claude_desktop_config.json",
        "$env:LOCALAPPDATA\Packages\Claude_*\LocalCache\Roaming\Claude\claude_desktop_config.json",
        "$env:APPDATA\Claude\claude_desktop_config.json"
    ) | Where-Object { Test-Path $_ }
    if (-not $settings) {
        Write-Host 'Install Claude Desktop and open it once, then run this command again.' -ForegroundColor Red
        return
    }

    $uvx = (Get-Command uvx -ErrorAction SilentlyContinue).Source
    if (-not $uvx) {
        Write-Host 'Installing uv...'
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression 6>$null  # its PATH advice doesn't apply here
        $uvx = Join-Path $HOME '.local\bin\uvx.exe'
    }
    if (-not (Test-Path $uvx)) {
        Write-Host "Couldn't install uv. Check your internet connection and run the command again." -ForegroundColor Red
        return
    }

    Write-Host 'Downloading Food Optimizer (about 1.5 GB, several minutes)...'
    $env:PYTHONWARNINGS = 'ignore'  # library notices would read as errors
    & $uvx --python cpython-3.13-windows-x86_64-none --from $source egbo-mcp --setup
    Remove-Item Env:PYTHONWARNINGS
}

Install-FoodOptimizer
