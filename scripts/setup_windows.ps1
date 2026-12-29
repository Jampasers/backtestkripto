param(
    [switch]$InstallParquet,
    [switch]$InstallResearch
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.11 --version
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11+ is required. Install Python and rerun." }
    $PythonCommand = "py"
    $PythonArgs = @("-3.11")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    & python --version
    $PythonCommand = "python"
    $PythonArgs = @()
} else {
    throw "Python 3.11+ was not found in PATH."
}

if (-not (Test-Path ".venv")) {
    & $PythonCommand @PythonArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip." }

$Extras = "dev"
if ($InstallParquet) { $Extras += ",parquet" }
if ($InstallResearch) { $Extras += ",research" }
& $VenvPython -m pip install -e ".[\${Extras}]"
if ($LASTEXITCODE -ne 0) { throw "BacktestKripto installation failed." }

& (Join-Path $Root ".venv\Scripts\backtest.exe") --help
if ($LASTEXITCODE -ne 0) { throw "CLI smoke check failed." }
Write-Host "BacktestKripto installed. Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
