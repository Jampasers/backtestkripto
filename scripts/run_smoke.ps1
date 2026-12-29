$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Backtest = Join-Path $Root ".venv\Scripts\backtest.exe"
if (-not (Test-Path $Backtest)) { throw "Run scripts/setup_windows.ps1 first." }

New-Item -ItemType Directory -Force -Path "data", "reports" | Out-Null
& $Backtest data synthetic --bars 3000 --output data/BTCUSDT_1h.csv
if ($LASTEXITCODE -ne 0) { throw "Synthetic data generation failed." }

& $Backtest run --config configs/smoke.yaml --data data/BTCUSDT_1h.csv --output reports/smoke
if ($LASTEXITCODE -ne 0) { throw "Backtest smoke test failed." }

Write-Host "Smoke test completed. Reports are in reports/smoke" -ForegroundColor Green
