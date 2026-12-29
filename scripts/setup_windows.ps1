param(
    [switch]$InstallParquet,
    [switch]$InstallResearch
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Resolve-PythonRuntime {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [string[]]$PrefixArgs = @()
    )

    try {
        $Output = & $Command @PrefixArgs -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}'); print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $Output.Count -ge 2) {
            $Version = [version]$Output[0].Trim()
            $Executable = $Output[1].Trim()
            if ($Version -ge [version]'3.11' -and (Test-Path $Executable)) {
                return [PSCustomObject]@{
                    Version = $Version.ToString()
                    Executable = $Executable
                }
            }
        }
    } catch {
        return $null
    }

    return $null
}

$PythonRuntime = $null
$Launcher = Get-Command py -ErrorAction SilentlyContinue
if ($Launcher) {
    foreach ($Version in @('3.14', '3.13', '3.12', '3.11')) {
        $PythonRuntime = Resolve-PythonRuntime -Command $Launcher.Source -PrefixArgs @("-$Version")
        if ($PythonRuntime) { break }
    }
}

if (-not $PythonRuntime) {
    foreach ($Command in @('python', 'python3')) {
        if (Get-Command $Command -ErrorAction SilentlyContinue) {
            $PythonRuntime = Resolve-PythonRuntime -Command $Command
            if ($PythonRuntime) { break }
        }
    }
}

if (-not $PythonRuntime -and $Launcher) {
    Write-Host 'No compatible Python runtime found. Installing Python 3.12 with the Python Install Manager...' -ForegroundColor Yellow
    & $Launcher.Source install 3.12
    if ($LASTEXITCODE -eq 0) {
        $PythonRuntime = Resolve-PythonRuntime -Command $Launcher.Source -PrefixArgs @('-3.12')
    }
}

if (-not $PythonRuntime) {
    throw 'Python 3.11 or newer was not found or could not be installed. Install Python 3.12 with: py install 3.12  (or: winget install -e --id Python.Python.3.12), then rerun this script.'
}

Write-Host "Using Python $($PythonRuntime.Version): $($PythonRuntime.Executable)" -ForegroundColor Cyan

$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'
if (Test-Path '.venv' -PathType Container) {
    $ExistingRuntime = Resolve-PythonRuntime -Command $VenvPython
    if (-not $ExistingRuntime) {
        Write-Host 'Removing an incomplete or unsupported .venv...' -ForegroundColor Yellow
        Remove-Item '.venv' -Recurse -Force
    }
}

if (-not (Test-Path $VenvPython)) {
    & $PythonRuntime.Executable -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create virtual environment.' }
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Failed to upgrade pip.' }

$Extras = @('dev')
if ($InstallParquet) { $Extras += 'parquet' }
if ($InstallResearch) { $Extras += 'research' }
$InstallTarget = '.[' + ($Extras -join ',') + ']'
Write-Host "Installing BacktestKripto extras: $($Extras -join ', ')" -ForegroundColor Cyan
& $VenvPython -m pip install -e $InstallTarget
if ($LASTEXITCODE -ne 0) { throw 'BacktestKripto installation failed.' }

$BacktestExe = Join-Path $Root '.venv\Scripts\backtest.exe'
& $BacktestExe --help
if ($LASTEXITCODE -ne 0) { throw 'CLI smoke check failed.' }

Write-Host 'BacktestKripto installed successfully.' -ForegroundColor Green
Write-Host 'Activate with: .\.venv\Scripts\Activate.ps1' -ForegroundColor Green
