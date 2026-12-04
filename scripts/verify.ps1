# Verification script for Windows PowerShell
# Creates .venv, installs dependencies, tests Alembic up/down/up, seeds twice,
# runs all tests, and fails if any non-torch test is skipped or fails.
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path ".venv")) {
    Write-Host "[verify] Creating .venv ..."
    python -m venv .venv
}

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvAlembic = Join-Path $RepoRoot ".venv\Scripts\alembic.exe"

Write-Host "[verify] Installing CPU PyTorch and project dependencies ..."
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install --index-url https://download.pytorch.org/whl/cpu torch
& $VenvPy -m pip install -e ".[dev]"

$env:DATABASE_URL = "sqlite:///./verify_ranksense.db"
$env:JWT_SECRET_KEY = "verify-script-temporary-secret-32chars-min"

try {
    Write-Host "[verify] Running Alembic upgrade -> downgrade -> upgrade ..."
    & $VenvAlembic upgrade head
    & $VenvAlembic downgrade base
    & $VenvAlembic upgrade head

    Write-Host "[verify] Running idempotent seed script twice ..."
    & $VenvPy -m ranksense.db.seed
    & $VenvPy -m ranksense.db.seed

    Write-Host "[verify] Running full test suite ..."
    $TestOutput = & $VenvPy -m unittest discover -s tests -v 2>&1
    $TestExit = $LASTEXITCODE
    $TestOutput | ForEach-Object { Write-Host $_ }

    if ($TestExit -ne 0) {
        Write-Error "[verify] Test suite failed with exit code $TestExit."
        exit $TestExit
    }

    # Check for any non-torch skipped tests
    $NonTorchSkips = @()
    foreach ($line in $TestOutput) {
        if ($line -match "\.\.\.\s*skipped\s+'(.+)'") {
            $reason = $Matches[1]
            if ($reason -notmatch "torch") {
                $NonTorchSkips += $line
            }
        }
    }

    if ($NonTorchSkips.Count -gt 0) {
        Write-Host "[verify] ERROR: Found non-torch skipped tests:" -ForegroundColor Red
        $NonTorchSkips | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
        exit 1
    }

    Write-Host "[verify] Summary: All tests passed with 0 non-torch skips." -ForegroundColor Green
}
finally {
    if (Test-Path "verify_ranksense.db") {
        Remove-Item "verify_ranksense.db" -Force
    }
}
