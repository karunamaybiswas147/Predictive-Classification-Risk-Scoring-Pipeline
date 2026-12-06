$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

function Invoke-Checked {
    param(
        [string]$StepName,
        [scriptblock]$Command
    )
    Write-Host "`n==> $StepName" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$StepName' failed with exit code $LASTEXITCODE"
    }
}

function Resolve-BasePython {
    $candidates = @(
        @{ Cmd = "python3.13"; Args = @() },
        @{ Cmd = "py"; Args = @("-3.13") },
        @{ Cmd = "python3.12"; Args = @() },
        @{ Cmd = "py"; Args = @("-3.12") },
        @{ Cmd = "python"; Args = @() }
    )
    foreach ($c in $candidates) {
        $found = Get-Command $c.Cmd -ErrorAction SilentlyContinue
        if ($found) {
            $ver = & $c.Cmd @($c.Args + @("-c", "import sys, venv; print(f'{sys.version_info[0]}.{sys.version_info[1]}:{sys.executable}')")) 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver) {
                Write-Host "Selected Python candidate ($($c.Cmd)): $($ver.Trim())"
                return $c
            }
        }
    }
    throw "No compatible Python interpreter (>=3.11) with venv support was found."
}

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    $basePython = Resolve-BasePython
    Invoke-Checked "Creating virtual environment (.venv)" {
        & $basePython.Cmd @($basePython.Args + @("-m", "venv", ".venv"))
    }
} else {
    Write-Host "Using existing virtual environment: $venvPython"
}

Invoke-Checked "Upgrading pip" {
    & $venvPython -m pip install --upgrade pip
}

Invoke-Checked "Installing Python dependencies (Scikit-learn, Pandas, NumPy, Playwright, setuptools)" {
    & $venvPython -m pip install setuptools wheel -r requirements.txt
}

Invoke-Checked "Installing risk-scoring-pipeline package in editable mode" {
    & $venvPython -m pip install -e . --no-build-isolation --no-deps
}

Invoke-Checked "Installing Playwright Chromium browser" {
    & $venvPython -m playwright install chromium
}

Invoke-Checked "Verifying configured package versions" {
    & $venvPython -c "import sys, sklearn, pandas, numpy, playwright; print(f'Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pandas.__version__} | numpy {numpy.__version__} | playwright ready')"
}

Invoke-Checked "Running end-to-end training & evaluation pipeline" {
    & $venvPython -m risk_pipeline.cli train --config configs/pipeline_config.yaml
}

Invoke-Checked "Running sample inference scoring on data/sample_inference.csv" {
    & $venvPython -m risk_pipeline.cli score --bundle artifacts/models/champion_bundle.joblib --input-csv data/sample_inference.csv --output-csv artifacts/cli_scored_sample.csv
    Get-Content artifacts/cli_scored_sample.csv
}

Invoke-Checked "Running Playwright skill verification on generated HTML dashboard" {
    & $venvPython .agents\skills\playwright\scripts\verify_report.py --artifacts-dir artifacts --screenshot-path artifacts/report/playwright_verification.png
}

Invoke-Checked "Running full pytest suite (unit, integration, and Playwright E2E)" {
    & $venvPython -m pytest -v
}

Write-Host "`nALL STEPS COMPLETED SUCCESSFULLY WITH ZERO ERRORS." -ForegroundColor Green
