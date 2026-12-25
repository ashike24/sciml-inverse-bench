# Full pipeline: setup, offline training, benchmark, tables and figures.
# Finished training runs and benchmark results are skipped, so it can be re-run.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"

function Invoke-Step([string[]]$StepArgs) {
    & $py @StepArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed: python $StepArgs" }
}

if (-not (Test-Path $py)) {
    py -3.12 -m venv .venv
    Invoke-Step @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cu126")
    Invoke-Step @("-m", "pip", "install", "-r", "requirements.txt")
    Invoke-Step @("-m", "pip", "install", "-e", ".", "--no-deps")
}

Invoke-Step @("-m", "sciml_inverse.train")
Invoke-Step @("-m", "sciml_inverse.benchmark")
Invoke-Step @("-m", "sciml_inverse.report")
