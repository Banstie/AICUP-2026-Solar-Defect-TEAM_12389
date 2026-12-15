# AI CUP 2026 TEAM_12389 — Local Windows AMD Radeon RX 9070 XT (ROCm) Reproduction Runner
$ErrorActionPreference = "Stop"

$PkgRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent $PkgRoot
$PyExe = Join-Path $WorkspaceRoot ".venv\Scripts\python.exe"
if (!(Test-Path $PyExe)) {
    throw "Virtual environment python not found at $PyExe"
}

$DataDir = Join-Path $WorkspaceRoot "data"
$OutJson = Join-Path $PkgRoot "verified_submission\repro_local_9070xt.json"
$RefJson = Join-Path $PkgRoot "verified_submission\sub_1204_S3_polish1536_safe1to1_pruneTail85_EOpure_c09.json"
$ReportJson = Join-Path $PkgRoot "verified_submission\repro_verification_report.json"

Write-Host "[RX 9070 XT] Running full end-to-end raw-image-to-JSON reproduction..."
& $PyExe (Join-Path $PkgRoot "infer.py") `
    --full `
    --backend rocm `
    --data-dir $DataDir `
    --out $OutJson `
    --compare-against $RefJson `
    --report-out $ReportJson

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[RX 9070 XT] Done! Output: $OutJson | Report: $ReportJson"
