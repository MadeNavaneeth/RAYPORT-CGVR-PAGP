<#
.SYNOPSIS
    Run a short RayPort CUDA demo and compare dense vs exact brick ESS.

.DESCRIPTION
    This is a visual/correctness smoke demo, not a benchmark. It uses one warm-up
    plus one recorded render per mode, then checks the two PPM images exactly.
    Do not quote the single-run timings as performance results.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\demo_live.ps1
#>
param([switch]$NoBrowser)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Push-Location $Repo
try {
    $Cuda = Join-Path $Repo "build\raycast_cuda.exe"
    $Volume = "data\vol\s128_f015.vol"
    if (-not (Test-Path $Cuda)) {
        throw "CUDA binary missing. Build first with tools\build_local.bat."
    }
    if (-not (Test-Path $Volume)) {
        throw "Demo volume missing: $Volume"
    }
    $TempText = & nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) {
        throw "nvidia-smi could not read GPU state."
    }
    $TempC = [double]::Parse("$TempText".Trim(), [Globalization.CultureInfo]::InvariantCulture)
    if ($TempC -ge 80) {
        throw "GPU is $TempC C. Wait for it to cool below 80 C before running the demo."
    }
    if (-not (Test-Path "out")) {
        New-Item -ItemType Directory -Path "out" | Out-Null
    }

    Write-Host "RayPort live demo: CUDA dense render" -ForegroundColor Cyan
    & $Cuda --volume $Volume --out "out\demo_live_dense.ppm" --ess dense `
        --width 512 --height 512 --samples 256 --warmup 2 --reps 1
    if ($LASTEXITCODE -ne 0) { throw "Dense render failed." }

    Write-Host "`nRayPort live demo: CUDA exact brick ESS" -ForegroundColor Cyan
    & $Cuda --volume $Volume --out "out\demo_live_brick.ppm" --ess brick `
        --brick 8 --brick-dilate 1 --width 512 --height 512 --samples 256 `
        --warmup 2 --reps 1
    if ($LASTEXITCODE -ne 0) { throw "Brick render failed." }

    Write-Host "`nExact image comparison (not a timing benchmark):" -ForegroundColor Cyan
    & python "analysis\imgdiff.py" "out\demo_live_dense.ppm" `
        "out\demo_live_brick.ppm" --tol 0
    if ($LASTEXITCODE -ne 0) { throw "Images differ; do not present this run as an exact match." }

    python -c "from PIL import Image; Image.open('out/demo_live_dense.ppm').save('out/demo_live_dense.png'); Image.open('out/demo_live_brick.ppm').save('out/demo_live_brick.png')"
    if ($LASTEXITCODE -ne 0) {
        throw "PNG preview conversion failed. Install the project requirements, then rerun."
    }
    Write-Host "`nOpen these images to show the actual renderer output:" -ForegroundColor Green
    Write-Host "  $Repo\out\demo_live_dense.png"
    Write-Host "  $Repo\out\demo_live_brick.png"
    Write-Host "Timing from this one-run demo is illustrative only, not a benchmark result." -ForegroundColor Yellow
    & python "tools\build_results_page.py"
    if ($LASTEXITCODE -ne 0) { throw "Could not build the results page." }
    $ResultsPage = Join-Path $Repo "docs\results\RayPort_Results.html"
    Write-Host "`nResults page: $ResultsPage" -ForegroundColor Green
    if (-not $NoBrowser) { Invoke-Item -LiteralPath $ResultsPage }
}
finally {
    Pop-Location
}
