<#
.SYNOPSIS
    RayPort preflight: capture GPU clock/thermal state before and after a run.

.DESCRIPTION
    This exists because of a real retraction. On 18 Nov 2026 we published a claim
    ("empty-space skipping is slower on GPU") that turned out to be an artefact of
    measuring a cold GPU at P8 / 210 MHz on a 256x256 image with one repetition.

    Clock locking via `nvidia-smi -lgc` requires administrator rights and is NOT
    available on the RVCE laptop. So the protocol has to be:

        1. warm the GPU before measuring (the binaries' --reps loop does this,
           but the first rep must be discarded -- see spec/effort_metric.md 4.4)
        2. record pstate / SM clock / temperature / power before and after
        3. discard any run where the SM clock moved more than 5% during the run
        4. report the observed clock band alongside the results

    Usage:
        powershell -ExecutionPolicy Bypass -File tools\preflight.ps1
        powershell -ExecutionPolicy Bypass -File tools\preflight.ps1 -Tag "E2_before"
#>
param(
    [string]$Tag = "preflight",
    [string]$OutDir = "experiments"
)

$ErrorActionPreference = "Continue"

function Get-GpuState {
    try {
        $q = & nvidia-smi --query-gpu=name,pstate,clocks.sm,clocks.max.sm,temperature.gpu,power.draw,driver_version --format=csv,noheader,nounits
        $f = $q -split ","
        return [ordered]@{
            name        = $f[0].Trim()
            pstate      = $f[1].Trim()
            clock_sm    = [int]$f[2].Trim()
            clock_max   = [int]$f[3].Trim()
            temp_c      = [int]$f[4].Trim()
            power_w     = [double]$f[5].Trim()
            driver      = $f[6].Trim()
            utc         = (Get-Date).ToUniversalTime().ToString("o")
        }
    } catch {
        return [ordered]@{ error = "$_" }
    }
}

$admin = ([Security.Principal.WindowsPrincipal] `
    [Security.Principal.WindowsIdentity]::GetCurrent()
).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

$lockOk = $false
$lockMsg = "not attempted"
if ($admin) {
    $lockMsg = (& nvidia-smi -lgc 1530 2>&1 | Out-String).Trim()
    $lockOk  = ($LASTEXITCODE -eq 0)
} else {
    $lockMsg = "skipped: process is not elevated, so -lgc cannot work"
}

$state = Get-GpuState

Write-Host ""
Write-Host "RayPort preflight  [$Tag]" -ForegroundColor Cyan
Write-Host ("  elevated          : {0}" -f $admin)
Write-Host ("  clock lock available: {0}  ({1})" -f $lockOk, $lockMsg)
if ($state.error) {
    Write-Host ("  GPU query failed  : {0}" -f $state.error) -ForegroundColor Red
} else {
    Write-Host ("  gpu               : {0}" -f $state.name)
    Write-Host ("  pstate            : {0}" -f $state.pstate)
    Write-Host ("  sm clock          : {0} MHz of {1} MHz max" -f $state.clock_sm, $state.clock_max)
    Write-Host ("  temperature       : {0} C" -f $state.temp_c)
    Write-Host ("  power draw        : {0} W" -f $state.power_w)
    Write-Host ("  driver            : {0}" -f $state.driver)
}
Write-Host ""

if (-not $lockOk) {
    Write-Host "PROTOCOL: clocks cannot be locked on this machine." -ForegroundColor Yellow
    Write-Host "  - Discard rep 1 of every run (module load + clock ramp)."
    Write-Host "  - Use --reps >= 30 and report median + IQR."
    Write-Host "  - Report the observed SM clock band in the paper, e.g. '1.41-1.58 GHz'." -ForegroundColor Yellow
    Write-Host ""
}

if (-not $state.error -and $state.pstate -ne "P0") {
    Write-Host ("WARNING: GPU is in {0} (idle). A run started now will measure the clock ramp," -f $state.pstate) -ForegroundColor Red
    Write-Host "         not the kernel. Burn in first, e.g.:" -ForegroundColor Red
    Write-Host "           build\raycast_cuda.exe --volume data\vol\s512_f015.vol --ess dense --width 1024 --height 1024 --samples 512 --reps 20" -ForegroundColor Red
    Write-Host ""
}

if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Force -Path $OutDir | Out-Null }
$ts = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$out = Join-Path $OutDir "preflight_${Tag}_${ts}.json"
@{
    tag       = $Tag
    elevated  = $admin
    clock_lock_available = $lockOk
    clock_lock_message   = $lockMsg
    state     = $state
} | ConvertTo-Json -Depth 5 | Set-Content -Path $out -Encoding UTF8
Write-Host "saved -> $out"
exit 0
