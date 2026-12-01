param(
    [string]$Compiler = "C:\msys64\ucrt64\bin\g++.exe"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $Compiler)) { throw "OpenACC GCC compiler not found: $Compiler" }
New-Item -ItemType Directory -Force -Path (Join-Path $repo "build") | Out-Null
$env:PATH = (Split-Path -Parent $Compiler) + [IO.Path]::PathSeparator + $env:PATH
Push-Location $repo
try {
    & $Compiler -std=c++17 -O2 -ffp-contract=off -fopenacc `
        kernels/openacc/raycast_openacc.cpp -o build/raycast_openacc.exe
    if ($LASTEXITCODE -ne 0) { throw "OpenACC compilation failed ($LASTEXITCODE)" }
    Write-Host "Built build/raycast_openacc.exe. This compiler may support host execution only."
} finally {
    Pop-Location
}
