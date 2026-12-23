# Optional Dependency Checker & Installer for LLM Inference Visualizer (Windows x64)
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\install-dependencies.ps1
#   powershell -ExecutionPolicy Bypass -File .\install-dependencies.ps1 -InstallHeretic
#
# Checks:
#   1. NVIDIA GPU driver (nvidia-smi)
#   2. Microsoft Visual C++ 2015-2022 Redistributable (vcruntime140.dll)
#   3. Optional: Creates an isolated Python venv and installs `heretic-llm` for Stage E3

param(
  [switch]$InstallHeretic,
  [switch]$NonInteractive
)

$ErrorActionPreference = 'Stop'
Write-Host '=== LLM Inference Visualizer — Optional Dependency Setup ===' -ForegroundColor Cyan

# 1. NVIDIA Driver check
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
  $gpuLine = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
  Write-Host "[OK] NVIDIA GPU detected: $gpuLine" -ForegroundColor Green
} else {
  Write-Host "[WARN] nvidia-smi not found. Attach Mode works on any GPU/CPU; CUDA X-Ray requires an NVIDIA GPU + driver." -ForegroundColor Yellow
}

# 2. Visual C++ Redistributable check
$vcDll = Join-Path $env:SystemRoot 'System32\vcruntime140.dll'
if (Test-Path $vcDll) {
  Write-Host "[OK] Visual C++ Redistributable (vcruntime140.dll) is installed." -ForegroundColor Green
} else {
  Write-Host "[MISSING] Visual C++ 2015-2022 Redistributable (x64) not found." -ForegroundColor Yellow
  $winget = Get-Command winget -ErrorAction SilentlyContinue
  if ($winget) {
    $doVc = $NonInteractive -or ((Read-Host 'Install Microsoft VC++ 2015-2022 Redistributable via winget? [y/N]') -match '^[Yy]')
    if ($doVc) {
      & winget install --id Microsoft.VCRedist.2015+.x64 --accept-package-agreements --accept-source-agreements
    }
  } else {
    Write-Host 'Download manually from: https://aka.ms/vs/17/release/vc_redist.x64.exe'
  }
}

# 3. Optional Heretic (Stage E3) install
$wantHeretic = $InstallHeretic.IsPresent
if (-not $wantHeretic -and -not $NonInteractive) {
  $ans = Read-Host 'Install optional Heretic CLI (p-e-w/heretic) in a local Python venv for Stage E3? [y/N]'
  $wantHeretic = ($ans -match '^[Yy]')
}

if ($wantHeretic) {
  $python = Get-Command python -ErrorAction SilentlyContinue
  if (-not $python) {
    Write-Error 'Python 3.10+ is required for Heretic. Install Python from https://www.python.org/downloads/ and re-run.'
    exit 1
  }
  $venvDir = Join-Path $PSScriptRoot '.heretic-venv'
  Write-Host "Creating/updating isolated Python venv at $venvDir ..." -ForegroundColor Cyan
  if (-not (Test-Path $venvDir)) {
    & python -m venv $venvDir
  }
  $pipExe = Join-Path $venvDir 'Scripts\pip.exe'
  $hereticExe = Join-Path $venvDir 'Scripts\heretic.exe'
  & $pipExe install --upgrade pip
  & $pipExe install --upgrade heretic-llm
  Write-Host "[OK] Heretic installed! In the Visualizer's Stage E3 card, set CLI to:" -ForegroundColor Green
  Write-Host "     $hereticExe" -ForegroundColor White
} else {
  Write-Host '[SKIP] Optional Heretic install skipped (you can run again later with -InstallHeretic).'
}

Write-Host '=== Setup complete! Double-click "LLM Inference Visualizer.exe" to launch. ===' -ForegroundColor Cyan
