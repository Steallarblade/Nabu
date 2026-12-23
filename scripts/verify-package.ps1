# Verify a packaged 1-folder portable Windows release of LLM Inference Visualizer.
# Checks: required files, SHA256SUMS.txt integrity, clean launch + stay-alive smoke test,
# and Windows Event Viewer Application Log (Event ID 1000) for any crash during the test.

param(
  [string]$PackageDir = (Join-Path $PSScriptRoot '..\dist\LLM-Inference-Visualizer-win32-x64'),
  [int]$LaunchSeconds = 12
)

$ErrorActionPreference = 'Stop'
$pkg = (Resolve-Path $PackageDir).Path
Write-Host "=== Verifying portable package: $pkg ==="

# 1. Required files
$required = @(
  'LLM Inference Visualizer.exe',
  'LICENSE',
  'THIRD_PARTY_LICENSES.txt',
  'SHA256SUMS.txt',
  'resources\app\package.json',
  'resources\app\src\main\main.js',
  'resources\app\engines\registry.js',
  'resources\xray\llama-server.exe'
)
foreach ($rel in $required) {
  $full = Join-Path $pkg $rel
  if (-not (Test-Path $full)) {
    Write-Error "MISSING required package file: $rel"
    exit 1
  }
}
Write-Host "[PASS] All $($required.Count) required files present."

# 2. Verify SHA256SUMS.txt
$sumFile = Join-Path $pkg 'SHA256SUMS.txt'
$lines = Get-Content $sumFile | Where-Object { $_.Trim() -ne '' }
$checked = 0
foreach ($line in $lines) {
  if ($line -match '^([0-9a-fA-F]{64})\s+(.+)$') {
    $expected = $Matches[1].ToLower()
    $relPath = $Matches[2].Trim() -replace '/', '\'
    $full = Join-Path $pkg $relPath
    if (-not (Test-Path $full)) { Write-Error "SHA256SUMS target missing: $relPath"; exit 1 }
    $actual = (Get-FileHash -Algorithm SHA256 -Path $full).Hash.ToLower()
    if ($actual -ne $expected) { Write-Error "SHA256 MISMATCH on $relPath"; exit 1 }
    $checked++
  }
}
Write-Host "[PASS] Verified $checked SHA-256 hashes in SHA256SUMS.txt."

# 3. Launch smoke test (--safe-mode so no background network/hardware scans run)
$exePath = Join-Path $pkg 'LLM Inference Visualizer.exe'
$startedAt = Get-Date
Write-Host "Launching packaged app in --safe-mode for $LaunchSeconds seconds..."
$proc = Start-Process -FilePath $exePath -ArgumentList '--safe-mode' -WorkingDirectory $pkg -PassThru
Start-Sleep -Seconds $LaunchSeconds
if ($proc.HasExited) {
  Write-Error "Packaged app exited prematurely with code $($proc.ExitCode)."
  exit 1
}
Write-Host "[PASS] Packaged app stayed alive for $LaunchSeconds s (PID $($proc.Id)). Stopping cleanly..."
Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1

# 4. Windows Event Viewer Application Crash check (Event ID 1000)
$crashes = Get-WinEvent -FilterHashtable @{ LogName = 'Application'; Id = 1000; StartTime = $startedAt.AddSeconds(-5) } -ErrorAction SilentlyContinue |
  Where-Object { $_.Message -match 'LLM Inference Visualizer|llama-server' }
if ($crashes) {
  Write-Error "Detected Event Viewer ID 1000 crash during launch test!"
  $crashes | Format-List TimeCreated, Message
  exit 1
}
Write-Host "[PASS] Zero Event Viewer ID 1000 crashes detected."
Write-Host "=== PACKAGE VERIFICATION PASSED ==="
