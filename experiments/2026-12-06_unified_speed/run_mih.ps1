# Exact multi-index hashing vs brute force on this machine (1 thread), same kernels as bench_all.cpp. About 5-8 minutes. Plug in the charger first.
# usage: powershell -ExecutionPolicy Bypass -File .\run_mih.ps1
param([switch]$AllowBattery)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$local = Join-Path $PSScriptRoot '..\2026-12-03_scale_speed\native\toolchain\mingw64\bin'
if (Test-Path (Join-Path $local 'g++.exe')) { $env:Path = "$((Resolve-Path $local).Path);" + $env:Path }
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) { Write-Host "g++ not found."; exit 1 }
function Get-Bat { $b = (Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue).BatteryStatus; if ($null -eq $b) { 'none' } else { ($b -join ',') } }
if (((Get-Bat) -split ',' | Where-Object { $_ -in '1','4','5' }) -and -not $AllowBattery) { Write-Host "On battery. Plug in and run again."; exit 1 }
& g++ -O3 -std=c++17 -mavx2 -mfma -mpopcnt -fopenmp -mstackrealign mih_win.cpp -o mih_win.exe
if ($LASTEXITCODE -ne 0) { Write-Host "build failed"; exit 1 }
$out = Join-Path $PSScriptRoot 'results_native'; New-Item -ItemType Directory -Force $out | Out-Null
$f = Join-Path $out 'mih.txt'; Remove-Item $f -ErrorAction SilentlyContinue
Add-Content $f ("start=" + (Get-Date -Format s) + " battery=" + (Get-Bat))
$env:OMP_PROC_BIND = 'true'; $env:OMP_PLACES = 'cores'
foreach ($k in 10, 100, 945) {
  Write-Host "== K=$k =="
  $ErrorActionPreference = 'Continue'
  cmd /c ".\mih_win.exe .\data\xfeat $k 1 3 2>&1" | Tee-Object -Append $f
  $rc = $LASTEXITCODE; $ErrorActionPreference = 'Stop'
  if ($rc -ne 0) { Write-Host "mih_win failed (exit $rc)"; exit 1 }
}
Add-Content $f ("end=" + (Get-Date -Format s) + " battery=" + (Get-Bat))
Write-Host "done. results in $f"
