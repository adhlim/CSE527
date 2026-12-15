# POST-HOC speed of the 32-byte code (packed 4-bit, index-L2) in the Table III harness. Plug in the charger, Balanced plan, close other apps.
# usage (PowerShell):  powershell -ExecutionPolicy Bypass -File .\run_packed4.ps1          (K = 1..10000, 1/4/8 threads, about 30 minutes)
#                      powershell -ExecutionPolicy Bypass -File .\run_packed4.ps1 -Quick   (K up to 1000, about 5 minutes)
param([switch]$Quick, [switch]$AllowBattery)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$local = Join-Path $PSScriptRoot '..\..\2026-12-03_scale_speed\native\toolchain\mingw64\bin'
if (Test-Path (Join-Path $local 'g++.exe')) { $env:Path = "$((Resolve-Path $local).Path);" + $env:Path }
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) { Write-Host "g++ not found"; exit 1 }
function Get-Bat { $b = (Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue).BatteryStatus; if ($null -eq $b) { 'none' } else { ($b -join ',') } }
function Test-OnBattery { $s = (Get-Bat) -split ','; return [bool]($s | Where-Object { $_ -in '1', '4', '5' }) }
if ((Test-OnBattery) -and -not $AllowBattery) { Write-Host "Running on battery. Plug in the charger and run again."; exit 1 }
$data = Resolve-Path '..\..\2026-12-06_unified_speed\data\xfeat'
$out = Join-Path $PSScriptRoot 'results_native'; New-Item -ItemType Directory -Force $out | Out-Null
& g++ -O3 -std=c++17 -mavx2 -mfma -mpopcnt -fopenmp -mstackrealign -static bench_packed4.cpp -o bench_packed4.exe
if ($LASTEXITCODE -ne 0) { & g++ -O3 -std=c++17 -mavx2 -mfma -mpopcnt -fopenmp -mstackrealign bench_packed4.cpp -o bench_packed4.exe; if ($LASTEXITCODE -ne 0) { Write-Host "build failed"; exit 1 } }
[ordered]@{ cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name; compiler = ((g++ --version) | Select-Object -First 1)
  power_plan = ((powercfg /getactivescheme) -join ' '); battery_status_at_start = (Get-Bat); date = (Get-Date -Format s) } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $out 'env.json')
$k = if ($Quick) { '1,10,100,1000' } else { '1,10,100,1000,5000,10000' }
$env:OMP_PROC_BIND = 'true'; $env:OMP_PLACES = 'cores'
foreach ($t in 1, 4, 8) {
  Write-Host "== threads $t =="
  & .\bench_packed4.exe $data .\et16.f32 (Join-Path $out "packed4_t$t.csv") $t 3 $k 3.0e9
  if ($LASTEXITCODE -ne 0) { Write-Host "benchmark exited with code $LASTEXITCODE"; exit $LASTEXITCODE }
  if (Test-OnBattery) { Write-Host "WARNING: on battery during threads=$t; discard this run." }
}
Write-Host "done. results in $out"
