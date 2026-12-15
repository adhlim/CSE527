# Unified native benchmark: XFeat (64-D) and SuperPoint (256-D), same source and loop for every arm. Plug in the charger first.
# usage (PowerShell):  powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Quick   (K up to 1000, about 10 minutes)
#                      powershell -ExecutionPolicy Bypass -File .\run_all.ps1          (XFeat K up to 10000, SuperPoint up to 2500, about 45 minutes)
param([switch]$Quick, [switch]$AllowBattery)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$local = Join-Path $PSScriptRoot '..\2026-12-03_scale_speed\native\toolchain\mingw64\bin'
if (Test-Path (Join-Path $local 'g++.exe')) { $env:Path = "$((Resolve-Path $local).Path);" + $env:Path }
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) { Write-Host "g++ not found (expected ..\2026-12-03_scale_speed\native\toolchain\mingw64\bin\g++.exe)."; exit 1 }
function Get-Bat { $b = (Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue).BatteryStatus; if ($null -eq $b) { 'none' } else { ($b -join ',') } }
function Test-OnBattery { $s = (Get-Bat) -split ','; return [bool]($s | Where-Object { $_ -in '1', '4', '5' }) }
if ((Test-OnBattery) -and -not $AllowBattery) { Write-Host "Running on battery. Plug in the charger and run again (or pass -AllowBattery)."; exit 1 }
$out = Join-Path $PSScriptRoot 'results_native'
New-Item -ItemType Directory -Force $out | Out-Null
(g++ --version) | Select-Object -First 1
& g++ -O3 -std=c++17 -mavx2 -mfma -mpopcnt -fopenmp -mstackrealign -static bench_all.cpp -o bench_all.exe
if ($LASTEXITCODE -ne 0) {
  Write-Host "static link failed, retrying dynamic"
  & g++ -O3 -std=c++17 -mavx2 -mfma -mpopcnt -fopenmp -mstackrealign bench_all.cpp -o bench_all.exe
  if ($LASTEXITCODE -ne 0) { Write-Host "build failed"; exit 1 } }
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$cs = Get-CimInstance Win32_ComputerSystem
[ordered]@{
  cpu = $cpu.Name; cores = $cpu.NumberOfCores; logical = $cpu.NumberOfLogicalProcessors
  ram_gb = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1); hypervisor_present = $cs.HypervisorPresent
  power_plan_guid = ([regex]::Match(((powercfg /getactivescheme) -join ' '), '[0-9a-fA-F]{8}-([0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}').Value); battery_status_at_start = (Get-Bat)
  os = [Environment]::OSVersion.VersionString; compiler = ((g++ --version) | Select-Object -First 1); date = (Get-Date -Format s)
} | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $out 'env.json')
$kx = if ($Quick) { '1,10,100,1000' } else { '1,10,100,1000,5000,10000' }
$ks = if ($Quick) { '1,10,100,1000' } else { '1,10,100,1000,2500' }
$env:OMP_PROC_BIND = 'true'; $env:OMP_PLACES = 'cores'
foreach ($t in 1, 4, 8) {
  Write-Host "== threads $t =="
  Add-Content (Join-Path $out 'power_log.txt') ("threads=$t start=" + (Get-Date -Format s) + " battery=" + (Get-Bat))
  & .\bench_all.exe .\data\xfeat 64 (Join-Path $out "all_t$t.csv") $t 3 $kx 3.0e9
  if ($LASTEXITCODE -ne 0) { Write-Host "benchmark (xfeat) exited with code $LASTEXITCODE"; exit $LASTEXITCODE }
  & .\bench_all.exe .\data\superpoint 256 (Join-Path $out "all_t$t.csv") $t 3 $ks 3.0e9
  if ($LASTEXITCODE -ne 0) { Write-Host "benchmark (superpoint) exited with code $LASTEXITCODE"; exit $LASTEXITCODE }
  Add-Content (Join-Path $out 'power_log.txt') ("threads=$t end=" + (Get-Date -Format s) + " battery=" + (Get-Bat))
  if (Test-OnBattery) { Write-Host "WARNING: battery state changed to discharging during threads=$t; discard this run." }
}
Write-Host "done. results in $out"
