# Build dmatch natively (Windows g++) and check it against the numpy reference.
# usage (PowerShell):  powershell -ExecutionPolicy Bypass -File .\run_check.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$local = Join-Path $PSScriptRoot '..\2026-12-03_scale_speed\native\toolchain\mingw64\bin'
if (Test-Path (Join-Path $local 'g++.exe')) { $env:Path = "$((Resolve-Path $local).Path);" + $env:Path }
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) { Write-Host "g++ not found"; exit 1 }
(g++ --version) | Select-Object -First 1
& g++ -O3 -std=c++17 -mavx2 -mpopcnt -fopenmp -static -Wall dmatch.cpp -o dmatch.exe
if ($LASTEXITCODE -ne 0) { & g++ -O3 -std=c++17 -mavx2 -mpopcnt -fopenmp -Wall dmatch.cpp -o dmatch.exe; if ($LASTEXITCODE -ne 0) { Write-Host "build failed"; exit 1 } }
$vpy = Join-Path $PSScriptRoot '..\2026-12-06_unified_speed\.venv\Scripts\python.exe'
if (Test-Path $vpy) { $py = (Resolve-Path $vpy).Path } elseif (Get-Command py -ErrorAction SilentlyContinue) { $py = 'py' } else { $py = 'python' }
& $py -c "import numpy" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "numpy not found for $py (run ..\2026-12-06_unified_speed\run_faiss.ps1 once, it creates a venv with numpy)"; exit 1 }
& $py check.py .\dmatch.exe .\data 2>&1 | Tee-Object -FilePath check_native.txt
exit $LASTEXITCODE
