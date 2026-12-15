# FAISS baseline on this Windows machine, same CPU / power state as run_all.ps1 (1 thread), plus my byte-L1 kernel on the same 945 images.
# Needs Python 3.9+ (py or python). Creates .venv here and installs numpy + faiss-cpu from PyPI. Plug in the charger first.
# usage: powershell -ExecutionPolicy Bypass -File .\run_faiss.ps1            (about 15-25 minutes)
param([switch]$AllowBattery)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Get-Bat { $b = (Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue).BatteryStatus; if ($null -eq $b) { 'none' } else { ($b -join ',') } }
if (((Get-Bat) -split ',' | Where-Object { $_ -in '1','4','5' }) -and -not $AllowBattery) { Write-Host "On battery. Plug in and run again."; exit 1 }
$py = (Get-Command py -ErrorAction SilentlyContinue); $pyexe = $null
if ($py) { $pyexe = 'py' } elseif (Get-Command python -ErrorAction SilentlyContinue) { $pyexe = 'python' }
if (-not $pyexe) { Write-Host "Python not found. Install it (for example: winget install Python.Python.3.12), open a new PowerShell and run this again."; exit 1 }
if (-not (Test-Path .\.venv\Scripts\python.exe)) { & $pyexe -m venv .venv; if ($LASTEXITCODE -ne 0) { Write-Host "venv failed"; exit 1 } }
$vpy = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $vpy -m pip install --quiet --upgrade pip numpy faiss-cpu
if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed (no faiss-cpu wheel for this Python?). Try Python 3.12."; exit 1 }
& $vpy -c "import faiss,numpy;print('faiss',faiss.__version__,'numpy',numpy.__version__)"
$out = Join-Path $PSScriptRoot 'results_native'; New-Item -ItemType Directory -Force $out | Out-Null
Add-Content (Join-Path $out 'power_log.txt') ("faiss start=" + (Get-Date -Format s) + " battery=" + (Get-Bat))
$env:PYTHONUNBUFFERED = '1'
# FAISS prints warnings on stderr; PowerShell must not treat them as errors. Start from a clean csv (the script appends).
Remove-Item (Join-Path $out 'faiss_945k.csv') -ErrorAction SilentlyContinue
$ErrorActionPreference = 'Continue'
cmd /c "`"$vpy`" .\faiss_win.py .\data\xfeat `"$(Join-Path $out 'faiss_945k.csv')`" 945000 1 flat,ivf,pq,hnsw 2>&1" | Tee-Object (Join-Path $out 'faiss_945k.log')
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Host "faiss run failed (exit $rc)"; exit 1 }
# my kernels on the same 945 images, 1 thread, same harness as run_all.ps1 (needs bench_all.exe from run_all.ps1)
if (Test-Path .\bench_all.exe) {
  $env:OMP_PROC_BIND = 'true'; $env:OMP_PLACES = 'cores'
  & .\bench_all.exe .\data\xfeat 64 (Join-Path $out 'k945_t1.csv') 1 5 945 3.0e9
}
else { Write-Host "bench_all.exe missing: run run_all.ps1 first (it builds it), then run only the last step again." }
Add-Content (Join-Path $out 'power_log.txt') ("faiss end=" + (Get-Date -Format s) + " battery=" + (Get-Bat))
Write-Host "done. results in $out"
