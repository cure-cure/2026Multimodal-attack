param([int]$Port = 8812, [string]$Python = "python")
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$package = Join-Path $root "_week7_build\D_week7_system"
$b = Join-Path $root "_b_live\b\team_b"
$env:TEAM_B_PYTHON = Join-Path $root "_b_live\venv\Scripts\python.exe"
$env:TEAM_B_WORKDIR = $b
$env:TEAM_B_CONFIG = Join-Path $b "config.local.json"
$env:TEAM_B_PERSIST = "0"
$env:TEMP = Join-Path $root "_week7_build\pip_tmp"
$env:TMP = $env:TEMP
$env:PYTHONPATH = (Join-Path $package "src") + ";" + $PSScriptRoot + ";" + $b
if (-not (Test-Path (Join-Path $package "candidate\fixed_fusion.json"))) { throw "D system package missing" }
if (-not (Test-Path $env:TEAM_B_PYTHON)) { throw "B image model Python missing" }
Set-Location -LiteralPath $package
Write-Host "Full live system: http://127.0.0.1:$Port"
& $Python -B -m mm_jailbreak_guard web `
  --config candidate/fixed_fusion.json `
  --image-provider "live_full_provider:create_provider" `
  --text-provider "live_c_provider:create_provider" `
  --records outputs/full_live_records.jsonl `
  --port $Port
exit $LASTEXITCODE
