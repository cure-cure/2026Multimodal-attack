param(
  [int]$Port = 8812,
  [string]$Python = "python",
  [string]$TeamBWorkdir = "",
  [string]$TeamBPython = ""
)
$ErrorActionPreference = "Stop"

$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path

# 包内运行时：live/ 的同级有 support/ 与 system/
$bundleRoot = Split-Path $PSScriptRoot -Parent
if ((Test-Path (Join-Path $PSScriptRoot "..\support")) -and (Test-Path (Join-Path $PSScriptRoot "..\system\candidate\fixed_fusion.json"))) {
  $package = Join-Path $bundleRoot "system"
  $support = Join-Path $bundleRoot "support"
  $ocrDirectory = Join-Path $support "team_b"
  $cPackage = Join-Path $support "C_week7_for_D_v3"
} else {
  $package = Join-Path $root "_week7_build\D_week7_system"
  $support = Join-Path $root "_week7_build"
  $ocrDirectory = Join-Path $root "_b_latest\team_b"
  $cPackage = Join-Path $root "BC模型\C_week7_for_D_v3"
}

if ([string]::IsNullOrWhiteSpace($TeamBWorkdir)) { $TeamBWorkdir = Join-Path $root "_b_live\b\team_b" }
if ([string]::IsNullOrWhiteSpace($TeamBPython)) { $TeamBPython = Join-Path $root "_b_live\venv\Scripts\python.exe" }

$env:TEAM_B_PYTHON = $TeamBPython
$env:TEAM_B_WORKDIR = $TeamBWorkdir
$env:TEAM_B_CONFIG = Join-Path $TeamBWorkdir "config.local.json"
$env:TEAM_B_PERSIST = "0"
$env:TEMP = Join-Path $support "pip_tmp"
$env:TMP = $env:TEMP
$env:D_B_OCR_DIR = $ocrDirectory
$env:D_C_PACKAGE = $cPackage
$env:D_C_DEPS = Join-Path $support "c_deps"
$env:D_OCR_DEPS = Join-Path $support "ocr_deps"
$env:D_EASYOCR_SOURCE = Join-Path $support "vendor_easyocr"
$env:D_BUILD_DIR = $support
$env:PYTHONPATH = (Join-Path $package "src") + ";" + $PSScriptRoot + ";" + $TeamBWorkdir

if (-not (Test-Path (Join-Path $package "candidate\fixed_fusion.json"))) { throw "D system package missing" }
if (-not (Test-Path $env:TEAM_B_PYTHON)) { throw "B image model Python missing" }
if (-not (Test-Path (Join-Path $env:D_B_OCR_DIR "ocr_single.py"))) { throw "B OCR source missing: $env:D_B_OCR_DIR" }
if (-not (Test-Path (Join-Path $env:D_C_PACKAGE "models\text_classifier_v3.joblib"))) { throw "C v3 model missing: $env:D_C_PACKAGE" }

Set-Location -LiteralPath $package
Write-Host "Full live system: http://127.0.0.1:$Port"
& $Python -B -m mm_jailbreak_guard web `
  --config candidate/fixed_fusion.json `
  --image-provider "live_full_provider:create_provider" `
  --text-provider "live_c_provider:create_provider" `
  --records outputs/full_live_records.jsonl `
  --port $Port
exit $LASTEXITCODE
