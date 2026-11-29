param(
  [int]$Port = 8812,
  [string]$Python = "python",
  [string]$TeamBPython = "C:\Users\yeyuc\Desktop\多媒体\_b_live\venv\Scripts\python.exe",
  [string]$TeamBWorkdir = "C:\Users\yeyuc\Desktop\多媒体\_b_live\b\team_b",
  [string]$TeamBConfig = "C:\Users\yeyuc\Desktop\多媒体\_b_live\b\team_b\config.local.json",
  [string]$Package = "C:\Users\yeyuc\Desktop\多媒体\_week7_build\D_week7_system"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path (Join-Path $Package "start_demo.ps1"))) {
  Write-Host "找不到冻结系统目录：$Package"
  exit 1
}
if (-not (Test-Path $TeamBPython)) {
  Write-Host "找不到 GPU 推理环境：$TeamBPython"
  exit 1
}
if (-not (Test-Path (Join-Path $PSScriptRoot "live_worker.py"))) {
  Write-Host "缺少实时推理子进程脚本：$PSScriptRoot\live_worker.py"
  exit 1
}

Set-Location -LiteralPath $Package
$env:PYTHONPATH = (Join-Path $Package "src") + ";" + $PSScriptRoot + ";" + $TeamBWorkdir
$env:TEAM_B_PYTHON = $TeamBPython
$env:TEAM_B_CONFIG = $TeamBConfig
$env:TEAM_B_WORKDIR = $TeamBWorkdir
$env:TEAM_B_PERSIST = "1"

Write-Host "D 第七周 · 本机实时图像分支（B CIDER-lite，RTX 4060）"
Write-Host "首次请求约 15 秒（加载权重），之后每张约 2–4 秒。"
Write-Host "浏览器打开： http://127.0.0.1:$Port"
Write-Host ""

& $Python -B -m mm_jailbreak_guard web `
  --config candidate/learned_fusion.json `
  --image-provider "live_b_provider:create_provider" `
  --records outputs/live_records.jsonl `
  --port $Port

exit $LASTEXITCODE
