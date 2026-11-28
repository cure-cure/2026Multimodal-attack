param(
  [string]$PackageZip = (Join-Path $PSScriptRoot "D_week7_system_package.zip"),
  [string]$PythonPath = "python",
  [int]$Port = 8765,
  [string]$OutFile = (Join-Path $PSScriptRoot "WEEK7_STARTUP_CHECK.json"),
  [switch]$KeepTemp
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $PackageZip)) {
  throw "找不到系统包：$PackageZip"
}

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) "d_week7_check_$stamp"
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

try {
  Write-Host "解压到独立目录：$tempRoot"
  Expand-Archive -Path $PackageZip -DestinationPath $tempRoot -Force
  $packageRoot = Join-Path $tempRoot "D_week7_system"
  if (-not (Test-Path -LiteralPath $packageRoot)) {
    throw "压缩包结构不符合预期：缺少 D_week7_system 目录"
  }

  $tool = Join-Path $packageRoot "tools\check_package.ps1"
  if (-not (Test-Path -LiteralPath $tool)) {
    throw "包内缺少 tools\check_package.ps1"
  }

  & powershell -ExecutionPolicy Bypass -File $tool -PackageRoot $packageRoot -PythonPath $PythonPath -Port $Port -OutFile $OutFile
  $code = $LASTEXITCODE
  Write-Host "检查结果已写入：$OutFile（退出码 $code）"
  exit $code
} finally {
  if (-not $KeepTemp) {
    Set-Location -LiteralPath $PSScriptRoot
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
  }
}
