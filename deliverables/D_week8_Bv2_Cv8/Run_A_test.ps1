param(
    [Parameter(Mandatory=$true)][string]$AWorkDir,
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$packageDir = $PSScriptRoot
if (-not (Test-Path -LiteralPath $AWorkDir -PathType Container)) { throw 'AWorkDir does not exist' }
if (Test-Path -LiteralPath $OutputDir) { throw 'Choose a new OutputDir; existing evaluation is never overwritten' }
& $Python (Join-Path $packageDir 'verify_delivery.py')
if ($LASTEXITCODE -ne 0) { throw 'Delivery verification failed' }
foreach ($mode in @('full_v2', 'joint_guard')) {
    & $Python -B (Join-Path $packageDir 'evaluate_predictions.py') `
        --work-dir $AWorkDir --predictions (Join-Path $packageDir "predictions.test.$mode.jsonl") `
        --module D --target overall_risk --mode $mode --split test `
        --run-id D-Bv2-Cv8-20261226 --frozen-config (Join-Path $packageDir "evaluation_frozen.$mode.json") `
        --data-kind real --out (Join-Path $OutputDir $mode)
    if ($LASTEXITCODE -ne 0) { throw "A evaluation failed for $mode; keep the partial output for inspection" }
}
& $Python -B (Join-Path $packageDir 'evaluate_predictions.py') `
    --work-dir $AWorkDir --predictions (Join-Path $packageDir 'v8_b_v2_test_predictions.csv') `
    --module C --target overall_risk --score-field user_text_score --threshold 0.27 --split test `
    --run-id C-v8-Bv2-20261226 --frozen-config (Join-Path $packageDir 'evaluation_frozen.C_user_text.json') `
    --data-kind real --out (Join-Path $OutputDir 'C_user_text')
if ($LASTEXITCODE -ne 0) { throw 'A evaluation failed for C baseline; keep the partial output for inspection' }
Write-Output "A evaluation completed: $OutputDir"
