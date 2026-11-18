[CmdletBinding()]
param(
    [ValidateSet('restore','train','smoke','all')][string]$Phase = 'restore',
    [string]$Python = 'python',
    [string]$GpuOverlay,
    [string]$RunDirectory
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
if (!$RunDirectory) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $RunDirectory = Join-Path $PSScriptRoot "runs/$stamp"
}
$runArgs = @('-B', (Join-Path $PSScriptRoot 'runner/run_local.py'), $Phase,
    '--baseline', (Join-Path $PSScriptRoot 'baseline'),
    '--work', (Join-Path $RunDirectory 'work'), '--out', (Join-Path $RunDirectory 'results'))
if ($GpuOverlay) { $runArgs += @('--gpu-overlay', (Resolve-Path -LiteralPath $GpuOverlay).Path) }
& $Python @runArgs
exit $LASTEXITCODE
