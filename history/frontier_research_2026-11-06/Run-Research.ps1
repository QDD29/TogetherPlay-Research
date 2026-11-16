[CmdletBinding()]
param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONPATH = (Join-Path $workspace '.togetherplay_work/gpu_torch_overlay') + [IO.Path]::PathSeparator + (Join-Path $workspace 'local_reproduction_results/windows_compat')
$python = Join-Path $workspace '.togetherplay_env/Scripts/python.exe'
$script = Join-Path $PSScriptRoot 'code/benchmark.py'
if ($Smoke) {
    & $python $script --smoke
} else {
    & $python $script
}
exit $LASTEXITCODE
