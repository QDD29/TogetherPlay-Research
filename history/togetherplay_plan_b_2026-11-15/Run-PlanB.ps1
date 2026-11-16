param([ValidateSet('prepare','generate','replay','train','test')][string]$Stage='replay', [switch]$AllowGenerate)
$ErrorActionPreference='Stop'
$taskRoot=$PSScriptRoot
$taskWorkspace=Split-Path $taskRoot -Parent
$taskPython=Join-Path $taskWorkspace '.togetherplay_env/Scripts/python.exe'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:PYTHONPATH=(Join-Path $taskWorkspace '.togetherplay_work/gpu_torch_overlay')+[IO.Path]::PathSeparator+(Join-Path $taskWorkspace 'local_reproduction_results/windows_compat')
Push-Location $taskRoot
try {
  if ($Stage -eq 'test') { & $taskPython -B -m unittest discover -s tests -v }
  elseif ($Stage -eq 'generate' -and $AllowGenerate) { & $taskPython -B run.py generate --allow-generate }
  else { & $taskPython -B run.py $Stage }
  if ($LASTEXITCODE -ne 0) { throw "Plan B stage failed with code $LASTEXITCODE" }
} finally { Pop-Location }
