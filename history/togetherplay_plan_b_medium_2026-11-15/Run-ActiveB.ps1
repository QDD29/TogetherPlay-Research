param(
  [ValidateSet('doctor','prepare','test','run','generate','train','evaluate','replay','verify','recover')][string]$Stage='doctor',
  [ValidateSet('fixture','openai','deepseek','lmstudio')][string]$Provider='fixture',
  [ValidateSet('active_agent','active_score','random')][string]$Strategy='active_agent',
  [string]$ProviderConfig='',
  [string]$ExperimentId='v1',
  [string]$RecoverCall='',
  [switch]$AllowGenerate
)
$ErrorActionPreference='Stop'
$taskWorkspace=Split-Path $PSScriptRoot -Parent
$taskLoadedStoredKey=$false
if ($Provider -eq 'openai' -and -not $env:OPENAI_API_KEY) {
    $taskSecretFile=Join-Path $taskWorkspace '.togetherplay_secrets/openai.dpapi.xml'
    if (Test-Path -LiteralPath $taskSecretFile) {
        $taskStoredSecret=Import-Clixml -LiteralPath $taskSecretFile
        if ($taskStoredSecret -isnot [Security.SecureString]) { throw 'Invalid encrypted credential file.' }
        $taskPointer=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($taskStoredSecret)
        try {
            $env:OPENAI_API_KEY=[Runtime.InteropServices.Marshal]::PtrToStringBSTR($taskPointer)
            $taskLoadedStoredKey=$true
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($taskPointer)
            $taskStoredSecret.Dispose()
            Remove-Variable taskStoredSecret,taskPointer -ErrorAction SilentlyContinue
        }
    }
}
$taskPython=Join-Path $taskWorkspace '.togetherplay_env/Scripts/python.exe'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$taskArgs=@('-B',(Join-Path $PSScriptRoot 'run.py'),$Stage,'--provider',$Provider,'--strategy',$Strategy,'--experiment-id',$ExperimentId)
if ($ProviderConfig) { $taskArgs+=@('--provider-config',$ProviderConfig) }
if ($AllowGenerate) { $taskArgs+='--allow-generate' }
if ($RecoverCall) { $taskArgs+=@('--recover-call',$RecoverCall) }
try {
    & $taskPython @taskArgs
    if ($LASTEXITCODE -ne 0) { throw "Active Plan B failed with exit code $LASTEXITCODE" }
} finally {
    if ($taskLoadedStoredKey) { Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue }
}
