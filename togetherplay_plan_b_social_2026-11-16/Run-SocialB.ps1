param(
  [ValidateSet('doctor','prepare','test','run','generate','train','evaluate','replay','verify','recover','qualify')][string]$Stage='doctor',
  [ValidateSet('fixture','openai','fixture_verified','openai_verified','deepseek','lmstudio')][string]$Provider='fixture',
  [string]$RecoverCall='',
  [int]$Limit=0,
  [int]$Offset=0,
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
$taskArgs=@('-B',(Join-Path $PSScriptRoot 'run.py'),$Stage,'--provider',$Provider)
if ($AllowGenerate) { $taskArgs+='--allow-generate' }
if ($RecoverCall) { $taskArgs+=@('--recover-call',$RecoverCall) }
if ($Limit -gt 0) { $taskArgs+=@('--limit',"$Limit") }
if ($Offset -gt 0) { $taskArgs+=@('--offset',"$Offset") }
try {
    & $taskPython @taskArgs
    if ($LASTEXITCODE -ne 0) { throw "Social Plan B failed with exit code $LASTEXITCODE" }
} finally {
    if ($taskLoadedStoredKey) { Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue }
}
