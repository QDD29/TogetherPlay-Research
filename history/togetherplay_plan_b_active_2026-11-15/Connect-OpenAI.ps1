# Optional DPAPI storage allows later experiments under the same Windows account.
param([switch]$ForAgent)
$ErrorActionPreference='Stop'
$taskSecret=Read-Host 'Paste OpenAI API key (hidden input), then press Enter' -AsSecureString
if ($taskSecret.Length -eq 0) { $taskSecret.Dispose(); throw 'No API key entered.' }
if ($ForAgent) {
    $taskSecretDir=Join-Path (Split-Path $PSScriptRoot -Parent) '.togetherplay_secrets'
    New-Item -ItemType Directory -Path $taskSecretDir -Force | Out-Null
    Set-Content -LiteralPath (Join-Path $taskSecretDir '.gitignore') -Value '*' -Encoding ASCII
    $taskSecret | Export-Clixml -LiteralPath (Join-Path $taskSecretDir 'openai.dpapi.xml')
    Write-Host 'Saved with Windows user encryption for subsequent local experiments.'
}
$taskPointer=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($taskSecret)
try {
    $env:OPENAI_API_KEY=[Runtime.InteropServices.Marshal]::PtrToStringBSTR($taskPointer)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($taskPointer)
    $taskSecret.Dispose()
    Remove-Variable taskSecret,taskPointer -ErrorAction SilentlyContinue
}
Write-Host 'Key loaded. No API request sent.'
& (Join-Path $PSScriptRoot 'Run-ActiveB.ps1') -Stage doctor -Provider openai
