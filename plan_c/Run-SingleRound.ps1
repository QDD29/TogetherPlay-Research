param([int]$Limit=0,[switch]$Fixture,[switch]$Expanded,[ValidateSet(500,1000,3013)][int]$Size=500,[int]$Tail=0)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$loaded=$false
try {
    if (!$Fixture -and !$env:OPENAI_API_KEY) {
        $secret=Import-Clixml (Join-Path $root '.togetherplay_secrets/openai.dpapi.xml')
        $ptr=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
        try { $env:OPENAI_API_KEY=[Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr); $loaded=$true }
        finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr); $secret.Dispose() }
    }
    $opts=@('--limit',"$Limit")
    if ($Fixture) { $opts+='--fixture' }
    if ($Expanded -and $Size -eq 3013) {
        & (Join-Path $root '.togetherplay_env/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'independent3013.py') generate
    } elseif ($Expanded) {
        & (Join-Path $root '.togetherplay_env/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'expanded500.py') generate --size $Size --tail $Tail
    } else {
        & (Join-Path $root '.togetherplay_env/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'single_round.py') @opts
    }
    if ($LASTEXITCODE) { throw "Single-round generation exited $LASTEXITCODE" }
} finally { if ($loaded) { Remove-Item Env:OPENAI_API_KEY } }
