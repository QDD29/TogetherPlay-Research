# Continue only after the already-running active-agent stage has completed.
# Local status files contain stage names only; credentials remain in the runner.
param([switch]$WaitForActive)
$ErrorActionPreference='Stop'
$taskRoot=$PSScriptRoot
$taskPython=Join-Path (Split-Path $taskRoot -Parent) '.togetherplay_env/Scripts/python.exe'
$taskStatus=Join-Path $taskRoot 'audits/coordinator_status.json'
$taskLog=Join-Path $taskRoot 'audits/formal_runner.log'
$env:PYTHONUTF8='1'
function Set-TaskStage([string]$Stage,[string]$Status) {
    @{stage=$Stage;status=$Status;time_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $taskStatus -Encoding UTF8
}
try {
    $taskActiveResult=Join-Path $taskRoot 'runs/openai_active_agent/results/summary.json'
    if ($WaitForActive) {
        Set-TaskStage 'waiting_for_active_agent' 'running'
        $taskDeadline=[DateTime]::UtcNow.AddMinutes(30)
        while (-not (Test-Path -LiteralPath $taskActiveResult)) {
            if ([DateTime]::UtcNow -gt $taskDeadline) { throw 'Active-agent completion marker not received within 30 minutes.' }
            Start-Sleep -Seconds 30
        }
    }
    if (-not (Test-Path -LiteralPath $taskActiveResult)) { throw 'Active-agent results are not complete.' }
    foreach ($taskStrategy in @('active_score','random')) {
        Set-TaskStage $taskStrategy 'running'
        & (Join-Path $taskRoot 'Run-ActiveB.ps1') -Stage run -Provider openai -Strategy $taskStrategy -AllowGenerate *>> $taskLog
    }
    foreach ($taskStrategy in @('active_agent','active_score','random')) {
        Set-TaskStage ('replay_'+$taskStrategy) 'running'
        & (Join-Path $taskRoot 'Run-ActiveB.ps1') -Stage replay -Provider openai -Strategy $taskStrategy *>> $taskLog
    }
    foreach ($taskScript in @('learning_curves.py','summarize_results.py','finalize_live.py')) {
        Set-TaskStage $taskScript 'running'
        & $taskPython -B (Join-Path $taskRoot $taskScript) *>> $taskLog
        if ($LASTEXITCODE -ne 0) { throw ('Failed stage: '+$taskScript) }
    }
    Set-TaskStage 'all_experiments' 'complete'
    Write-Output 'Formal experiments, replay checks, learning curves, report and archive completed.'
} catch {
    # Do not print arbitrary exception text: downstream providers sanitize separately.
    Set-TaskStage 'coordinator' 'failed'
    Write-Error 'Formal experiment coordinator stopped. Inspect the local stage log.'
    exit 1
}
