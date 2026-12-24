# RUN20261222-01-4090: check (8 prechecks), smoke (the 8 prechecks, then one diagnostic run on seed 42; no signature), run (signed, after the smoke passed:
# the 8 prechecks, then the 8 cells, one try each). The first failure stops everything.
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_all8.ps1 -Mode check
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_all8.ps1 -Mode smoke
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_all8.ps1 -Mode run
param([Parameter(Mandatory=$true)][ValidateSet('check','smoke','run')][string]$Mode)
$H = $PSScriptRoot
function Say($m) { $l = "$((Get-Date).ToUniversalTime().ToString('s'))Z $m"; $l | Out-File "$H\all8.log" -Append -Encoding ascii; Write-Output $l }
$man = (Get-FileHash "$H\MANIFEST.txt").Hash.ToLower()
$sign = "RUN20261222-01-4090 SIGNED $man"
$smokeLine = "SMOKE PASS RUN20261222-01-4090 $man"
if ($Mode -eq 'smoke' -and (Test-Path "$H\smoke_waves_D4")) { Say 'STOP the smoke was started before (smoke_waves_D4 is there)'; exit 2 }
if ($Mode -eq 'run') {
    if (-not ((Test-Path "$H\SIGNED.txt") -and @(Get-Content "$H\SIGNED.txt" | ForEach-Object { $_.Trim() }) -ccontains $sign)) { Say "STOP not signed (SIGNED.txt needs the line: $sign)"; exit 2 }
    if (-not ((Test-Path "$H\SMOKE_PASS.txt") -and @(Get-Content "$H\SMOKE_PASS.txt" | ForEach-Object { $_.Trim() }) -ccontains $smokeLine)) { Say 'STOP the smoke has not passed on this pack (-Mode smoke)'; exit 2 }
    if (Test-Path "$H\STARTED.txt") { Say 'STOP started before (one try only)'; exit 2 }
}
$cells = 'wind_D2','waves_D2','cur_D2','actcap_D2','wind_D4','waves_D4','cur_D4','actcap_D4'
function One($cell, $m) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$H\run_trial_c_cell.ps1" -Cell $cell -Mode $m *> "$H\$($cell)_$($m)_$((Get-Date).ToUniversalTime().ToString('HHmmss')).txt"
    if ($LASTEXITCODE -ne 0) { Say "STOP at $cell $m rc $LASTEXITCODE"; exit 3 }
    Say "OK $cell $m"
}
foreach ($c in $cells) { One $c 'precheck' }
if ($Mode -eq 'check') { Say 'ALL 8 PRECHECKS PASS; next: -Mode smoke'; exit 0 }
if ($Mode -eq 'smoke') { One 'waves_D4' 'smoke'; Say "SMOKE PASS; to sign: $sign"; exit 0 }
"$((Get-Date).ToUniversalTime().ToString('s'))Z" | Out-File "$H\STARTED.txt" -Encoding ascii
foreach ($c in $cells) { One $c 'run' }
Say 'ALL 8 CELLS DONE'
