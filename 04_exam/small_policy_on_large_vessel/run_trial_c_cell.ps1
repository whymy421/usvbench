# Trial C, perturbed cells (the local 4090, self-contained folder): the BlueBoat reach 42 policy drives the WAM-V, one cell per call, 64 episodes, no training.
# RUN20261222-01-4090. Made from the 4080 pack's run_trial_c_cell.ps1 (e583ef51); the evaluation's own arguments are untouched.
# New: python and hydra 1.3.4 of this machine, cap_run.py, watch_4090.ps1 (memory limits, idle, pauses not counted), the signature with the pack's sha.
# Cross-vessel trial, not a formal result.
# -Mode smoke (waves_D4 only, no signature, once): the same command with evaluation seed 42 as a diagnostic run, into smoke_waves_D4; no report, not a result.
# -Mode run needs the smoke's pass on this very pack (SMOKE_PASS.txt). Seed 90001 cannot be used: no hazard pool is pinned for it.
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_trial_c_cell.ps1 -Cell wind_D2 -Mode precheck
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_trial_c_cell.ps1 -Cell wind_D2 -Mode run
param([Parameter(Mandatory=$true)][ValidateSet('precheck','smoke','run')][string]$Mode,
    [Parameter(Mandatory=$true)][ValidateSet('wind_D2','waves_D2','cur_D2','actcap_D2','wind_D4','waves_D4','cur_D4','actcap_D4')][string]$Cell, [int]$TimeoutMin = 30)
$ErrorActionPreference = 'Stop'
$self = Get-Process -Id $PID; $self.PriorityClass = 'Idle'                     # the children inherit both
if ([Environment]::ProcessorCount -ge 32) { $self.ProcessorAffinity = [IntPtr][int64]4294901760 }
$H = $PSScriptRoot
$B = $H                                   # everything is in this folder
$tier = $Cell.Split('_')[1]
$Suite = @{wind='wind';waves='waves';cur='current';actcap='actuator.cap'}[$Cell.Split('_')[0]] + '=' + $tier
$T = "$B\tree"
$PY = 'E:\anaconda\envs\isaaclab\python.exe'
$R = "$B\training_run"
$CK = "$B\agent_32000.pt"
$CKSHA = 'd1880a15074208b234280ed0573df9464faa8b23a2754a03f02fcf09e4d9d14d'
$POOL = "$B\pools\reach__wamv_vrx_v2_opt1__seed11002.json.gz"
$POOLSHA = '8d575a8cd1154e1c261fffb1d4fa98c3839ec41106066e7fad32a2a52885837d'
$POOL42 = "$B\pools\reach__wamv_vrx_v2_opt1.json.gz"                          # seed 42, smoke only
$POOL42SHA = 'd1fb96c3fb38d7fe740f1492717d596c8042bd3638bc704249ffb3977d9aaea4'

function Fail($why) {
    $line = "$((Get-Date).ToUniversalTime().ToString('s'))Z FAIL: $why"
    $line | Out-File "$H\trial_c_cells.log" -Append -Encoding utf8
    Write-Output $line
    exit 1
}
function Sha($f) { if (-not (Test-Path -LiteralPath $f)) { Fail "missing $f" }; (Get-FileHash -LiteralPath $f).Hash.ToLower() }
function CheckList($list, $root) {
    $n = 0
    foreach ($line in Get-Content -LiteralPath $list -Encoding UTF8) {
        $want, $rel = $line -split '  ', 2
        if ((Sha (Join-Path $root $rel)) -ne $want) { Fail "hash differs: $rel" }
        $n++
    }
    Write-Output "ok   $n files match $list"
}
trap { Fail "$_" }

$sign = "RUN20261222-01-4090 SIGNED $(Sha "$B\MANIFEST.txt")"
if ($Mode -eq 'run' -and -not ((Test-Path "$B\SIGNED.txt") -and @(Get-Content "$B\SIGNED.txt" | ForEach-Object { $_.Trim() }) -ccontains $sign)) { Fail "not signed (SIGNED.txt needs the line: $sign)" }
$smokeLine = "SMOKE PASS RUN20261222-01-4090 $(Sha "$B\MANIFEST.txt")"
if ($Mode -eq 'run' -and -not ((Test-Path "$B\SMOKE_PASS.txt") -and @(Get-Content "$B\SMOKE_PASS.txt" | ForEach-Object { $_.Trim() }) -ccontains $smokeLine)) { Fail 'the smoke has not passed on this pack (run_all8.ps1 -Mode smoke)' }
if ($Mode -eq 'smoke' -and $Cell -ne 'waves_D4') { Fail 'the smoke is waves_D4 only' }
CheckList "$B\MANIFEST.txt" $B
if (-not (Test-Path $T)) { Expand-Archive -LiteralPath "$B\tree_87d753d.zip" -DestinationPath $T }
CheckList "$B\tree_files.sha256" $T
if ((Sha $CK) -ne $CKSHA) { Fail 'checkpoint sha' }
if ((Sha $POOL) -ne $POOLSHA) { Fail 'pool sha' }
if (-not (Select-String -LiteralPath "$T\tasks\hazard_nav\d7_pools\MANIFEST.json" -Pattern $POOLSHA -Quiet)) { Fail 'the tree does not pin this pool' }
if ((Sha $POOL42) -ne $POOL42SHA) { Fail 'seed-42 pool sha' }
if (-not (Select-String -LiteralPath "$T\tasks\hazard_nav\d7_pools\MANIFEST.json" -Pattern $POOL42SHA -Quiet)) { Fail 'the tree does not pin the seed-42 pool' }
if ((Sha "$R\preflight.json") -ne 'e28a31768872fb99deec8357ec909ec9c4041e0c6771e52b102cedfa28611cb2') { Fail 'training preflight sha' }
if ((Sha "$R\training_record.json") -ne 'bcd402b5d5f5092c0df2adb2f0575abc58abd6a3ed7558469efd99c756adf719') { Fail 'training record sha' }
if (-not (Test-Path $PY)) { Fail "missing $PY" }

$warp = 'E:\anaconda\envs\isaaclab\Lib\site-packages\isaacsim\extscache\omni.warp.core-1.8.2+wx64'
foreach ($x in $warp, "$B\overlay_hydra134\hydra") { if (-not (Test-Path -LiteralPath $x)) { Fail "missing $x" } }
foreach ($i in 1..3) {                                                        # the cell before may still be closing
    if ($i -gt 1) { Start-Sleep 20 }
    $look = "$(& powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$B\watch_4090.ps1" -Mode free)"
    if ($LASTEXITCODE -eq 0) { break }
}
if (-not $look.StartsWith('FREE ')) { Fail "machine not free: $look" }
Write-Output "ok   $look"

$env:OMNI_KIT_ACCEPT_EULA = 'YES'; $env:PYTHONDONTWRITEBYTECODE = '1'
$env:USVBENCH_REFEREE = 'vnext'; $env:USVBENCH_SA_RULE = 'state_anchored_v4'
$env:USVBENCH_D7_POOL_DIR = "$B\pools"
$env:PYTHONPATH = "$B\overlay_hydra134;$warp"
foreach ($v in 'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS') { Set-Item "env:$v" 3 }

if ($Mode -eq 'run' -and @(Get-ChildItem $H -Directory -Filter "$($Cell)_2*").Count) { Fail "$Cell was started before (one try only)" }
$O = "$H\$($Cell)_$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))"
$name = $Cell
if ($Mode -eq 'smoke') { $name = 'smoke_waves_D4'; $O = "$H\$name" }           # does not match the one-try filter above
if (Test-Path $O) { Fail "$O exists" }
$cert = "$O\trial_c.json"
if ($Mode -eq 'smoke') { $cert = "$O\smoke.json" }
$a = @('--a11-obs-clock','on','--a11-decision-hz','10','--a11-obs-speed-norm','vessel_top','--a11-obs-yawrate-norm','fixed',
    '--a11-kext-table','wamv','--a11-training-run',$R,'--a11-trial-cross-vessel','on','--a11-trial-yaw-obs','blueboat',
    '--a11-script',"$T\scripts\eval_v6_frozen.py",
    '--task','journal:reach','--vessel','wamv','--num_envs','64','--episodes','64','--level','0',
    '--eval-seed','11002','--seed-namespace','selection','--seed-block','selection-02','--run-purpose','selection',
    '--device','cuda:0','--headless','--suite',$Suite,'--checkpoint',$CK,'--out',$cert,
    '--allow-env','USVBENCH_REFEREE','--allow-env','USVBENCH_SA_RULE')
if ($Mode -eq 'smoke') {                                                      # only the seed and its registration change
    $i = [array]::IndexOf($a, '--eval-seed')
    if (($a[$i..($i + 7)] -join ' ') -cne '--eval-seed 11002 --seed-namespace selection --seed-block selection-02 --run-purpose selection') { Fail 'the seed arguments are not where the smoke expects them' }
    $a = @($a[0..$i]) + '42' + @($a[($i + 8)..($a.Count - 1)])
    if ($a -contains '11002' -or $a -contains '--run-purpose') { Fail 'the smoke still carries the exam seed' }
}

# every refusal of the launcher (flags, training record guard, checkpoint) without starting the simulator
Set-Location $T
$ErrorActionPreference = 'Continue'
& $PY -B "$T\scripts\trial_c_precheck.py" @a
if ($LASTEXITCODE -ne 0) { Fail 'launcher pre-start check (see the message above)' }
$ErrorActionPreference = 'Stop'
if ($Mode -eq 'precheck') { Write-Output 'PRECHECK PASS'; exit 0 }

New-Item -ItemType Directory -Path $O | Out-Null
$quoted = (@('-B', "$B\cap_run.py", '0.25', "$T\scripts\a11_eval_launch.py") + $a | ForEach-Object { '"' + $_ + '"' }) -join ' '
[IO.File]::WriteAllText("$O\eval.args.txt", $quoted, (New-Object Text.UTF8Encoding $false))
"$((Get-Date).ToUniversalTime().ToString('s'))Z start $name ($Suite) $O" | Out-File "$H\trial_c_cells.log" -Append -Encoding utf8
$log = "$O\eval.out.txt"                                                      # beside it: .err.txt, .use.csv, .watch.txt
& powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$B\watch_4090.ps1" -Mode run -Py $PY -ArgsFile "$O\eval.args.txt" -Cwd $T -Log $log -LimitS ($TimeoutMin * 60)
$rc = $LASTEXITCODE
if (Test-Path "$log.watch.txt") { Get-Content "$log.watch.txt" | Where-Object { $_ -match 'peak |OVER LIMIT|TIMEOUT|FAIL' } | ForEach-Object { "$name $_" } | Out-File "$H\trial_c_cells.log" -Append -Encoding utf8 }
if ($rc -ne 0) { Fail "evaluator exit $rc (see $log.watch.txt and $log.err.txt)" }
if (-not (Select-String -LiteralPath $log -SimpleMatch 'CAP-RUN torch memory fraction 0.250' -Quiet)) { Fail 'the GPU memory cap was not set' }
if (-not (Test-Path $cert)) { Fail 'no certificate' }

if ($Mode -eq 'smoke') {                                                      # prints no outcome; also needs 300 MB left under the 8192 MB limit
    $ErrorActionPreference = 'Continue'
    $said = "$(& $PY -B "$H\smoke_check.py" --tree $T --cert $cert --watch "$log.watch.txt")"
    if ($LASTEXITCODE -ne 0 -or -not $said.StartsWith('SMOKE-CHECK PASS ')) { Fail "smoke check: $said" }
    $smokeLine, $said | Out-File "$B\SMOKE_PASS.txt" -Encoding ascii
    "$((Get-Date).ToUniversalTime().ToString('s'))Z $said" | Out-File "$H\trial_c_cells.log" -Append -Encoding utf8
    Write-Output $said
    exit 0
}

$ErrorActionPreference = 'Continue'
& $PY -B "$H\trial_c_report_cell.py" --tree $T --cond $Cell --cert $cert --classical "$B\wamv_classical_rejudge_v2.csv" --out "$O\report"
if ($LASTEXITCODE -ne 0) { Fail 'report script' }
"$((Get-Date).ToUniversalTime().ToString('s'))Z DONE $O" | Out-File "$H\trial_c_cells.log" -Append -Encoding utf8
Write-Output "DONE $O\report"
