# Starts one step of run_ice30.py without a window, outside this shell's process tree (it goes on when the ssh connection ends). ASCII, no BOM.
# powershell -NoProfile -ExecutionPolicy Bypass -File <home of MACHINE.json>\start_ice30.ps1 -Step prepare|test|check|smoke|exam|judge|list
param([Parameter(Mandatory=$true)][ValidateSet('prepare','test','check','smoke','exam','judge','list')][string]$Step)
$b=$PSScriptRoot
$m=[IO.File]::ReadAllText("$b\MACHINE.json") | ConvertFrom-Json
$line="$($m.python) -I -B $b\run_ice30.py $Step"
$si=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0;PriorityClass=[uint32]16384}
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line;CurrentDirectory=$b;ProcessStartupInformation=$si}
if($null -eq $r -or $r.ReturnValue -ne 0){ "NOT STARTED: $Step rv=$($r.ReturnValue)"; exit 1 }
"started $Step rv=0 pid=$($r.ProcessId)"
