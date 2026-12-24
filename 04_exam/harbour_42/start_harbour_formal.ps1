# Starts one step of run_harbour_formal.py without a window, outside this shell's process tree. ASCII, no BOM.
# powershell -NoProfile -ExecutionPolicy Bypass -File start_harbour_formal.ps1 -Step check|smoke|gate|rejudge|exam|judge -Chain 43|42
param([Parameter(Mandatory=$true)][ValidateSet('check','smoke','gate','rejudge','exam','judge')][string]$Step,[Parameter(Mandatory=$true)][ValidateSet('43','42')][string]$Chain)
$b=$PSScriptRoot
$line="E:\anaconda\envs\isaaclab\python.exe -I -B $b\run_harbour_formal.py $Step --chain $Chain"
$si=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line;CurrentDirectory=$b;ProcessStartupInformation=$si}
if($null -eq $r -or $r.ReturnValue -ne 0){ "NOT STARTED: $Step rv=$($r.ReturnValue)"; exit 1 }
"started $Step $Chain rv=0 pid=$($r.ProcessId)"
