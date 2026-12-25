# Starts one step of run_harbour_formal.py on the 4080 without a window, outside this shell's process tree (it goes on when the ssh connection ends). ASCII, no BOM.
# powershell -NoProfile -ExecutionPolicy Bypass -File C:\usvb\harbour43olddock_4080_20261225\start_harbour43old_4080.ps1 -Step check|smoke|gate|exam|judge|list|test
param([Parameter(Mandatory=$true)][ValidateSet('check','smoke','gate','exam','judge','list','test')][string]$Step)
$b=$PSScriptRoot
$line="C:\usvb\env\Scripts\python.exe -I -B $b\run_harbour_formal.py $Step"
if($Step -eq 'test'){ $line="C:\usvb\env\Scripts\python.exe -I -B $b\test_walk43old_4080.py" }
$si=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0;PriorityClass=[uint32]16384}
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line;CurrentDirectory=$b;ProcessStartupInformation=$si}
if($null -eq $r -or $r.ReturnValue -ne 0){ "NOT STARTED: $Step rv=$($r.ReturnValue)"; exit 1 }
"started $Step rv=0 pid=$($r.ProcessId)"
