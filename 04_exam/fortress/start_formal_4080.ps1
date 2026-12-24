# Starts one step on the 4080 without a window, outside this shell's process tree (it goes on when the ssh connection ends). ASCII, no BOM.
# powershell -NoProfile -ExecutionPolicy Bypass -File C:\usvb\fortress_formal46_20261224\start_formal_4080.ps1 -Step test|check|smoke|gate|exam|judge|list
param([Parameter(Mandatory=$true)][ValidateSet('test','check','smoke','gate','exam','judge','list')][string]$Step)
$b=$PSScriptRoot
$busy=@(Get-CimInstance Win32_Process -Filter "name='python.exe'" | ? { $_.CommandLine -match 'run_fortress_formal\.py|formal_run\.py|test_formal\.py' })
if($busy.Count){ "REFUSED: this pack is running already, pid $($busy[0].ProcessId)"; exit 2 }
$line="C:\usvb\env\Scripts\python.exe -I -B $b\run_fortress_formal.py $Step"
if($Step -eq 'test'){ $line="C:\usvb\env\Scripts\python.exe -I -B $b\cpu_tests\test_formal.py" }
$si=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0;PriorityClass=[uint32]16384}
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line;CurrentDirectory=$b;ProcessStartupInformation=$si}
if($null -eq $r -or $r.ReturnValue -ne 0){ "NOT STARTED: $Step rv=$($r.ReturnValue)"; exit 1 }
"started $Step rv=0 pid=$($r.ProcessId)"
