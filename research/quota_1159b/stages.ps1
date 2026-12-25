$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$runner=Get-Process -Id $PID
$runner.PriorityClass='BelowNormal'
$runner.ProcessorAffinity=[IntPtr]32
foreach($step in $args){
 if(@(Get-ChildItem evidence -Filter 'failed-*.json' | Where-Object {(Get-Content $_.FullName -Raw | ConvertFrom-Json).error -eq 'CONTROL_LIMIT'}).Count -ge 3){throw 'timing stop'}
 if((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 1572864){throw 'low memory'}
 if($step -match '^(fit|read)([012345])$'){$stageArgs=@('stage.py',$Matches[1],$Matches[2])}else{$stageArgs=@('stage.py',$step)}
 & 'D:\SPORA\.venv\Scripts\python.exe' -I -B -S -X utf8 -u @stageArgs
 if($LASTEXITCODE -ne 0){throw "failed $step"}
}
