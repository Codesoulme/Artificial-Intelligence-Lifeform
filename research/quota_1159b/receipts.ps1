param([string[]]$IncludeFailures=@())
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$runner=Get-Process -Id $PID
$runner.PriorityClass='BelowNormal'
$runner.ProcessorAffinity=[IntPtr]32
function Confirm-ExperimentFiles([string]$base,[object]$map){
  foreach($item in $map.GetEnumerator()){
    $file=Join-Path $base $item.Key
    if((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $item.Value){throw "changed $file"}
  }
}
$all=Get-ChildItem evidence -Filter '*.receipt'
$records=foreach($file in $all){
  $r=Get-Content $file.FullName -Raw | ConvertFrom-Json -AsHashtable
  if($r.error -or $r.mask -ne 32 -or $r.gap_ms -ge 100 -or $r.peak -ge 402653184 -or $r.wall -ge 180){throw $file.Name}
  Confirm-ExperimentFiles evidence $r.outputs
  Confirm-ExperimentFiles '../..' $r.code
  [pscustomobject]$r
}
Confirm-ExperimentFiles . (Get-Content evidence/lock.json -Raw | ConvertFrom-Json -AsHashtable)
$failed=foreach($folder in @('.')+$IncludeFailures){Get-ChildItem "$folder/evidence" -Filter 'failed-*.json' | ForEach-Object {Get-Content $_.FullName -Raw | ConvertFrom-Json}}
$records | Select-Object phase,wall,cpu,gap_ms,peak,guards | Format-Table
foreach($set in @(@{name='success';rows=@($records)},@{name='all';rows=(@($records)+@($failed))})){
  $r=$set.rows
  Write-Output "$($set.name) count=$($r.Count) wall=$(($r | Measure-Object wall -Sum).Sum) cpu=$(($r | Measure-Object cpu -Sum).Sum) gap=$(($r | Measure-Object gap_ms -Maximum).Maximum) peak=$(($r | Measure-Object peak -Maximum).Maximum)"
}
Write-Output "bytes=$((Get-ChildItem evidence -File | Measure-Object Length -Sum).Sum)"
