$ErrorActionPreference='Stop';Set-Location $PSScriptRoot
$phases=@('prepare','fit0','fit1','fit2','read0','read1','read2','score','audit')
foreach($n in 1..3){try{& ./ready.ps1;break}catch{if($_.Exception.Message -ne 'host busy' -or $n -eq 3){throw};Write-Output "busy $n"}}
try{foreach($p in $phases){if(!(Test-Path -LiteralPath "evidence/$p.receipt")){& ./stages.ps1 $p}}; & ./receipts.ps1;Get-Content evidence/audit.json -Encoding utf8}finally{Get-ChildItem evidence -Filter 'failed*.json' | ForEach-Object {Get-Content $_.FullName}}
