<#
Adaptive Alpha V10 read-only Windows monitor task.
No changes unless -Install or -Remove explicitly invoked.
No vendor downloads, dataset promotion, snapshots, trading or cloud actions.
#>
[CmdletBinding(DefaultParameterSetName='Help')]
param(
  [Parameter(ParameterSetName='Install')][switch]$Install,
  [Parameter(ParameterSetName='Remove')][switch]$Remove,
  [Parameter(ParameterSetName='RunOnce')][switch]$RunOnce,
  [Parameter(ParameterSetName='Status')][switch]$Status,
  [string]$TaskName='AdaptiveAlpha-V10-ReadOnly-Monitor',
  [ValidateRange(1,24)][int]$EveryHours=6
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $MyInvocation.MyCommand.Path
$monitor=Join-Path $root 'v10_refresh_monitor.py'
$parent=Join-Path $root 'forward_history_provisional'
$master=Join-Path $root 'data\master_110.csv'
$reports=Join-Path $root 'v10_monitoring_logs'

function Show-RecentReport {
  $latest=Get-ChildItem -Path $reports -Filter 'v10_monitor_*.json' -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
  if ($latest) {
    $obj=Get-Content $latest.FullName -Raw | ConvertFrom-Json
    Write-Host "Latest report: $($latest.FullName)"
    Write-Host "Latest monitor status: $($obj.status)"
  } else { Write-Host 'No monitor report yet' }
}
if ($Status) {
  $task=Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  if ($task) {
    $task | Select-Object TaskName,State | Format-List
    Get-ScheduledTaskInfo -TaskName $TaskName |
      Select-Object LastRunTime,NextRunTime,LastTaskResult | Format-List
  } else { Write-Host "Task not installed: $TaskName" }
  Show-RecentReport
  exit 0
}
if ($Remove) {
  $task=Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  if (-not $task) { Write-Host "Already absent: $TaskName"; exit 0 }
  Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
  Write-Host "Unregistered $TaskName. Reports were not deleted."
  exit 0
}
if (-not (Test-Path $monitor)) { throw "Missing monitor: $monitor" }
if (-not (Test-Path $parent)) { throw "Missing dataset: $parent" }
if (-not (Test-Path $master)) { throw "Missing master: $master" }
$python=(Get-Command python.exe -ErrorAction Stop).Source
if ($RunOnce) {
  & $python $monitor --parent $parent --master $master --report-dir $reports
  $result=$LASTEXITCODE
  Show-RecentReport
  Write-Host "Exit code: $result (0 no new session, 3 review due, 2 error)"
  exit $result
}
if ($Install) {
  if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    throw "Task $TaskName already exists; use -Status or remove explicitly"
  }
  $trigger=New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Hours $EveryHours)
  $quote=[char]34
  $arguments="-u $quote$monitor$quote --parent $quote$parent$quote --master $quote$master$quote --report-dir $quote$reports$quote"
  $action=New-ScheduledTaskAction -Execute $python -Argument $arguments -WorkingDirectory $root
  $settings=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
  Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Description 'Read-only NYSE and dataset integrity monitor' | Out-Null
  Write-Host "Installed read-only task: $TaskName (every $EveryHours hours)"
  Write-Host 'No email/push notification configured. Inspect reports or use -Status.'
  exit 0
}
Write-Host 'Read-only NYSE monitoring: no task installed.'
Write-Host 'Available switches: -RunOnce, -Install, -Status, -Remove'
Write-Host "Python executable: $python"
Write-Host "Project folder: $root"
