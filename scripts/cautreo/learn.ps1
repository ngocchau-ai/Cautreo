<#
.SYNOPSIS
    CAUTREO Learning Loop — records task outcomes for routing optimization.

.DESCRIPTION
    After each completed task, records: task class, selected route, context volume,
    worker/model used, success/failure, Codex escalation, usage, rework.
    Used by routing optimizer to improve tier selection over time.

.PARAMETER TaskId
    Task identifier.

.PARAMETER TaskClass
    Task class (bugfix, feature, test, refactor, etc.)

.PARAMETER Tier
    Worker tier used.

.PARAMETER Model
    Model used (if any).

.PARAMETER Status
    Outcome: PASS or FAIL.

.PARAMETER CodexEscalation
    Whether Codex was needed.

.PARAMETER LatencySeconds
    Task completion time.

.PARAMETER ReworkRequired
    Whether rework was needed.

.EXAMPLE
    .\learn.ps1 -TaskId "B002" -TaskClass "bugfix" -Tier "T1" -Model "gemma4:e4b" -Status "PASS"
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$TaskId,

    [Parameter(Mandatory=$true)]
    [string]$TaskClass,

    [Parameter(Mandatory=$true)]
    [string]$Tier,

    [string]$Model = "",

    [ValidateSet("PASS","FAIL")]
    [string]$Status = "PASS",

    [bool]$CodexEscalation = $false,

    [double]$LatencySeconds = 0,

    [bool]$ReworkRequired = $false
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$outcomesFile = Join-Path $projectRoot ".cautreo\state\outcomes.jsonl"

$entry = @{
    task_id = $TaskId
    task_class = $TaskClass
    tier = $Tier
    model = $Model
    status = $Status
    codex_escalation = $CodexEscalation
    latency_seconds = $LatencySeconds
    rework_required = $ReworkRequired
    timestamp = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
}

$entry | ConvertTo-Json -Compress | Add-Content $outcomesFile -Encoding UTF8

Write-Host "[learn] Recorded: $TaskId ($TaskClass) -> $Tier/$Model = $Status" -ForegroundColor Green

# Show routing statistics if enough data
$lines = Get-Content $outcomesFile -ErrorAction SilentlyContinue
if ($lines.Count -ge 5) {
    $outcomes = $lines | ForEach-Object { $_ | ConvertFrom-Json }
    $byTier = $outcomes | Group-Object -Property tier
    Write-Host ""
    Write-Host "=== Routing Statistics ($($outcomes.Count) tasks) ===" -ForegroundColor Cyan
    foreach ($g in $byTier) {
        $passCount = ($g.Group | Where-Object { $_.status -eq "PASS" }).Count
        $passRate = [math]::Round($passCount / $g.Count * 100, 1)
        $avgLatency = [math]::Round(($g.Group | Measure-Object -Property latency_seconds -Average).Average, 2)
        Write-Host "  $($g.Name): $($g.Count) tasks, $passRate% pass, avg ${avgLatency}s" -ForegroundColor White
    }
}
