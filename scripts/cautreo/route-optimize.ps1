<#
.SYNOPSIS
    CAUTREO Routing Optimizer — adjusts tier selection based on outcome history.

.DESCRIPTION
    Reads outcomes.jsonl and computes pass rates per (task_class, tier, model).
    Outputs routing recommendations to improve tier selection.
    Run periodically to update routing decisions.

.EXAMPLE
    .\route-optimize.ps1
#>

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$outcomesFile = Join-Path $projectRoot ".cautreo\state\outcomes.jsonl"
$recommendationsFile = Join-Path $projectRoot ".cautreo\state\routing-recommendations.json"

if (!(Test-Path $outcomesFile)) {
    Write-Host "[route-optimize] No outcomes data yet. Run tasks first." -ForegroundColor Yellow
    return
}

$lines = Get-Content $outcomesFile
if ($lines.Count -lt 3) {
    Write-Host "[route-optimize] Need at least 3 outcomes. Currently: $($lines.Count)" -ForegroundColor Yellow
    return
}

$outcomes = $lines | ForEach-Object { $_ | ConvertFrom-Json }

# Compute pass rates by (class, tier)
$stats = @{}
foreach ($o in $outcomes) {
    $key = "$($o.task_class)|$($o.tier)"
    if (!$stats.ContainsKey($key)) {
        $stats[$key] = @{ class = $o.task_class; tier = $o.tier; total = 0; passed = 0; latencies = @() }
    }
    $stats[$key].total++
    if ($o.status -eq "PASS") { $stats[$key].passed++ }
    $stats[$key].latencies += $o.latency_seconds
}

# Generate recommendations
$recommendations = @()
foreach ($key in $stats.Keys) {
    $s = $stats[$key]
    $passRate = if ($s.total -gt 0) { $s.passed / $s.total } else { 0 }
    $avgLatency = if ($s.latencies.Count -gt 0) {
        ($s.latencies | Measure-Object -Average).Average
    } else { 0 }

    $rec = @{
        task_class = $s.class
        current_tier = $s.tier
        pass_rate = [math]::Round($passRate, 3)
        avg_latency = [math]::Round($avgLatency, 2)
        sample_size = $s.total
        recommendation = "keep"
    }

    # Recommend downgrade if pass rate is high and tier is expensive
    if ($passRate -ge 0.9 -and $s.tier -match "T[3-6]") {
        $rec.recommendation = "consider_downgrade"
        $rec.note = "High pass rate at expensive tier — try lower tier"
    }

    # Recommend upgrade if pass rate is low
    if ($passRate -lt 0.5 -and $s.total -ge 2) {
        $rec.recommendation = "consider_upgrade"
        $rec.note = "Low pass rate — escalate to higher tier"
    }

    $recommendations += $rec
}

# Output
$output = @{
    generated = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
    total_outcomes = $outcomes.Count
    recommendations = $recommendations
}

$output | ConvertTo-Json -Depth 3 | Set-Content $recommendationsFile -Encoding UTF8

Write-Host "=== Routing Recommendations ===" -ForegroundColor Cyan
foreach ($rec in $recommendations) {
    $color = switch ($rec.recommendation) {
        "keep" { "Gray" }
        "consider_downgrade" { "Green" }
        "consider_upgrade" { "Yellow" }
        default { "White" }
    }
    Write-Host "  $($rec.task_class) @ $($rec.current_tier): $($rec.pass_rate * 100)% pass ($($rec.sample_size) samples) -> $($rec.recommendation)" -ForegroundColor $color
}
