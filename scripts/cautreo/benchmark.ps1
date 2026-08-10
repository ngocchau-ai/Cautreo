<#
.SYNOPSIS
    CAUTREO Benchmark Runner — runs baseline/optimized benchmark task sets.

.DESCRIPTION
    Executes a set of representative tasks and records usage metrics.
    Generates structured JSONL output for comparison.

.PARAMETER Phase
    Benchmark phase: baseline or optimized.

.PARAMETER OutputDir
    Output directory for results. Default: .cautreo/benchmarks/

.EXAMPLE
    .\benchmark.ps1 -Phase baseline
    .\benchmark.ps1 -Phase optimized
#>
param(
    [ValidateSet("baseline","optimized")]
    [string]$Phase = "baseline",

    [string]$OutputDir = ""
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ($OutputDir -eq "") { $OutputDir = Join-Path $projectRoot ".cautreo\benchmarks" }

$outputFile = Join-Path $OutputDir "$Phase.jsonl"

# Define benchmark task set
$tasks = @(
    @{id="B001"; class="navigation"; desc="Find the function that handles GGUF tensor loading"},
    @{id="B002"; class="bugfix"; desc="Fix off-by-one error in KV cache eviction"},
    @{id="B003"; class="test"; desc="Add unit test for null input to engine_create"},
    @{id="B004"; class="refactor"; desc="Extract common validation from contracts module"},
    @{id="B005"; class="feature"; desc="Add a /metrics endpoint to the HTTP server"},
    @{id="B006"; class="bugfix"; desc="Handle 64-bit file seek on split GGUF parts"},
    @{id="B007"; class="multi-file"; desc="Add new architecture backend for Kimi K3"},
    @{id="B008"; class="test"; desc="Write integration test for agent multi-turn with memory"},
    @{id="B009"; class="security"; desc="Validate all socket inputs in server handler"},
    @{id="B010"; class="feature"; desc="Implement speculative decoding draft model selection"}
)

Write-Host "=== CAUTREO Benchmark ($Phase) ===" -ForegroundColor Cyan
Write-Host "Tasks: $($tasks.Count)" -ForegroundColor White
Write-Host "Output: $outputFile" -ForegroundColor White
Write-Host ""

$results = @()

foreach ($task in $tasks) {
    $startMem = [GC]::GetTotalMemory($false)
    $startTime = Get-Date

    Write-Host "[$($task.id)] $($task.class): $($task.desc)" -ForegroundColor Yellow

    # Simulate routing
    $routeOut = & powershell -File (Join-Path $projectRoot "scripts\cautreo\route.ps1") -Task $task.desc 2>&1

    $endTime = Get-Date
    $elapsed = ($endTime - $startTime).TotalSeconds

    $route = $routeOut | ConvertFrom-Json -ErrorAction SilentlyContinue
    $tier = if ($route) { $route.tier } else { "T3" }
    $needsCodex = if ($route) { $route.needs_codex_review } else { $false }

    $result = @{
        task_id = $task.id
        class = $task.class
        description = $task.desc
        tier = $tier
        needs_codex_review = $needsCodex
        wall_clock_seconds = [math]::Round($elapsed, 2)
        phase = $Phase
        timestamp = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
    }

    $results += $result
    $result | ConvertTo-Json -Compress | Add-Content $outputFile -Encoding UTF8

    Write-Host "  -> tier=$tier codex_review=$needsCodex elapsed=$([math]::Round($elapsed,2))s" -ForegroundColor Gray
}

# Summary
$codexTasks = 0; $deterministic = 0; $local = 0; $external = 0
foreach ($r in $results) {
    switch -Regex ($r.tier) {
        "^T0$"  { $deterministic++ }
        "^T[12]$" { $local++ }
        "^T3$"  { $external++ }
        "^T[456]$" { $codexTasks++ }
    }
}

Write-Host ""
Write-Host "=== Benchmark Summary ===" -ForegroundColor Cyan
Write-Host "Total tasks: $($results.Count)" -ForegroundColor White
Write-Host "Deterministic (T0): $deterministic" -ForegroundColor Green
Write-Host "Local model (T1-T2): $local" -ForegroundColor Green
Write-Host "External model (T3): $external" -ForegroundColor Yellow
Write-Host "Codex required (T4-T6): $codexTasks" -ForegroundColor Red
Write-Host "Codex avoidance rate: $([math]::Round(($results.Count - $codexTasks) / $results.Count * 100, 1))%" -ForegroundColor $(if ($codexTasks -le 3) { "Green" } else { "Yellow" })
