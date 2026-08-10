<#
.SYNOPSIS
    CAUTREO Dispatch — comprehensive task dispatch integrating all control plane components.

.DESCRIPTION
    The main entry point for task execution. Integrates:
    1. Task routing (route.ps1)
    2. Context retrieval (context.ps1)
    3. Worker dispatch (worker.ps1)
    4. Verification (verify.ps1)
    5. Evidence compilation (evidence.ps1)
    6. Learning (learn.ps1)

    Follows the spec's task execution algorithm (section 37).

.PARAMETER Task
    Task description.

.PARAMETER TaskId
    Optional task ID. Auto-generated if not provided.

.PARAMETER Risk
    Override risk level.

.PARAMETER SkipWorker
    Skip worker dispatch (for deterministic tasks).

.EXAMPLE
    .\dispatch.ps1 -Task "Fix off-by-one in KV cache eviction"
    .\dispatch.ps1 -Task "Add /metrics endpoint" -Risk "medium"
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$Task,

    [string]$TaskId = "",

    [string]$Risk = "auto",

    [switch]$SkipWorker
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$scriptsDir = Join-Path $projectRoot "scripts\cautreo"

if ($TaskId -eq "") { $TaskId = "T" + (Get-Date -Format "yyyyMMddHHmmss") }

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host " CAUTREO Task Dispatch" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Task: $Task" -ForegroundColor White
Write-Host "ID:   $TaskId" -ForegroundColor White
Write-Host ""

# Step 1: Route
Write-Host "[1/6] Routing..." -ForegroundColor Yellow
$routeOut = & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "route.ps1") -Task $Task -Risk $Risk 2>&1
$route = $routeOut | ConvertFrom-Json
$tier = $route.tier
$type = $route.type
$riskLevel = $route.risk
$needsCodex = $route.needs_codex_review

Write-Host "  Type: $type | Risk: $riskLevel | Tier: $tier" -ForegroundColor White
if ($needsCodex) { Write-Host "  MANDATORY CODEX REVIEW" -ForegroundColor Red }

# Step 2: Check if deterministic (T0)
if ($tier -eq "T0" -or $SkipWorker) {
    Write-Host ""
    Write-Host "[2/6] Deterministic task — running verify..." -ForegroundColor Green
    $verifyOut = & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "verify.ps1") -Profile standard 2>&1
    $verify = ($verifyOut | Where-Object { $_ -match '^\{' }) | ConvertFrom-Json

    Write-Host "  Build: $($verify.build) | Tests: $($verify.tests_passed) passed, $($verify.tests_failed) failed" -ForegroundColor White

    # Record outcome
    & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "learn.ps1") -TaskId $TaskId -TaskClass $type -Tier "T0" -Status $(if ($verify.tests_failed -eq 0) { "PASS" } else { "FAIL" }) -LatencySeconds 0 2>&1 | Out-Null

    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host " DETERMINISTIC COMPLETE" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    return
}

# Step 3: Retrieve context (L1 — symbols)
Write-Host ""
Write-Host "[2/6] Retrieving context (L1)..." -ForegroundColor Yellow
$ctxOut = & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "context.ps1") -Level 1 -Query $Task 2>&1
$contextText = ($ctxOut | Select-Object -First 15) -join "`n"
Write-Host "  Context: $($contextText.Length) chars retrieved" -ForegroundColor Gray

# Step 4: Dispatch to worker
Write-Host ""
Write-Host "[3/6] Dispatching to worker (tier $tier)..." -ForegroundColor Yellow

$model = switch -Regex ($tier) {
    "^T1$" { "vivy:unitary" }
    "^T2$" { "gemma4:e4b" }
    "^T3$" { "gemma4:e4b" }  # Use strongest local for T3
    default { "" }
}

if ($model -ne "" -and !$needsCodex) {
    $workerOut = & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "worker.ps1") -TaskId $TaskId -Objective $Task -Model $model -Context $contextText 2>&1
    $workerResult = ($workerOut | Where-Object { $_ -match '^\{' }) | ConvertFrom-Json

    if ($workerResult) {
        Write-Host "  Status: $($workerResult.status) | Model: $model" -ForegroundColor White
        if ($workerResult.latency_seconds) {
            Write-Host "  Latency: $($workerResult.latency_seconds)s" -ForegroundColor Gray
        }
    }
} else {
    Write-Host "  Codex required — no worker dispatched" -ForegroundColor Red
    $workerResult = @{ status = "ESCALATED"; needs_escalation = $true }
}

# Step 5: Verify
Write-Host ""
Write-Host "[4/6] Verifying..." -ForegroundColor Yellow
$verifyOut = & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "verify.ps1") -Profile quick 2>&1
$verify = ($verifyOut | Where-Object { $_ -match '^\{' }) | ConvertFrom-Json
Write-Host "  Build: $($verify.build)" -ForegroundColor White

# Step 6: Compile evidence
Write-Host ""
Write-Host "[5/6] Compiling evidence..." -ForegroundColor Yellow
$verifyJson = @{ build = $verify.build; tests_passed = 0; tests_failed = 0 } | ConvertTo-Json -Compress
$evidenceOut = & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "evidence.ps1") -TaskId $TaskId -VerifyResult $verifyJson -Tier $tier 2>&1
$evidence = ($evidenceOut | Where-Object { $_ -match '^\{' }) | ConvertFrom-Json
Write-Host "  Status: $($evidence.status) | Risk: $($evidence.risk)" -ForegroundColor White

# Step 7: Record learning
Write-Host ""
Write-Host "[6/6] Recording outcome..." -ForegroundColor Yellow
$status = if ($evidence.status -eq "PASS") { "PASS" } else { "FAIL" }
$latency = if ($workerResult.latency_seconds) { $workerResult.latency_seconds } else { 0 }
& powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "learn.ps1") -TaskId $TaskId -TaskClass $type -Tier $tier -Model $model -Status $status -CodexEscalation $needsCodex -LatencySeconds $latency 2>&1 | Out-Null

# Final summary
Write-Host ""
Write-Host "========================================" -ForegroundColor $(if ($status -eq "PASS") { "Green" } else { "Yellow" })
Write-Host " DISPATCH COMPLETE" -ForegroundColor $(if ($status -eq "PASS") { "Green" } else { "Yellow" })
Write-Host "========================================" -ForegroundColor $(if ($status -eq "PASS") { "Green" } else { "Yellow" })
Write-Host "Task:    $TaskId" -ForegroundColor White
Write-Host "Tier:    $tier ($model)" -ForegroundColor White
Write-Host "Status:  $status" -ForegroundColor White
Write-Host "Escalate: $($evidence.needs_escalation)" -ForegroundColor White
