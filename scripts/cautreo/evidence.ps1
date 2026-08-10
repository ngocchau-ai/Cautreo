<#
.SYNOPSIS
    CAUTREO Evidence Packet Compiler — compiles verification evidence into structured output.

.DESCRIPTION
    Takes verification result and optional diff info,
    produces a compact evidence packet for escalation/review.
    Does NOT use any model — deterministic compilation only.

.PARAMETER TaskId
    Task identifier.

.PARAMETER VerifyResult
    JSON string from verify.ps1 output.

.PARAMETER Tier
    Worker tier that produced the result.

.EXAMPLE
    .\evidence.ps1 -TaskId "AUTH-014" -VerifyResult $verifyJson -Tier T2
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$TaskId,

    [Parameter(Mandatory=$true)]
    [string]$VerifyResult,

    [string]$Tier = "unknown"
)

$verify = $VerifyResult | ConvertFrom-Json

# Get git diff summary
$diffSummary = ""
try {
    $diffOut = & git diff --stat HEAD 2>&1
    if ($LASTEXITCODE -eq 0) {
        $diffSummary = ($diffOut | Select-Object -Last 5) -join "`n"
    }
} catch {}

# Determine status
$status = "UNKNOWN"
$needsEscalation = $false
$risk = "LOW"

if ($verify.build -eq "FAIL") {
    $status = "FAIL"
    $needsEscalation = $true
    $risk = "HIGH"
} elseif ($verify.tests_failed -gt 0) {
    $status = "FAIL"
    $needsEscalation = $true
    $risk = "MEDIUM"
} elseif ($verify.tests_passed -gt 0) {
    $status = "PASS"
    $risk = "LOW"
}

# Get changed files
$changedFiles = @()
try {
    $statusOut = & git status --porcelain 2>&1
    if ($LASTEXITCODE -eq 0) {
        $changedFiles = $statusOut | ForEach-Object {
            if ($_ -match '^\s*M\s+(.+)$') { $Matches[1] }
        } | Where-Object { $_ }
    }
} catch {}

# Compile packet
$packet = @{
    protocol = "worker-result-v1"
    task_id = $TaskId
    status = $status
    tier = $Tier
    changed = $changedFiles
    verification = @{
        build = $verify.build
        tests_passed = $verify.tests_passed
        tests_failed = $verify.tests_failed
    }
    risk = $risk
    confidence = if ($status -eq "PASS") { 0.9 } else { 0.3 }
    needs_escalation = $needsEscalation
    diff_summary = $diffSummary
    timestamp = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
}

$packet | ConvertTo-Json -Depth 4
