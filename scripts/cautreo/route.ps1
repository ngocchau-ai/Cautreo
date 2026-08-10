<#
.SYNOPSIS
    CAUTREO Task Router — classifies tasks and assigns worker tier.

.DESCRIPTION
    Reads task description, classifies complexity/risk/domain,
    outputs recommended tier (T0-T6) with rationale.

.PARAMETER Task
    Task description string.

.PARAMETER Risk
    Override risk level: low, medium, high, critical.

.EXAMPLE
    .\route.ps1 -Task "Fix off-by-one in KV cache eviction"
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$Task,

    [ValidateSet("low","medium","high","critical")]
    [string]$Risk = "auto"
)

$taskLower = $Task.ToLower()

# Auto-detect risk if not overridden
if ($Risk -eq "auto") {
    $criticalKeywords = @("auth", "crypto", "security", "password", "migration", "deploy", "production", "inject", "overflow", "socket input")
    $highKeywords = @("concurrent", "parallel", "distributed", "public api", "breaking change", "memory leak", "64-bit", "seek", "simd", "intrinsic")
    $mediumKeywords = @("refactor", "multi-module", "architecture", "performance", "validate", "new backend", "speculative")

    if ($criticalKeywords | Where-Object { $taskLower -match $_ }) {
        $Risk = "critical"
    } elseif ($highKeywords | Where-Object { $taskLower -match $_ }) {
        $Risk = "high"
    } elseif ($mediumKeywords | Where-Object { $taskLower -match $_ }) {
        $Risk = "medium"
    } else {
        $Risk = "low"
    }
}

# Classify task type
$type = "unknown"
if ($taskLower -match "format|lint|whitespace|indent") { $type = "formatting" }
elseif ($taskLower -match "boilerplate|scaffold|template|generate") { $type = "boilerplate" }
elseif ($taskLower -match "test|assert|spec") { $type = "testing" }
elseif ($taskLower -match "security|validate|inject|overflow|socket input") { $type = "security" }
elseif ($taskLower -match "bug|fix|error|crash|fail|broken") { $type = "bugfix" }
elseif ($taskLower -match "feature|add|implement|new") { $type = "feature" }
elseif ($taskLower -match "refactor|restructure|rename|move") { $type = "refactor" }
elseif ($taskLower -match "doc|readme|comment") { $type = "documentation" }
elseif ($taskLower -match "perf|optim|speed|latency|throughput") { $type = "performance" }

# Route to tier
$tier = "T3"  # default
$rationale = ""

switch ($type) {
    "formatting"    { $tier = "T0"; $rationale = "Deterministic tool work" }
    "boilerplate"   { $tier = "T0"; $rationale = "Template/generation, deterministic" }
    "documentation" { $tier = "T0"; $rationale = "Documentation, low risk" }
    "testing"       {
        if ($Risk -eq "low") { $tier = "T1"; $rationale = "Simple test, local model sufficient" }
        else { $tier = "T2"; $rationale = "Test with moderate complexity" }
    }
    "bugfix"        {
        if ($Risk -eq "low") { $tier = "T1"; $rationale = "Simple isolated bug" }
        elseif ($Risk -eq "medium") { $tier = "T2"; $rationale = "Moderate bug, local model" }
        else { $tier = "T4"; $rationale = "Complex/risky bug, needs Codex reasoning" }
    }
    "security"      {
        $tier = "T5"; $rationale = "Security-sensitive work, mandatory Codex review"
    }
    "feature"       {
        if ($Risk -eq "low") { $tier = "T2"; $rationale = "Simple feature, local model" }
        elseif ($Risk -eq "medium") { $tier = "T3"; $rationale = "Moderate feature" }
        else { $tier = "T4"; $rationale = "Complex feature, needs architecture reasoning" }
    }
    "refactor"      {
        if ($Risk -eq "low") { $tier = "T2"; $rationale = "Simple refactor" }
        else { $tier = "T3"; $rationale = "Multi-module refactor" }
    }
    "performance"   {
        if ($Risk -eq "low") { $tier = "T2"; $rationale = "Simple optimization" }
        else { $tier = "T3"; $rationale = "Performance work with risk" }
    }
    default         { $tier = "T3"; $rationale = "Unclassified, moderate tier default" }
}

# Risk overrides
if ($Risk -eq "critical") {
    if ([int]$tier[1] -lt [int]"T4"[1]) {
        $tier = "T5"
        $rationale += " (risk escalated to critical)"
    }
}

# Mandatory Codex review domains
$mandatoryCodex = @("auth", "crypto", "security", "migration", "deploy", "concurrency", "public api")
$needsCodexReview = $false
foreach ($kw in $mandatoryCodex) {
    if ($taskLower -match $kw) { $needsCodexReview = $true; break }
}

$result = @{
    task = $Task
    type = $type
    risk = $Risk
    tier = $tier
    rationale = $rationale
    needs_codex_review = $needsCodexReview
} | ConvertTo-Json -Depth 3

Write-Output $result
