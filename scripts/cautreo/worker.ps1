<#
.SYNOPSIS
    CAUTREO Worker Adapter — dispatches coding tasks to Ollama models.

.DESCRIPTION
    Sends a bounded task packet to an Ollama model and returns a structured result.
    Implements the worker contract from spec section 14-15.

.PARAMETER TaskId
    Task identifier.

.PARAMETER Objective
    Task description / objective.

.PARAMETER Model
    Ollama model to use. Default: gemma4:e4b

.PARAMETER MaxTokens
    Maximum tokens to generate. Default: 2048

.PARAMETER Context
    Bounded context to inject (symbol outlines, function bodies).

.PARAMETER AcceptanceCriteria
    List of acceptance criteria for the task.

.EXAMPLE
    .\worker.ps1 -TaskId "B002" -Objective "Fix off-by-one in KV cache eviction" -Model "gemma4:e4b"
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$TaskId,

    [Parameter(Mandatory=$true)]
    [string]$Objective,

    [string]$Model = "gemma4:e4b",

    [int]$MaxTokens = 2048,

    [string]$Context = "",

    [string[]]$AcceptanceCriteria = @(),

    [string[]]$AllowedFiles = @()
)

$endpoint = "http://localhost:11434/api/generate"

# Determine tier from model
$tier = "T2"
if ($Model -match "unitary|1beta") { $tier = "T1" }
if ($Model -match "gemma4|latest") { $tier = "T2" }

# Build system prompt with bounded context
$systemParts = @(
    "You are a C11 systems programmer working on the CAUTREO inference engine.",
    "Task ID: $TaskId",
    "Objective: $Objective",
    ""
)

if ($AcceptanceCriteria.Count -gt 0) {
    $systemParts += "Acceptance criteria:"
    foreach ($ac in $AcceptanceCriteria) { $systemParts += "  - $ac" }
    $systemParts += ""
}

if ($AllowedFiles.Count -gt 0) {
    $systemParts += "Allowed files:"
    foreach ($f in $AllowedFiles) { $systemParts += "  - $f" }
    $systemParts += ""
}

if ($Context -ne "") {
    $systemParts += "Context:"
    $systemParts += $Context
    $systemParts += ""
}

$systemParts += @(
    "Respond with ONLY a JSON object matching the worker-result-v1 protocol.",
    "Include: status (PASS/FAIL), changed files, semantic_changes, verification summary.",
    "Do NOT include explanations outside the JSON."
)

$systemPrompt = $systemParts -join "`n"

$body = @{
    model = $Model
    prompt = $Objective
    system = $systemPrompt
    stream = $false
    options = @{
        num_predict = $MaxTokens
        temperature = 0.1
    }
} | ConvertTo-Json -Depth 3

Write-Host "[worker:$TaskId] Dispatching to $Model..." -ForegroundColor Cyan
$startTime = Get-Date

try {
    $response = Invoke-RestMethod -Uri $endpoint -Method Post -Body $body -ContentType "application/json" -TimeoutSec 120
    $endTime = Get-Date
    $elapsed = ($endTime - $startTime).TotalSeconds

    $output = $response.response
    $evalCount = $response.eval_count
    $evalDuration = if ($response.eval_duration -gt 0) { $response.eval_duration / 1e9 } else { 0 }
    $tps = if ($evalDuration -gt 0) { [math]::Round($evalCount / $evalDuration, 1) } else { 0 }

    Write-Host "[worker:$TaskId] Completed in $([math]::Round($elapsed,1))s ($tps tok/s)" -ForegroundColor Green

    # Try to parse structured result
    $result = $null
    try {
        # Extract JSON from response (model may wrap in markdown code blocks)
        $jsonMatch = [regex]::Match($output, '```(?:json)?\s*(\{[\s\S]*?\})\s*```')
        if (!$jsonMatch.Success) {
            $jsonMatch = [regex]::Match($output, '(\{[^{}]*\})')
        }
        if ($jsonMatch.Success) {
            $parsed = $jsonMatch.Groups[1].Value | ConvertFrom-Json
            if ($parsed -is [PSCustomObject]) {
                $result = $parsed
            }
        }
    } catch {}

    if ($result) {
        $result | Add-Member -NotePropertyName "task_id" -NotePropertyValue $TaskId -Force -ErrorAction SilentlyContinue
        $result | Add-Member -NotePropertyName "tier" -NotePropertyValue $tier -Force -ErrorAction SilentlyContinue
        $result | Add-Member -NotePropertyName "model" -NotePropertyValue $Model -Force -ErrorAction SilentlyContinue
        $result | Add-Member -NotePropertyName "latency_seconds" -NotePropertyValue ([math]::Round($elapsed, 2)) -Force -ErrorAction SilentlyContinue
        $result | Add-Member -NotePropertyName "tokens_per_second" -NotePropertyValue $tps -Force -ErrorAction SilentlyContinue
        $result | ConvertTo-Json -Depth 4
    } else {
        # Return raw output as fallback
        $truncated = if ($output.Length -gt 500) { $output.Substring(0, 500) } else { $output }
        @{
            task_id = $TaskId
            status = "UNKNOWN"
            raw_output = $truncated
            model = $Model
            latency_seconds = [math]::Round($elapsed, 2)
            tokens_per_second = $tps
            needs_escalation = $true
        } | ConvertTo-Json -Depth 3
    }
} catch {
    $endTime = Get-Date
    $elapsed = ($endTime - $startTime).TotalSeconds
    Write-Host "[worker:$TaskId] ERROR: $($_.Exception.Message)" -ForegroundColor Red
    @{
        task_id = $TaskId
        status = "ERROR"
        error = $_.Exception.Message
        model = $Model
        latency_seconds = [math]::Round($elapsed, 2)
        needs_escalation = $true
    } | ConvertTo-Json -Depth 3
}
