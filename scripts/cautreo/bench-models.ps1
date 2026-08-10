<#
.SYNOPSIS
    CAUTREO Model Benchmark — tests Ollama models on CAUTREO-specific coding tasks.

.DESCRIPTION
    Runs a set of representative coding tasks against each available Ollama model
    and records pass rate, latency, and quality metrics.

.EXAMPLE
    .\bench-models.ps1
    .\bench-models.ps1 -Models @("gemma4:e4b")
#>
param(
    [string[]]$Models = @("gemma4:e4b", "vivy:unitary", "vivy:latest", "vivy-gemma:1beta"),
    [string]$OutputFile = ""
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ($OutputFile -eq "") { $OutputFile = Join-Path $projectRoot ".cautreo\benchmarks\model-benchmark.jsonl" }

# Bounded coding tasks for benchmarking
$tasks = @(
    @{
        id = "MB001"
        objective = 'Write a C function that initializes a struct with zeros using memset. The struct is named kv_cache_entry_t and has fields: key (int32_t*), value (float*), size (size_t), used (int).'
        criteria = @("Compiles with clang", "Uses memset correctly", "Handles NULL pointer")
        difficulty = "simple"
    },
    @{
        id = "MB002"
        objective = 'Fix this C code bug: for (int i = 0; i <= size; i++) { arr[i] = 0; } -- what is the bug and how to fix it?'
        criteria = @("Identifies off-by-one", "Proposes correct fix")
        difficulty = "simple"
    },
    @{
        id = "MB003"
        objective = 'Write a C unit test function that tests a function int ct_engine_create(engine_t** out, const char* path) with a NULL path argument. Assert that it returns an error code.'
        criteria = @("Tests NULL path", "Checks return value", "Follows C test conventions")
        difficulty = "moderate"
    },
    @{
        id = "MB004"
        objective = "Explain what this C code does and suggest an improvement: size_t n = 0; while (*s) { if (*s++ == 32) n++; } return n;  (32 is ASCII space)"
        criteria = @("Correctly identifies behavior", "Suggests meaningful improvement")
        difficulty = "moderate"
    },
    @{
        id = "MB005"
        objective = 'Write a C function int lru_cache_put(lru_cache_t* cache, uint64_t key, void* value, size_t size) that inserts into an LRU cache. If the cache is full, evict the least recently used entry. The cache uses a hash map and doubly linked list.'
        criteria = @("Correct LRU eviction", "Hash map lookup", "Memory management", "Thread-safe consideration")
        difficulty = "complex"
    }
)

$results = @()

foreach ($model in $Models) {
    Write-Host ""
    Write-Host "=== Benchmarking: $model ===" -ForegroundColor Yellow
    Write-Host ""

    foreach ($task in $tasks) {
        Write-Host "[$($task.id)] $($task.difficulty): $($task.objective.Substring(0, [math]::Min(60, $task.objective.Length)))..." -ForegroundColor Cyan

        $body = @{
            model = $model
            prompt = $task.objective
            system = "You are a C11 systems programmer. Respond concisely with code and explanation."
            stream = $false
            options = @{
                num_predict = 1024
                temperature = 0.1
            }
        } | ConvertTo-Json -Depth 3

        $startTime = Get-Date
        try {
            $response = Invoke-RestMethod -Uri "http://localhost:11434/api/generate" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 180
            $endTime = Get-Date
            $elapsed = ($endTime - $startTime).TotalSeconds
            $evalCount = $response.eval_count
            $evalDuration = if ($response.eval_duration -gt 0) { $response.eval_duration / 1e9 } else { 0 }
            $tps = if ($evalDuration -gt 0) { [math]::Round($evalCount / $evalDuration, 1) } else { 0 }
            $outputLen = $response.response.Length

            # Basic quality heuristics
            $hasCode = $response.response -match '```'
            $hasStruct = $response.response -match '(struct|typedef|function|return|include)'

            $result = @{
                task_id = $task.id
                model = $model
                difficulty = $task.difficulty
                status = "SUCCESS"
                latency_seconds = [math]::Round($elapsed, 2)
                tokens_per_second = $tps
                output_length = $outputLen
                has_code = $hasCode
                has_c_structures = $hasStruct
                eval_count = $evalCount
                timestamp = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
            }
            Write-Host "  -> $([math]::Round($elapsed,1))s, $tps tok/s, output=$outputLen chars" -ForegroundColor Gray
        } catch {
            $endTime = Get-Date
            $result = @{
                task_id = $task.id
                model = $model
                difficulty = $task.difficulty
                status = "ERROR"
                error = $_.Exception.Message
                latency_seconds = [math]::Round(($endTime - $startTime).TotalSeconds, 2)
                timestamp = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
            }
            Write-Host "  -> ERROR: $($_.Exception.Message)" -ForegroundColor Red
        }

        $results += $result
        $result | ConvertTo-Json -Compress | Add-Content $OutputFile -Encoding UTF8
    }
}

# Summary per model
Write-Host ""
Write-Host "=== Model Benchmark Summary ===" -ForegroundColor Cyan
$grouped = $results | Group-Object -Property model
foreach ($g in $grouped) {
    $successes = ($g.Group | Where-Object { $_.status -eq "SUCCESS" })
    $avgLatency = if ($successes.Count -gt 0) { [math]::Round(($successes | Measure-Object -Property latency_seconds -Average).Average, 2) } else { 0 }
    $avgTps = if ($successes.Count -gt 0) { [math]::Round(($successes | Where-Object { $_.tokens_per_second -gt 0 } | Measure-Object -Property tokens_per_second -Average).Average, 1) } else { 0 }
    $passRate = [math]::Round($successes.Count / $g.Count * 100, 1)
    Write-Host "$($g.Name): $($successes.Count)/$($g.Count) success ($passRate%), avg_latency=${avgLatency}s, avg_tps=$avgTps" -ForegroundColor White
}
