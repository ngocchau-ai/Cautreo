<#
.SYNOPSIS
    CAUTREO Parallel Task Executor — runs independent tasks concurrently.

.DESCRIPTION
    Takes a list of tasks and identifies which can run in parallel.
    Dispatches independent tasks concurrently using PowerShell runspaces.
    Respects max concurrency limits from adaptive-budgets.yaml.

.PARAMETER Tasks
    JSON string array of task objects with id, desc, class, risk.

.PARAMETER MaxConcurrent
    Maximum concurrent tasks. Default: 3

.EXAMPLE
    .\parallel-dispatch.ps1 -Tasks '[{"id":"T1","desc":"fix bug","class":"bugfix","risk":"low"},{"id":"T2","desc":"add test","class":"test","risk":"low"}]'
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$TasksJson,

    [int]$MaxConcurrent = 3
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$scriptsDir = Join-Path $projectRoot "scripts\cautreo"

$tasks = $TasksJson | ConvertFrom-Json

# Classify tasks by dependency
$independent = @()
$dependent = @()

foreach ($task in $tasks) {
    # Simple heuristic: test/navigation/formatting are independent
    # bugfix/feature/refactor/multi-file may have dependencies
    if ($task.class -match "^(test|navigation|formatting|bugfix)$" -and $task.risk -match "^(low|medium)$") {
        $independent += $task
    } else {
        $dependent += $task
    }
}

Write-Host ""
Write-Host "=== Parallel Dispatch ===" -ForegroundColor Cyan
Write-Host "Total tasks: $($tasks.Count)" -ForegroundColor White
Write-Host "Independent (parallel): $($independent.Count)" -ForegroundColor Green
Write-Host "Dependent (sequential): $($dependent.Count)" -ForegroundColor Yellow
Write-Host ""

# Run independent tasks in parallel
$jobs = @()
$runspacePool = [runspacefactory]::CreateRunspacePool(1, $MaxConcurrent)
$runspacePool.Open()

foreach ($task in $independent) {
    $scriptBlock = {
        param($scriptsDir, $task, $projectRoot)
        $out = & powershell -ExecutionPolicy Bypass -File "$scriptsDir\dispatch.ps1" -Task $task.desc -TaskId $task.id -Risk $task.risk 2>&1
        return @{ task_id = $task.id; output = ($out | Out-String) }
    }

    $ps = [powershell]::Create()
    $ps.RunspacePool = $runspacePool
    $ps.AddScript($scriptBlock).AddArgument($scriptsDir).AddArgument($task).AddArgument($projectRoot) | Out-Null

    $jobs += @{
        PowerShell = $ps
        Handle = $ps.BeginInvoke()
        TaskId = $task.id
    }
    Write-Host "[parallel] Dispatched $($task.id): $($task.desc.Substring(0, [math]::Min(50, $task.desc.Length)))..." -ForegroundColor Green
}

# Wait for parallel tasks
foreach ($job in $jobs) {
    $result = $job.PowerShell.EndInvoke($job.Handle)
    $job.PowerShell.Dispose()
    Write-Host "[parallel] $($job.TaskId) completed" -ForegroundColor Gray
}

$runspacePool.Close()

# Run dependent tasks sequentially
foreach ($task in $dependent) {
    Write-Host ""
    Write-Host "[sequential] Dispatching $($task.id): $($task.desc.Substring(0, [math]::Min(50, $task.desc.Length)))..." -ForegroundColor Yellow
    & powershell -ExecutionPolicy Bypass -File (Join-Path $scriptsDir "dispatch.ps1") -Task $task.desc -TaskId $task.id -Risk $task.risk 2>&1
}

Write-Host ""
Write-Host "=== All tasks dispatched ===" -ForegroundColor Cyan
