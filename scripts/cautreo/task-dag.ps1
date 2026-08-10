<#
.SYNOPSIS
    CAUTREO Task DAG — decomposes complex tasks into sub-tasks with dependencies.

.DESCRIPTION
    Takes a complex task description and decomposes it into a DAG of sub-tasks.
    Each sub-task has an ID, objective, tier, dependencies, and acceptance criteria.
    Outputs structured JSON for the task engine.

.PARAMETER Objective
    Complex task description.

.PARAMETER OutputFile
    Optional file to write the DAG JSON.

.EXAMPLE
    .\task-dag.ps1 -Objective "Add new architecture backend for Kimi K3 with tests and documentation"
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$Objective,

    [string]$OutputFile = ""
)

$taskLower = $Objective.ToLower()

# Detect task patterns and generate appropriate DAG
$dag = @{
    objective = $Objective
    tasks = @()
    acceptance = @()
}

# Pattern: new backend implementation
if ($taskLower -match "backend|architecture|new.*support") {
    $dag.tasks = @(
        @{
            id = "impl"
            objective = "Implement the core backend: create struct, register functions, forward dispatch"
            tier = "T2"
            depends_on = @()
            allowed_files = @("src/arch/*", "src/engine/*")
        },
        @{
            id = "test"
            objective = "Write unit tests for the new backend covering create, forward, free, null safety"
            tier = "T1"
            depends_on = @("impl")
            allowed_files = @("tests/unit/*")
        },
        @{
            id = "integrate"
            objective = "Register backend in arch registry, add to Makefile, verify build"
            tier = "T0"
            depends_on = @("impl")
            allowed_files = @("src/arch/arch.c", "Makefile")
        },
        @{
            id = "verify"
            objective = "Run full test suite and verify no regressions"
            tier = "T0"
            depends_on = @("test", "integrate")
            allowed_files = @()
        }
    )
    $dag.acceptance = @(
        "new backend compiles",
        "unit tests pass",
        "arch_test passes",
        "full test suite passes"
    )
}
# Pattern: endpoint/API addition
elseif ($taskLower -match "endpoint|api|route|handler") {
    $dag.tasks = @(
        @{
            id = "handler"
            objective = "Implement the HTTP handler function"
            tier = "T2"
            depends_on = @()
            allowed_files = @("src/server/*")
        },
        @{
            id = "test"
            objective = "Write integration test for the new endpoint"
            tier = "T1"
            depends_on = @("handler")
            allowed_files = @("tests/integration/*")
        },
        @{
            id = "verify"
            objective = "Build and run all tests"
            tier = "T0"
            depends_on = @("test")
            allowed_files = @()
        }
    )
    $dag.acceptance = @("endpoint responds correctly", "tests pass", "no regressions")
}
# Pattern: bug fix
elseif ($taskLower -match "bug|fix|error|crash") {
    $dag.tasks = @(
        @{
            id = "reproduce"
            objective = "Write a test that reproduces the bug"
            tier = "T1"
            depends_on = @()
            allowed_files = @("tests/unit/*")
        },
        @{
            id = "fix"
            objective = "Fix the bug in the source code"
            tier = "T2"
            depends_on = @("reproduce")
            allowed_files = @("src/**")
        },
        @{
            id = "verify"
            objective = "Run test suite to verify fix and no regressions"
            tier = "T0"
            depends_on = @("fix")
            allowed_files = @()
        }
    )
    $dag.acceptance = @("reproduction test passes", "fix is minimal", "no regressions")
}
# Pattern: refactoring
elseif ($taskLower -match "refactor|extract|rename|restructure") {
    $dag.tasks = @(
        @{
            id = "analyze"
            objective = "Identify all call sites and dependencies"
            tier = "T1"
            depends_on = @()
            allowed_files = @("src/**")
        },
        @{
            id = "refactor"
            objective = "Perform the refactoring"
            tier = "T2"
            depends_on = @("analyze")
            allowed_files = @("src/**")
        },
        @{
            id = "verify"
            objective = "Run full test suite"
            tier = "T0"
            depends_on = @("refactor")
            allowed_files = @()
        }
    )
    $dag.acceptance = @("all tests pass", "no behavior change", "code is cleaner")
}
# Default: generic task
else {
    $dag.tasks = @(
        @{
            id = "implement"
            objective = $Objective
            tier = "T2"
            depends_on = @()
            allowed_files = @("src/**")
        },
        @{
            id = "verify"
            objective = "Build and run tests"
            tier = "T0"
            depends_on = @("implement")
            allowed_files = @()
        }
    )
    $dag.acceptance = @("implementation complete", "tests pass")
}

# Output
$json = $dag | ConvertTo-Json -Depth 4
if ($OutputFile -ne "") {
    $json | Set-Content $OutputFile -Encoding UTF8
    Write-Host "[task-dag] DAG written to $OutputFile" -ForegroundColor Green
}
Write-Output $json
