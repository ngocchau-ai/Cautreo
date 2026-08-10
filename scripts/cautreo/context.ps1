<#
.SYNOPSIS
    CAUTREO Context Retriever — progressive context expansion (L0-L5).

.DESCRIPTION
    Retrieves project context at increasing levels of detail.
    Level 0: task + project map summary
    Level 1: relevant symbol outlines
    Level 2: selected function implementations
    Level 3: dependency neighborhood
    Level 4: selected raw files
    Level 5: larger repository slice

.PARAMETER Level
    Context expansion level (0-5).

.PARAMETER Query
    Symbol or module name to retrieve context for.

.EXAMPLE
    .\context.ps1 -Level 0
    .\context.ps1 -Level 1 -Query "ct_engine_generate"
    .\context.ps1 -Level 2 -Query "src/engine/engine.c"
#>
param(
    [ValidateRange(0,5)]
    [int]$Level = 0,

    [string]$Query = ""
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

switch ($Level) {
    0 {
        # L0: Task + project map summary
        $mapPath = Join-Path $projectRoot ".cautreo\state\project-map.json"
        if (Test-Path $mapPath) {
            $map = Get-Content $mapPath | ConvertFrom-Json
            $summary = @{
                modules = $map.modules.PSObject.Properties.Name
                entrypoints = $map.entrypoints | ForEach-Object { $_.path }
                test_count = 49
                critical_paths = $map.critical_paths
                risk_zones = $map.risk_zones
            }
            Write-Output "=== L0: Project Map Summary ==="
            $summary | ConvertTo-Json -Depth 3
        } else {
            Write-Output "Project map not found. Run bootstrap first."
        }
    }

    1 {
        # L1: Symbol outlines — grep for function declarations
        if ($Query -eq "") {
            Write-Output "L1 requires -Query parameter (symbol or module name)"
            return
        }
        Write-Output "=== L1: Symbol search for '$Query' ==="
        & rg -n "^(?:\w+\s+)*\w+\s+\*?\s*$Query\s*\(" --include "*.h" --include "*.c" (Join-Path $projectRoot "src") 2>&1 | Select-Object -First 20
    }

    2 {
        # L2: Selected implementations
        if ($Query -eq "") {
            Write-Output "L2 requires -Query parameter (file path or function name)"
            return
        }
        $filePath = if (Test-Path $Query) { $Query } else {
            $found = & rg -l $Query --include "*.c" (Join-Path $projectRoot "src") 2>&1 | Select-Object -First 1
            if ($found) { $found } else { $null }
        }
        if ($filePath -and (Test-Path $filePath)) {
            Write-Output "=== L2: Implementation: $filePath ==="
            Get-Content $filePath | Select-Object -First 100
        } else {
            Write-Output "File not found for query: $Query"
        }
    }

    3 {
        # L3: Dependency neighborhood
        Write-Output "=== L3: Dependencies for '$Query' ==="
        & rg -n "#include" --include "*.c" --include "*.h" (Join-Path $projectRoot "src\$Query") 2>&1 | Select-Object -First 30
    }

    4 {
        # L4: Full file content
        if ($Query -eq "" -or !(Test-Path $Query)) {
            Write-Output "L4 requires valid file path in -Query"
            return
        }
        Write-Output "=== L4: Full file: $Query ==="
        $content = Get-Content $Query -Raw
        $tokenEst = [math]::Round($content.Length / 4)
        Write-Output "Estimated tokens: $tokenEst"
        if ($tokenEst -gt 8000) {
            Write-Output "WARNING: Large file ($tokenEst tokens). Consider L2 instead."
        }
        $content
    }

    5 {
        # L5: Larger repository slice
        Write-Output "=== L5: Repository slice for '$Query' ==="
        Write-Output "WARNING: L5 is expensive. Prefer lower levels."
        & rg -n $Query --include "*.c" --include "*.h" (Join-Path $projectRoot "src") 2>&1 | Select-Object -First 50
    }
}
