<#
.SYNOPSIS
    CAUTREO Cache Invalidation — invalidates caches based on git changes.

.DESCRIPTION
    Checks if caches need rebuilding based on git commit hash and file mtimes.
    Updates cache metadata and rebuilds stale caches.

.EXAMPLE
    .\cache-invalidate.ps1
    .\cache-invalidate.ps1 -Force
#>
param(
    [switch]$Force
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$cacheDir = Join-Path $projectRoot ".cautreo\cache"
$metaFile = Join-Path $cacheDir "cache-meta.json"

# Get current git HEAD
$currentHead = (& git rev-parse HEAD 2>&1).Trim()

# Load or init metadata
$meta = @{ git_head = ""; symbol_cache_head = ""; project_map_head = "" }
if (Test-Path $metaFile) {
    $meta = Get-Content $metaFile | ConvertFrom-Json
}

$changed = $false

# Check symbol cache
if ($meta.symbol_cache_head -ne $currentHead -or $Force) {
    Write-Host "[cache] Rebuilding symbol cache..." -ForegroundColor Yellow
    & powershell -ExecutionPolicy Bypass -File (Join-Path $projectRoot "scripts\cautreo\symbols.ps1") -Rebuild 2>&1
    $meta.symbol_cache_head = $currentHead
    $changed = $true
    Write-Host "[cache] Symbol cache updated." -ForegroundColor Green
} else {
    Write-Host "[cache] Symbol cache is current (HEAD: $($currentHead.Substring(0,8)))" -ForegroundColor Gray
}

# Check project map (manual update needed for structural changes)
$mapFile = Join-Path $projectRoot ".cautreo\state\project-map.json"
if ($meta.project_map_head -ne $currentHead -or $Force) {
    # Count modules to detect structural changes
    $srcModules = @(Get-ChildItem -Directory -Path (Join-Path $projectRoot "src")).Count
    $cachedMap = if (Test-Path $mapFile) { Get-Content $mapFile -Raw | ConvertFrom-Json } else { $null }
    $cachedModuleCount = if ($cachedMap -and $cachedMap.modules) { @($cachedMap.modules.PSObject.Properties).Count } else { 0 }

    if ($srcModules -ne $cachedModuleCount) {
        Write-Host "[cache] WARNING: Module count changed ($cachedModuleCount -> $srcModules). Project map may need manual update." -ForegroundColor Yellow
    }
    $meta.project_map_head = $currentHead
    $changed = $true
}

# Save metadata
if ($changed) {
    $meta | ConvertTo-Json -Depth 2 | Set-Content $metaFile -Encoding UTF8
}

Write-Host "[cache] Cache check complete." -ForegroundColor Green
