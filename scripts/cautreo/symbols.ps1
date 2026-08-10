<#
.SYNOPSIS
    CAUTREO Symbol Cache Builder — extracts function signatures from headers.

.DESCRIPTION
    Scans all .h files in src/ and extracts function declarations
    into a compact symbol cache at .cautreo/cache/symbols/.
    Used by context retriever for L1 lookups.

.EXAMPLE
    .\symbols.ps1
    .\symbols.ps1 -Rebuild
#>
param(
    [switch]$Rebuild
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$cacheDir = Join-Path $projectRoot ".cautreo\cache\symbols"
$indexFile = Join-Path $cacheDir "index.json"

if (!(Test-Path $cacheDir)) { New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null }

# Check if rebuild needed
if (!$Rebuild -and (Test-Path $indexFile)) {
    $cached = Get-Content $indexFile | ConvertFrom-Json
    Write-Output "Symbol cache exists with $($cached.modules.Count) modules. Use -Rebuild to refresh."
    return
}

Write-Host "[symbols] Scanning headers..." -ForegroundColor Cyan

$headers = Get-ChildItem -Recurse -Filter "*.h" -Path (Join-Path $projectRoot "src")
$symbols = @{}
$totalFunctions = 0

foreach ($header in $headers) {
    $relPath = $header.FullName.Replace("$projectRoot\", "").Replace("\", "/")
    $moduleName = $relPath.Replace("src/", "").Split("/")[0]

    if (!$symbols.ContainsKey($moduleName)) {
        $symbols[$moduleName] = @{
            header = $relPath
            functions = @()
        }
    }

    $content = Get-Content $header.FullName
    foreach ($line in $content) {
        # Match C function declarations: return_type function_name(...)
        if ($line -match '^\s*(?:CT_API\s+)?(?:static\s+)?(?:inline\s+)?(?:const\s+)?(\w[\w\s\*]+?)\s+(\*?\w+)\s*\(') {
            $returnType = $Matches[1].Trim()
            $funcName = $Matches[2].Trim().TrimStart('*')
            if ($funcName -notmatch '^(if|while|for|switch|return|sizeof)$') {
                $symbols[$moduleName].functions += @{
                    name = $funcName
                    return = $returnType
                    line = $line.Trim()
                }
                $totalFunctions++
            }
        }
    }
}

# Write per-module caches
foreach ($mod in $symbols.Keys) {
    $modFile = Join-Path $cacheDir "$mod.json"
    $symbols[$mod] | ConvertTo-Json -Depth 3 | Set-Content $modFile -Encoding UTF8
}

# Write index
$index = @{
    generated = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
    modules = $symbols.Keys | Sort-Object
    total_functions = $totalFunctions
    total_modules = $symbols.Count
}
$index | ConvertTo-Json -Depth 2 | Set-Content $indexFile -Encoding UTF8

Write-Host "[symbols] Cache built: $totalFunctions functions in $($symbols.Count) modules" -ForegroundColor Green
