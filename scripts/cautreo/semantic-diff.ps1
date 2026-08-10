<#
.SYNOPSIS
    CAUTREO Semantic Diff — generates compact diff summary for Codex context.

.DESCRIPTION
    Instead of raw git diff, produces a structured semantic summary:
    - Changed symbols (functions, structs, types)
    - Added/modified/removed public interfaces
    - Risk assessment per change
    - File-level summary

.PARAMETER Mode
    Output mode: summary, files, full.
    summary: compact symbol-level changes
    files: file-level change list
    full: summary + file list

.PARAMETER BaseRef
    Git base ref to diff against. Default: HEAD~1

.EXAMPLE
    .\semantic-diff.ps1
    .\semantic-diff.ps1 -Mode full -BaseRef "main"
#>
param(
    [ValidateSet("summary","files","full")]
    [string]$Mode = "summary",

    [string]$BaseRef = "HEAD"
)

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

# Get file-level diff stat
$statOut = & git diff --stat $BaseRef 2>&1
$diffFiles = @()
if ($LASTEXITCODE -eq 0 -and $statOut) {
    foreach ($line in $statOut) {
        if ($line -match '^\s*(.+?)\s*\|\s*(\d+)') {
            $diffFiles += @{
                file = $Matches[1].Trim()
                changes = [int]$Matches[2]
            }
        }
    }
}

$totalChanges = if ($diffFiles.Count -gt 0) { ($diffFiles | ForEach-Object { $_.changes } | Measure-Object -Sum).Sum } else { 0 }

# Get names of changed functions
$changedSymbols = @()
$diffOut = & git diff $BaseRef --unified=0 2>&1
if ($LASTEXITCODE -eq 0) {
    foreach ($line in $diffOut) {
        # Detect function definition changes
        if ($line -match '^\+.*(?:CT_API\s+)?(?:\w+\s+)+(\w+)\s*\(') {
            $funcName = $Matches[1]
            if ($funcName -notmatch '^(if|while|for|switch|return|sizeof)$') {
                $changedSymbols += @{ symbol = $funcName; change = "modified" }
            }
        }
        # Detect new function declarations in headers
        if ($line -match '^\+\s*(?:CT_API\s+)?(?:\w+\s+)+(\w+)\s*\(' -and $line -notmatch '^\+\s*//') {
            $funcName = $Matches[1]
            if ($funcName -notmatch '^(if|while|for|switch|return|sizeof)$') {
                $changedSymbols += @{ symbol = $funcName; change = "added" }
            }
        }
    }
}

# Deduplicate
$uniqueSymbols = $changedSymbols | Sort-Object -Property symbol -Unique

# Detect public API changes
$publicApiChanges = @()
$headerChanges = $diffFiles | Where-Object { $_.file -match '\.h$' }
foreach ($h in $headerChanges) {
    $publicApiChanges += @{ header = $h.file; risk = "review_needed" }
}

# Build result
$result = @{
    mode = $Mode
    base = $BaseRef
    files_changed = $diffFiles.Count
    total_changes = $totalChanges
    changed_symbols = $uniqueSymbols
    public_api_changes = $publicApiChanges
    timestamp = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssZ")
}

# Output based on mode
switch ($Mode) {
    "summary" {
        $compact = @{
            files_changed = $result.files_changed
            symbols = $uniqueSymbols | Select-Object -First 15
            public_api = if ($publicApiChanges.Count -gt 0) { $publicApiChanges } else { @() }
            risk = if ($publicApiChanges.Count -gt 0) { "MEDIUM" } else { "LOW" }
        }
        $compact | ConvertTo-Json -Depth 3
    }
    "files" {
        $diffFiles | ForEach-Object { "$($_.file) ($($_.changes) changes)" }
    }
    "full" {
        $result | ConvertTo-Json -Depth 4
    }
}
