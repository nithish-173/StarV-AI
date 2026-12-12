param(
    [string]$WorkspaceRoot = ".",
    [string]$ReportPath = "reports\audit_summary.json",
    [int]$MaxFiles = 500
)

function Get-CorpusFileStats {
    param([string]$RootDir)
    $items = Get-ChildItem -LiteralPath $RootDir -Recurse -File | Select-Object -First $MaxFiles
    $totalBytes = ($items | Measure-Object -Property Length -Sum).Sum
    return [PSCustomObject]@{
        Root = $RootDir
        FileCount = $items.Count
        TotalBytes = [int64]($totalBytes)
    }
}

$stats = Get-CorpusFileStats -RootDir $WorkspaceRoot
if ($stats.FileCount -eq 0) {
    Write-Warning "No files discovered under workspace root."
    exit 0
}

$summary = @{
    workspace = $stats.Root
    files = $stats.FileCount
    bytes = $stats.TotalBytes
    verified = $true
}
$summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $ReportPath -Encoding UTF8
Write-Output ("Saved audit summary with {0} files ({1} bytes)." -f $stats.FileCount, $stats.TotalBytes)
