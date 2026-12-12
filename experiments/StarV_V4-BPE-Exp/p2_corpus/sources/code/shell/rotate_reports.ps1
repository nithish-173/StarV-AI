param(
    [string]$ReportDir = "reports",
    [int]$RetentionDays = 30
)

$cutoff = (Get-Date).AddDays(-$RetentionDays)
$oldFiles = Get-ChildItem -LiteralPath $ReportDir -File -Recurse | Where-Object { $_.LastWriteTime -lt $cutoff }

$archivedCount = 0
foreach ($item in $oldFiles) {
    $destDir = Join-Path $ReportDir "archive"
    if (-not (Test-Path -LiteralPath $destDir)) {
        New-Item -ItemType Directory -Path $destDir | Out-Null
    }
    $targetPath = Join-Path $destDir $item.Name
    Move-Item -LiteralPath $item.FullName -Destination $targetPath -Force
    $archivedCount += 1
}

Write-Output ("Archived {0} report files older than {1} days." -f $archivedCount, $RetentionDays)
