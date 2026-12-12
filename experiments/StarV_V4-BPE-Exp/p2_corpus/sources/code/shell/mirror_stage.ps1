param(
    [string]$SourceFolder = "raw",
    [string]$DestinationFolder = "backup_stage",
    [switch]$DryRun
)

if (-not (Test-Path -LiteralPath $SourceFolder)) {
    Write-Error "Missing source folder."
    exit 1
}

$files = Get-ChildItem -LiteralPath $SourceFolder -File -Recurse
$copied = 0
foreach ($file in $files) {
    $relative = $file.FullName.Substring((Resolve-Path -LiteralPath $SourceFolder).Path.Length).TrimStart('\')
    $destPath = Join-Path $DestinationFolder $relative
    $destParent = Split-Path -Path $destPath -Parent
    if (-not $DryRun) {
        if (-not (Test-Path -LiteralPath $destParent)) {
            New-Item -ItemType Directory -Path $destParent | Out-Null
        }
        Copy-Item -LiteralPath $file.FullName -Destination $destPath -Force
    }
    $copied += 1
}

Write-Output ("Processed {0} files (DryRun={1})." -f $copied, $DryRun.IsPresent)
