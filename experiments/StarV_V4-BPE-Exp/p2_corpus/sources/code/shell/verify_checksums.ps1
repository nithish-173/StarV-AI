param(
    [string]$ManifestFile = "manifests\checksums.json",
    [string]$TargetDir = "validated"
)

if (-not (Test-Path -LiteralPath $TargetDir)) {
    Write-Error "Validation directory missing."
    exit 1
}

$records = Get-ChildItem -LiteralPath $TargetDir -Filter "*.jsonl" -File
$table = @()
foreach ($rec in $records) {
    $digest = (Get-FileHash -LiteralPath $rec.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $lineTotal = (Get-Content -LiteralPath $rec.FullName | Measure-Object -Line).Lines
    $table += [PSCustomObject]@{
        name = $rec.Name
        bytes = $rec.Length
        lines = $lineTotal
        sha256 = $digest
    }
}
$payload = @{
    generated = (Get-Date).ToString("o")
    count = $table.Count
    artifacts = $table
}
$payload | ConvertTo-Json -Depth 5 | Out-File -LiteralPath $ManifestFile -Encoding utf8
Write-Output ("Recorded {0} digests." -f $table.Count)
