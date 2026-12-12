param(
    [Parameter(Mandatory = $true)]
    [string]$TargetDirectory,
    [string]$Extension = ".jsonl"
)

if (-not (Test-Path -LiteralPath $TargetDirectory)) {
    Write-Error "Directory not found: $TargetDirectory"
    exit 1
}

$files = Get-ChildItem -LiteralPath $TargetDirectory -Recurse -File | Where-Object { $_.Extension -eq $Extension }
$results = foreach ($file in $files) {
    $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    [PSCustomObject]@{
        FileName = $file.Name
        LengthBytes = $file.Length
        Sha256 = $hash
    }
}
$results | Export-Csv -Path (Join-Path $TargetDirectory "inventory_hashes.csv") -NoTypeInformation -Encoding UTF8
Write-Output ("Indexed {0} files." -f $results.Count)
