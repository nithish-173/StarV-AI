param(
    [string]$InputCsv = "data\records.csv",
    [string]$OutputJsonl = "artifacts\records.jsonl"
)

if (-not (Test-Path -LiteralPath $InputCsv)) {
    Write-Warning "Input CSV does not exist yet."
    exit 0
}

$rows = Import-Csv -LiteralPath $InputCsv -Encoding UTF8
$lines = foreach ($row in $rows) {
    if (-not [string]::IsNullOrWhiteSpace($row.text)) {
        [PSCustomObject]@{
            id = $row.id
            category = $row.category
            text = $row.text.Trim()
        } | ConvertTo-Json -Compress
    }
}

$lines | Set-Content -LiteralPath $OutputJsonl -Encoding UTF8
Write-Output ("Exported {0} cleaned JSONL rows." -f $lines.Count)
