param(
    [string]$ReportJson = "reports\p2_collection_status_report.json",
    [string]$MarkdownOut = "reports\summary.md"
)

if (-not (Test-Path -LiteralPath $ReportJson)) {
    Write-Error "Status report JSON missing."
    exit 1
}

$raw = Get-Content -LiteralPath $ReportJson -Raw -Encoding UTF8 | ConvertFrom-Json
$lines = @(
    "# Corpus Status",
    ("- Prose Words: {0}" -f $raw.metrics_summary.prose_word_count),
    ("- Code Lexical Tokens: {0}" -f $raw.metrics_summary.code_lexical_token_count),
    ("- Accepted Records: {0}" -f $raw.metrics_summary.record_count),
    ("- Rejected Records: {0}" -f $raw.metrics_summary.rejected_count)
)
$lines | Set-Content -LiteralPath $MarkdownOut -Encoding UTF8
Write-Output ("Generated markdown report at {0}" -f $MarkdownOut)
