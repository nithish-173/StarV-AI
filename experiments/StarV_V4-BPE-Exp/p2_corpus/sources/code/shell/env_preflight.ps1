param(
    [string]$EnvFile = ".env",
    [string]$PythonExe = "python"
)

$versionText = & $PythonExe --version 2>&1
Write-Output ("Runtime: {0}" -f $versionText)

$modules = @("torch", "fastapi", "pydantic", "pygments", "pytest")
foreach ($mod in $modules) {
    $check = & $PythonExe -c "import importlib.util; print(importlib.util.find_spec('$mod') is not None)"
    Write-Output ("Module {0}: {1}" -f $mod, $check)
}

if (Test-Path -LiteralPath "reports") {
    $latest = Get-ChildItem -LiteralPath "reports" -Filter "*.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 5
    foreach ($item in $latest) {
        Write-Output ("Recent report: {0} ({1} B)" -f $item.Name, $item.Length)
    }
}
