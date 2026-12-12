@echo off
setlocal enabledelayedexpansion

set TARGET=artifacts
if not exist artifacts (
    echo Missing target directory
    exit /b 2
)

set /a FILE_COUNT=0
for /r artifacts %%F in (*.json *.jsonl) do (
    set /a FILE_COUNT+=1
)
echo Discovered structured files: !FILE_COUNT!
exit /b 0
