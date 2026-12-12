@echo off
setlocal enabledelayedexpansion

set STAGE_DIR=staging
set OUT_LOG=staging_check.log

if not exist staging (
    mkdir staging
)

echo Checking JSON and text files in staging > %OUT_LOG%
set /a TOTAL_FILES=0
for %%I in (staging\*.json staging\*.txt) do (
    if exist "%%I" (
        set /a TOTAL_FILES+=1
        echo Found file: %%I >> %OUT_LOG%
    )
)
echo Total checked: !TOTAL_FILES! >> %OUT_LOG%
type %OUT_LOG%
exit /b 0
