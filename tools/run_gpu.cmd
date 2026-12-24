@echo off
rem Wrapper that starts the GPU experiment container via PowerShell.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_gpu.ps1" %*
if errorlevel 1 (
    echo Launch failed. Check the output above.
    exit /b 1
)
exit /b 0
