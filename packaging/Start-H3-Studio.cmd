@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-H3-Studio.ps1" %*
exit /b %ERRORLEVEL%

