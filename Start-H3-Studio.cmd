@echo off
setlocal
cd /d "%~dp0"
call "%~dp0H3 minmax\Start-H3-Studio.cmd" %*
if errorlevel 1 (
  echo MiniMax H3 Studio failed to start.
  echo Check the logs in: %~dp0H3 minmax\data\logs
  pause
  exit /b 1
)
exit /b 0
