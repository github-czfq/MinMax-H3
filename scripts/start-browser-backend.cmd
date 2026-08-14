@echo off
setlocal

for %%I in ("%~dp0..") do set "H3_ROOT=%%~fI"
set "H3_PYTHON=%H3_ROOT%\data\runtime\python311\python.exe"
set "H3_PYTHONPATH=%H3_ROOT%\backend;%H3_ROOT%\engine"
set "H3_STUDIO_DEV_SITE_PACKAGES=%H3_ROOT%\.venv-h3\Lib\site-packages"
set "PYTHONPATH=%H3_PYTHONPATH%"
set "H3_STUDIO_ROOT=%H3_ROOT%"

if not defined H3_STUDIO_TOKEN set "H3_STUDIO_TOKEN=h3-local-dev"
if not defined H3_STUDIO_PORT set "H3_STUDIO_PORT=8000"

if not exist "%H3_ROOT%\data\logs" mkdir "%H3_ROOT%\data\logs"

"%H3_PYTHON%" -c "import os,runpy,sys; sys.path[:0]=[p for p in sys.argv[1].split(os.pathsep) if p]; dev=os.getenv('H3_STUDIO_DEV_SITE_PACKAGES'); sys.path.append(dev) if dev and dev not in sys.path else None; sys.argv=['h3studio_backend',*sys.argv[2:]]; runpy.run_module('h3studio_backend',run_name='__main__')" "%H3_PYTHONPATH%" --port %H3_STUDIO_PORT% --log-level info 1>>"%H3_ROOT%\data\logs\browser-backend.stdout.log" 2>>"%H3_ROOT%\data\logs\browser-backend.stderr.log"

endlocal
