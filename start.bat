@echo off
rem Start ChatLens on Windows. Creates .venv and installs dependencies on first run,
rem and reinstalls when pyproject.toml changes. To force a reinstall: start.bat --reinstall
rem Other arguments are passed to chatlens (e.g. start.bat --debug, start.bat --reset).
setlocal EnableExtensions
cd /d "%~dp0"

set "VENV=.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "MARKER=%VENV%\.chatlens-installed"

if /i "%~1"=="--reinstall" (
    if exist "%MARKER%" del "%MARKER%"
    shift
)

if not exist "%VPY%" (
    set "PY="
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=py -3"
    if not defined PY (
        python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=python"
    )
    if not defined PY (
        echo ChatLens needs Python 3.10 or newer. Install it from https://www.python.org/downloads/
        echo and tick "Add python.exe to PATH" during setup.
        pause
        exit /b 1
    )
    echo Creating virtual environment in %VENV% ...
    call %%PY%% -m venv "%VENV%" || goto :fail
)

rem Reinstall when pyproject.toml is newer than the marker (same rule as start.sh).
if exist "%MARKER%" (
    "%VPY%" -c "import os, sys; sys.exit(os.path.getmtime('pyproject.toml') > os.path.getmtime(sys.argv[1]))" "%MARKER%" || del "%MARKER%"
)

if not exist "%MARKER%" (
    echo Installing ChatLens and its dependencies ^(first run takes a minute^) ...
    "%VPY%" -m pip --version >nul 2>&1 || "%VPY%" -m ensurepip --upgrade >nul || goto :fail
    rem Build chatter goes to a log that's shown only if the install fails.
    "%VPY%" -m pip install --disable-pip-version-check -q -e . > "%VENV%\install.log" 2>&1 || (
        type "%VENV%\install.log"
        echo Full log: %VENV%\install.log
        goto :fail
    )
    type nul > "%MARKER%"
)

rem pythonw would hide the console, but then errors are invisible; keep python for now.
"%VPY%" -m chatlens %1 %2 %3 %4 %5 %6 %7 %8 %9
exit /b %ERRORLEVEL%

:fail
echo.
echo Setup failed. See the messages above.
pause
exit /b 1
