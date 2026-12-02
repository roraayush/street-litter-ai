@echo off
setlocal
set "PROJECT_DIR=%~dp0"
set "WORKSPACE_PYTHON=%PROJECT_DIR%..\..\work\python-runtime\py312-embed\python.exe"
set "VENV_PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"
set "PYTHON_EXE="

if exist "%VENV_PYTHON%" set "PYTHON_EXE=%VENV_PYTHON%"
if not defined PYTHON_EXE if exist "%WORKSPACE_PYTHON%" set "PYTHON_EXE=%WORKSPACE_PYTHON%"

if not defined PYTHON_EXE (
    echo Python 3.12 was not found.
    echo Create the project environment using the Setup on Windows steps in README.md.
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"
"%PYTHON_EXE%" -m streamlit run app.py
set "RUN_EXIT=%ERRORLEVEL%"
if not "%RUN_EXIT%"=="0" echo The app exited with code %RUN_EXIT%.
pause
exit /b %RUN_EXIT%
