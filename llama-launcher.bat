@echo off
rem Start Llama Launcher on Windows. On first run, creates a virtual environment and installs pywebview.
set DIR=%~dp0
if not exist "%DIR%.venv\Scripts\pythonw.exe" (
    echo Setting up Llama Launcher ^(first run^)...
    python -m venv "%DIR%.venv"
    "%DIR%.venv\Scripts\pip" install --quiet pywebview psutil
)
cd /d "%DIR%"
start "" "%DIR%.venv\Scripts\pythonw.exe" -m llama_launcher
