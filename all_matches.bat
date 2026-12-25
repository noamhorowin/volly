@echo off
rem One double click: downloads and analyses every match in matches.json and opens the reports.
rem Interrupted, or a video was missing? Double-click again, it goes on where it stopped.
setlocal
if exist "%~dp0auto.py" ( cd /d "%~dp0" ) else ( cd /d "%~dp0volley" )
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -W ignore season.py
echo.
pause
