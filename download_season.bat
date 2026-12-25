@echo off
rem One double click: downloads the matches of both seasons (1080p) into data\season. Double-click again to continue.
setlocal
if exist "%~dp0season_videos.py" ( cd /d "%~dp0" ) else ( cd /d "%~dp0volley" )
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -W ignore season_videos.py
echo.
pause
