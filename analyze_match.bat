@echo off
rem Drag a match video (1080p or 4K) onto this file. Everything runs on this computer; the report opens at the end.
rem Before the first match of a new hall or camera position: python vstats.py calibrate "video" (click the court once).
setlocal
cd /d "%~dp0volley"
if "%~1"=="" ( echo Drag a video file onto analyze_match.bat & pause & exit /b 1 )
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "OUT=data\%~n1"
if not exist "%OUT%" mkdir "%OUT%"
set "HI=%~2"
if "%HI%"=="" set "HI=%~1"
"%PY%" auto.py --video "%~1" --video-hi "%HI%" --data "%OUT%"
if errorlevel 1 ( echo Something failed, see above. Run again to continue where it stopped. & pause & exit /b 1 )
start "" "%OUT%\stats_auto.html"
pause
