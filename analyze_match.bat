@echo off
rem Drag a match video onto this file (or two: the 1080p one and the 4K one). Everything runs on this computer and
rem the team report opens at the end. An interrupted run continues where it stopped.
rem New hall or camera position: first  python vstats.py calibrate "video"  (click the court once).
setlocal
if exist "%~dp0auto.py" ( cd /d "%~dp0" ) else ( cd /d "%~dp0volley" )
if "%~1"=="" ( echo Drag a video file onto analyze_match.bat & pause & exit /b 1 )
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "OUT=data\%~n1"
if not exist "%OUT%" mkdir "%OUT%"
set "HI=%~2"
if "%HI%"=="" set "HI=%~1"
"%PY%" auto.py --video "%~1" --video-hi "%HI%" --data "%OUT%"
if errorlevel 1 ( echo Something failed, see above. Run it again to continue where it stopped. & pause & exit /b 1 )
if not defined VOLLY_NO_OPEN start "" "%OUT%\stats_auto.html"
pause
