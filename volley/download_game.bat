@echo off
REM Downloads the Ramat Aviv vs Maccabi Netanya game (17/12/2026) into data\game.mp4
REM Double-click this file. It uses the project's own Python environment (.venv).
cd /d "%~dp0"
if not exist data mkdir data
for /f "delims=" %%F in ('.venv\Scripts\python.exe -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"') do set FF=%%F
.venv\Scripts\python.exe -m yt_dlp -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]" --merge-output-format mp4 --ffmpeg-location "%FF%" -o "data\game.mp4" "https://www.youtube.com/watch?v=OiEK91Gyp_Q"
.venv\Scripts\python.exe -m yt_dlp -f "bv*[height<=2160][ext=mp4]/bv*[height<=2160]" --ffmpeg-location "%FF%" -o "data\game_4k_video.%%(ext)s" "https://www.youtube.com/watch?v=OiEK91Gyp_Q"
echo.
echo Done. Tell Claude: "the video is there"
pause
