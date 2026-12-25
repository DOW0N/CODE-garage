@echo off
chcp 65001 >nul
cd /d "%~dp0server"
set PYTHONUTF8=1
if not exist data mkdir data
if exist data\uv.exe goto run
echo Preparing for the first time...
curl.exe -fL -o data\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip || goto end
tar.exe -xf data\uv.zip -C data || goto end
:run
data\uv.exe run --no-project --python 3.13 --with-requirements requirements.txt python -m tools.share
:end
pause
