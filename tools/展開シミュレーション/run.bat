@echo off
goto :main
rem 開催日、競馬場、レース番号を入力して展開シミュレーションを開く。
:main
cd /d "%~dp0"
set "UV_CMD=uv"
where uv >nul 2>&1
if errorlevel 1 set "UV_CMD=%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
"%UV_CMD%" run --project "..\.." python simulate.py --choose --open
if errorlevel 1 (
    pause
    exit /b 1
)
