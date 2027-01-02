@echo off
goto :main
rem ===========================================================================
rem  keiba-yosou - 帯狙いの仮想運用（実際には買わない）を、タスク スケジューラから動かす入口。
rem
rem    virtual_task.bat : virtual.py --task を、優先度を下げて1回動かす。窓は出さず、止まって待つこともしない。
rem                       中央の発走前の通知が動いていれば、何もせずに終わる（元DB を開くと通知の取り込みが失敗するため）。
rem                       動いていなければ、直近14日のまだ記録していない開催日を記録し、払戻の届いたレースを精算して、
rem                       成績の表を作り直す。進み具合は reports の 帯狙い/2027検証/仮想運用/logs に残る。
rem
rem  登録は register_virtual_task.bat、解除は unregister_virtual_task.bat。
rem  実際の購入・自動投票・通知・本番の設定には何も書かない（読むだけ）。
rem
rem  このファイルの決まり:
rem    - 日本語は、上の goto :main と下の :main の間（このコメントの中）にだけ書く。
rem    - 文字コードは UTF-8（BOM なし）、改行は CRLF で保存する。
rem    - フォルダ名に日本語が入るので、パスは %~dp0 からだけ作る。記録の置き場は virtual.py が決める。
rem    - uv sync はしない（通知が使っている最中の環境を書き換えないため）。環境は virtual.bat か uv sync で作っておく。
rem ===========================================================================
:main

cd /d "%~dp0"
set "PROJECT=%~dp0..\.."

where uv >nul 2>&1
if not errorlevel 1 set "UV=uv"
if not errorlevel 1 goto :run

set "UV=%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
if exist "%UV%" goto :run
exit /b 1

:run
set PYTHONIOENCODING=utf-8
start "" /b /wait /belownormal "%UV%" run --no-sync --project "%PROJECT%" python virtual.py --task
exit /b %errorlevel%
