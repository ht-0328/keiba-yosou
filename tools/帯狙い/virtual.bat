@echo off
goto :main
rem ===========================================================================
rem  keiba-yosou - 帯狙いの仮想運用（実際には買わない）を1日ぶん進めて、成績の表を開く（ダブルクリック用）。
rem
rem    ダブルクリック                   : 今日の開催を記録し、払戻の届いたレースを精算して、
rem                                       成績の表（reports の 帯狙い/2027検証/仮想運用/成績.md）を既定のアプリで開く。
rem    virtual.bat --date 2027-01-05    : 後ろに付けた引数は virtual.py に渡る
rem                                       （--date でその日だけ、--from と --to で期間、--report-only で成績だけ）。
rem
rem  帯 = 1レースの的中した券の払戻の合計が 100万円以上。
rem  買い目は、保存してある当日の予想と、その予想を作った時刻に見えていた発走前のオッズだけで決める。
rem  実際の購入・自動投票・通知・本番の設定には何も書かない（読むだけ）。
rem  通知が動いている時間は元DB を使う処理が遅れの元になるので、その日の最終レースのあとに動かす。
rem
rem  uv が要る。uv が PATH に無ければ、WinGet が入れる場所を探す。
rem
rem  このファイルの決まり:
rem    - 日本語は、上の goto :main と下の :main の間（このコメントの中）にだけ書く。
rem      cmd.exe は bat をコンソールのコードページ（日本語 Windows では 932）で読むので、
rem      実行される行に UTF-8 の日本語があると、行が途中で切れて誤動作する。
rem    - 文字コードは UTF-8（BOM なし）、改行は CRLF で保存する。
rem    - フォルダ名に日本語が入るので、パスは %~dp0 からだけ作る。
rem      結果のファイルの名前も日本語なので、開くのは virtual.py の --open に任せる。
rem    - if ( ... ) の塊の中の %VAR% は、塊を実行する前に展開されてしまう。
rem      そのため、下の uv 探しは塊を使わずに書いている。
rem ===========================================================================
:main

cd /d "%~dp0"
set "PROJECT=%~dp0..\.."

where uv >nul 2>&1
if not errorlevel 1 set "UV=uv"
if not errorlevel 1 goto :run

set "UV=%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
if exist "%UV%" goto :run

echo [ERROR] uv was not found. Install uv or put it on PATH.
echo         Looked for: %UV%
goto :failed

:run
"%UV%" sync --quiet --project "%PROJECT%"
if errorlevel 1 (
    echo [ERROR] "uv sync" failed.
    goto :failed
)

set PYTHONIOENCODING=utf-8
"%UV%" run --project "%PROJECT%" python virtual.py --open %*
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
pause
exit /b 1
