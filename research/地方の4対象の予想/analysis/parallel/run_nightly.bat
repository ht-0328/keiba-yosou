@echo off
goto :main
rem ===========================================================================
rem  keiba-yosou - 地方の4対象の予想の並行記録を、今日のレースまで進める（毎晩のタスク用）。
rem
rem    ダブルクリック            : 今すぐ1回流す（終わったら、キーを押すまで窓を閉じない）。
rem    run_nightly.bat --task    : タスクスケジューラから動かす形（終わっても待たない）。
rem                                register_nightly_task.bat がこの形で登録する。
rem
rem  流すのは run.py --fetch --go --wait 90 --log --after。
rem    - 本番の通知・購入・元DB には触れない。馬券は買わない・投稿もしない（記録だけ）。
rem    - 通知や取り込みが動いていたら 90 分まで待ち、それでも動いていたら何もせずに終わる。
rem    - 足りない発走前のオッズは、その場で取る（取れなかったレースは残して進む）。
rem    - パソコンを切っていた日の分は、次に流した回がまとめて記録する。
rem    - 並行記録が完了したら、券種の担当の c18・c19・c20 を続けて流す（どれかが失敗しても、並行記録は完了のまま）。
rem    - 出力は reports の「並行記録」の logs の run-(始めた日時).log、
rem      結果（完了・見送り・失敗と止まった段）は同じ場所の「実行の記録.csv」に残る。
rem
rem  .venv の python をそのまま使う（uv sync はしない。同じ .venv でほかの計算が
rem  動いていても、中身を変えないため）。
rem
rem  このファイルの決まり:
rem    - 日本語は、上の goto :main と下の :main の間（このコメントの中）にだけ書く。
rem      cmd.exe は bat をコンソールのコードページ（日本語 Windows では 932）で読むので、
rem      実行される行に UTF-8 の日本語があると、行が途中で切れて別のコマンドとして実行される。
rem    - 文字コードは UTF-8（BOM なし）、改行は CRLF で保存する。
rem    - フォルダ名に日本語が入るので、パスは %~dp0 からだけ作る。
rem ===========================================================================
:main

set "NOPAUSE="
if "%~1"=="--task" set "NOPAUSE=1"
cd /d "%~dp0..\..\..\.."
set "PYTHON=%CD%\.venv\Scripts\python.exe"
if exist "%PYTHON%" goto :run

echo [ERROR] .venv was not found. Run "uv sync" in the project folder first.
echo         Looked for: %PYTHON%
goto :failed

:run
set PYTHONUTF8=1
"%PYTHON%" -u -W ignore "%~dp0run.py" --fetch --go --wait 90 --log --after
if errorlevel 1 goto :failed
if not defined NOPAUSE pause
exit /b 0

:failed
echo.
echo [ERROR] The run did not finish. See the newest run-*.log in the logs folder.
if not defined NOPAUSE pause
exit /b 1
