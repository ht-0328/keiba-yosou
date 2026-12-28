@echo off
goto :main
rem ===========================================================================
rem  keiba-yosou - 並行記録を毎晩自動で流すタスクを登録する。
rem
rem    ダブルクリック                     : タスク「keiba-yosou-local4-parallel」を、
rem                                         毎日 22:20 に run_nightly.bat --task で登録する。
rem    register_nightly_task.bat 22:40    : 時刻を変える。
rem
rem  22:20 は、地方の通知がその日の最後のレースを終えたあとの時刻。
rem  パソコンを切っていて流れなかった回は、あとからさかのぼって流さない（朝に動くと
rem  通知の準備と重なるため）。流さなかった日の分は、次の夜の回がまとめて記録する。
rem  電池で動いていても始めて、最後まで流す。前の回が動いていたら、新しい回は始めない。
rem  窓は出さない（conhost.exe --headless から run_nightly.bat を起動する）。
rem  6 時間たっても終わらなければ打ち切る（次の朝の通知と重ねないため）。
rem
rem  解除は unregister_nightly_task.bat。
rem  作業フォルダ（worktree）を消したり移したりしたら、登録し直す（タスクは
rem  run_nightly.bat の場所を覚えている）。
rem
rem  このファイルの決まり:
rem    - 日本語は、上の goto :main と下の :main の間（このコメントの中）にだけ書く。
rem      cmd.exe は bat をコンソールのコードページ（日本語 Windows では 932）で読むので、
rem      実行される行に UTF-8 の日本語があると、行が途中で切れて別のコマンドとして実行される。
rem    - 文字コードは UTF-8（BOM なし）、改行は CRLF で保存する。
rem    - フォルダ名に日本語が入るので、パスは %~dp0 からだけ作る。
rem ===========================================================================
:main

cd /d "%~dp0"
set "AT=%~1"
if "%AT%"=="" set "AT=22:20"
set "TASK=keiba-yosou-local4-parallel"
set "RUN=%~dp0run_nightly.bat"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$action = New-ScheduledTaskAction -Execute 'conhost.exe' -Argument ('--headless cmd.exe /c \"\"' + $env:RUN + '\" --task\"');" ^
  "$trigger = New-ScheduledTaskTrigger -Daily -At $env:AT;" ^
  "$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 6) -MultipleInstances IgnoreNew;" ^
  "Register-ScheduledTask -TaskName $env:TASK -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null;" ^
  "Write-Host ('Registered: ' + $env:TASK + ' (daily at ' + $env:AT + ', run_nightly.bat --task)')"
if errorlevel 1 goto :failed
pause
exit /b 0

:failed
echo.
echo [ERROR] Could not register the task.
pause
exit /b 1
