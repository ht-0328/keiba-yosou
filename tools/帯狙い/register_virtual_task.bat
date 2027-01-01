@echo off
goto :main
rem ===========================================================================
rem  keiba-yosou - 帯狙いの仮想運用（実際には買わない）を、毎日自動で動かすタスクを登録する。
rem
rem    ダブルクリック                    : タスク「keiba-yosou-obi-virtual」を登録する（あれば置き換える）。
rem                                        毎日 21:45 に virtual_task.bat を、窓を出さずに動かす。
rem    register_virtual_task.bat 22:00  : 時刻を変える。
rem
rem  21:45 にしているのは、中央と地方の発走前の通知が終わったあとに元DB を読むため。
rem  開催の無い日は、記録するものが無いことを確かめてすぐ終わる。PC が登録した時刻に起きていなければ、
rem  次に起きたときに動く（そのとき中央の通知が動いていれば何もせず、次の回が直近14日の分を拾う）。
rem  1回の上限は 1 時間。解除は unregister_virtual_task.bat。登録の中身は「タスク スケジューラ」でも見られる。
rem  このタスクは、このフォルダの virtual_task.bat を指す。作業フォルダを移したら登録し直す。
rem
rem  このファイルの決まり:
rem    - 日本語は、上の goto :main と下の :main の間（このコメントの中）にだけ書く。
rem    - 文字コードは UTF-8（BOM なし）、改行は CRLF で保存する。
rem    - 日本語のパスは %~dp0 から環境変数に入れて PowerShell に渡す。
rem ===========================================================================
:main

cd /d "%~dp0"
set "TASK_AT=%~1"
if "%TASK_AT%"=="" set "TASK_AT=21:45"
set "RUN=%~dp0virtual_task.bat"
set "DIR=%~dp0"
set "TASK=keiba-yosou-obi-virtual"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$action = New-ScheduledTaskAction -Execute 'conhost.exe' -Argument ('--headless cmd.exe /c \"\"' + $env:RUN + '\"\"') -WorkingDirectory $env:DIR;" ^
  "$trigger = New-ScheduledTaskTrigger -Daily -At $env:TASK_AT;" ^
  "$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew;" ^
  "Register-ScheduledTask -TaskName $env:TASK -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null;" ^
  "Write-Host ('Registered: ' + $env:TASK + ' (daily at ' + $env:TASK_AT + ', virtual_task.bat)')"
if errorlevel 1 goto :failed
pause
exit /b 0

:failed
echo.
echo [ERROR] Could not register the task.
pause
exit /b 1
