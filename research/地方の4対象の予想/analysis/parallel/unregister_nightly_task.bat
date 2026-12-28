@echo off
goto :main
rem ===========================================================================
rem  keiba-yosou - 並行記録を毎晩自動で流すタスクを解除する。
rem
rem    ダブルクリック : register_nightly_task.bat が登録した
rem                     タスク「keiba-yosou-local4-parallel」を消す。
rem
rem  いま流れている回は止めない。記録（台帳・成績・実行の記録）は消さない。
rem
rem  このファイルの決まり:
rem    - 日本語は、上の goto :main と下の :main の間（このコメントの中）にだけ書く。
rem      cmd.exe は bat をコンソールのコードページ（日本語 Windows では 932）で読むので、
rem      実行される行に UTF-8 の日本語があると、行が途中で切れて別のコマンドとして実行される。
rem    - 文字コードは UTF-8（BOM なし）、改行は CRLF で保存する。
rem    - フォルダ名に日本語が入るので、パスは %~dp0 からだけ作る。
rem ===========================================================================
:main

schtasks /Delete /TN keiba-yosou-local4-parallel /F
pause
exit /b 0
