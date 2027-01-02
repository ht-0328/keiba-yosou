@echo off
goto :main
rem ===========================================================================
rem  keiba-yosou - 帯狙いの仮想運用を毎日動かすタスク「keiba-yosou-obi-virtual」を解除する。
rem  記録（reports の 帯狙い/2027検証/仮想運用）は消さない。
rem
rem  このファイルの決まり:
rem    - 日本語は、上の goto :main と下の :main の間（このコメントの中）にだけ書く。
rem    - 文字コードは UTF-8（BOM なし）、改行は CRLF で保存する。
rem ===========================================================================
:main

schtasks /Delete /TN keiba-yosou-obi-virtual /F
pause
