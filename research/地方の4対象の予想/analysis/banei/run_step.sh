#!/bin/bash
# 長い計算を順に流す（使い方: run_step.sh <記録の名前> <スクリプト> [引数…]）。記録は reports/地方の4対象の予想/banei/logs/ に残る。
cd "C:/Users/ht-03/workspace/keiba-yosou-worktree-local-rebuild" || exit 1
mkdir -p "reports/地方の4対象の予想/banei/logs"
name=$1; shift; script=$1; shift
PYTHONUTF8=1 OMP_NUM_THREADS=4 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/banei/$script" "$@" < /dev/null > "reports/地方の4対象の予想/banei/logs/$name.log" 2>&1
echo "$name 終わり（$?）"
