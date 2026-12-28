"""本番（発走前の通知）のための計算の置き場と、守りの確かめ。このフォルダのどのファイルも、最初にこれを読み込む。

本番 = 決めた方式を、発走前に1レースずつ当てて、通知に載せる仕組み。並行記録と同じ部品を、別の置き場（reports/地方の4対象の予想/本番/作業）で動かす。
- 環境変数 LOCAL4_LIVE=1 と LOCAL4_PARALLEL=<終わりの日の次の日> の両方が要る（``environment`` が作る）。片方だけだと、研究の表や並行記録の表に書いてしまう。
- 朝の準備（prepare.py）は「今日」を終わりの日の次の日にして、表を前の日まで伸ばす。発走前の判断（decide.py）は「明日」を渡して、今日のレースを期間に入れる。
- 地方の元DB は、読み取り専用で開く（base.NV_COPY が元DB を指す）。通知の予想の段の中でだけ動かす（取り込みとぶつからない）。
"""

from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
for folder in (ANALYSIS / "notice", ANALYSIS / "pools", ANALYSIS, ANALYSIS / "parallel", HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

LIVE_ENV, END_ENV = "LOCAL4_LIVE", "LOCAL4_PARALLEL"
#: 使う形（決めた方式の何分前の形か）と、買う時刻（発走の何分前に通知が判断を始めるか）。並行記録の「届いた分・10 分前」と同じ組。
MODEL_MINUTES, BUY_MINUTES = 14, 10
#: 対象 → その対象の本番の部品（live_<名前>.py）。
MODULES = {"交流重賞": "live_graded", "高知ファイナル": "live_kochi", "ばんえい": "live_banei", "南関東": "live_south"}
#: 台帳と通知の記録での、方式の名前（決めた方式の形を、買う時刻に届いていたオッズで動かしたもの）。
METHOD = "決めた方式（届いた分）"


def next_day(day: str) -> str:
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def environment(end: str) -> dict[str, str]:
    """本番の計算を別のプロセスで動かすときの環境変数（``end`` は終わりの日の次の日）。"""
    return os.environ | {LIVE_ENV: "1", END_ENV: date.fromisoformat(end).isoformat(), "PYTHONUTF8": "1", "OMP_NUM_THREADS": "4"}


def enter(end: str) -> None:
    """このプロセスを本番の計算にする。研究の部品（base・common）を読み込む前に呼ぶ。"""
    if "base" in sys.modules or "common" in sys.modules:
        raise RuntimeError("本番の環境変数は、研究の部品を読み込む前に入れます")
    os.environ[LIVE_ENV], os.environ[END_ENV] = "1", date.fromisoformat(end).isoformat()


def must_be_live() -> str:
    """本番の計算として起動されているかを確かめ、終わりの日の次の日を返す。"""
    import base
    import common

    if not common.live_run() or not base.PARALLEL_END or base.REPORTS != common.PARALLEL_WORK or base.REPORTS.parent.name != "本番":
        raise SystemExit("環境変数 LOCAL4_LIVE と LOCAL4_PARALLEL が要ります（prepare.py か decide.py から流してください）")
    return base.PARALLEL_END
