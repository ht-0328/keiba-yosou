"""研究「単勝の狙い馬」（◎ の単勝の回収率が線を超える選び方を探す）の置き場と、期間の区切り。

表と数字は全部 reports/地方の4対象の予想/単勝の探索/ に書く（Git 対象外）。4対象の研究の表（data/ と、対象ごとの data/）は読むだけで、書き換えない。
発走前のオッズは、取得済みの元ファイル（.rtd）から読む（元DB は使わない）。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE.parent / "notice", HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402

FOLDER = base.REPORTS / "単勝の探索"
#: 研究が持っていない年の、全場の先生（s04_teach_all.py が学んで置く）。
MODELS = FOLDER / "models"
#: 決めた方式の先生（south/teach.py が学んで置いたもの。読むだけ）。
SOUTH_MODELS = base.REPORTS / "south" / "data" / "models"
#: 抜き出す断面（発走の何分前に見えていたか）。買う時刻の候補（12・14・17・20）と、その前の動きを見るための時刻（30・60）。
OFFSETS = (12, 14, 17, 20, 30, 60)
#: 買う時刻（発走 14 分前の発表。通知が使える分）。
MINUTES = base.MAIN_MINUTES
#: 表を作る初日（発走前のオッズの元ファイルがそろっている日から）。対象外は、全競馬場の全レースがそろう 2024 年から。
FIRST = {base.SOUTH: "2022-01-01", base.KOCHI_FINAL: "2020-01-01", base.GRADED: "2020-01-01", base.OTHER: "2024-01-01"}
#: 数える期間。南関東の「作る・選ぶ・最後」は4対象の研究と同じ区切りで、その前の3つは、4対象の研究が成績を数えていなかった年。
PERIODS = {
    base.SOUTH: {"2022": ("2022-01-01", "2023-01-01"), "2023": ("2023-01-01", "2024-01-01"), "2024前": ("2024-01-01", "2024-07-01"),
                 "作る": ("2024-07-01", "2025-07-01"), "選ぶ": ("2025-07-01", "2026-04-01"), "最後": ("2026-04-01", "2026-12-28")},
    base.KOCHI_FINAL: {"2020〜21": ("2020-01-01", "2022-01-01"), "2022〜23": ("2022-01-01", "2024-01-01"), "2024前": ("2024-01-01", "2024-07-01"),
                       "選ぶ": ("2024-07-01", "2026-04-01"), "最後": ("2026-04-01", "2026-12-28")},
    base.OTHER: {"2024": ("2024-01-01", "2025-01-01"), "2025": ("2025-01-01", "2026-01-01"), "2026": ("2026-01-01", "2026-12-28")},
}
PERIODS[base.GRADED] = PERIODS[base.KOCHI_FINAL]


def folder(target: str) -> Path:
    """対象ごとの置き場（断面・馬の表・先生の値）。"""
    return FOLDER / target


def period_of(target: str, date: str) -> str:
    """その対象の、数える期間の名前（どれにも入らなければ空）。"""
    return next((name for name, (first, end) in PERIODS[target].items() if first <= date < end), "")
