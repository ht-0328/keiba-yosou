"""ばんえいの出走の表を写しから読む部品（最後の評価の期間は、門を開けたときだけ読める）。

読み替え（16進の負担重量・馬体重・馬場水分）は、今の道具（tools/ばんえいの予想）の部品をそのまま使う。
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import final_gate  # noqa: E402
import odds  # noqa: E402

FOLDER = base.REPORTS / "banei"
DATA = FOLDER / "data"
THREADS = 4


def end_of(period: str) -> str:
    """読んでよい最終日の次の日。"""
    if period == "最後":
        final_gate.check(base.BANEI)
        return base.PERIODS[base.BANEI]["最後"][1]
    return base.FINAL_FROM


def confirmed(period: str = "作る＋選ぶ") -> pd.DataFrame:
    """確定した出走の全部（2016 年から、その期間の終わりまで）。発走後に分かる列も入っている。"""
    from ばんえいの予想.banei_runs_repository import BaneiRunsRepository

    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute(f"SET threads={THREADS}; SET memory_limit='4GB'")
    table = BaneiRunsRepository(con).confirmed()
    con.close()
    return table[table["ymd"] < end_of(period).replace("-", "")].reset_index(drop=True)


def visible(period: str, minutes: int) -> pd.DataFrame:
    """発走 ``minutes`` 分前に売っていた馬（race_id・horse_no・win・place_low・place_high）。"""
    return odds.live(base.BANEI, period, minutes)[0]


def quarters(first: str, end: str) -> list[tuple[str, str]]:
    """学び直しの区切り（3か月ごと）。(初日, 次の区切りの初日)"""
    edges = [f"{year}-{month:02d}-01" for year in range(int(first[:4]), int(end[:4]) + 2) for month in (1, 4, 7, 10)]
    inside = [edge for edge in edges if first <= edge < end]
    return list(zip(inside, [*inside[1:], end]))
