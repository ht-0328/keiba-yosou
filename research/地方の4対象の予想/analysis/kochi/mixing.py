"""予想と、締め切りの市場（確定オッズの割合）の当たり具合を、券種ごとに比べる部品。測るためだけに使う（確定オッズは、買う時刻には分からない）。

- 差: 当たった組に付けていた確率の対数の、1レースあたりの差（予想 − 市場）。プラスなら予想の勝ち。
- いちばん合う混ぜ方: 「市場 + w ×（予想 − 市場）」の w。0 なら市場だけ、1 なら予想だけが正しい。
"""

from __future__ import annotations

import cases as case_table
import here  # noqa: F401
import numpy as np
import pandas as pd
import seen_periods
import tally
from cases import Case

SCOPES = (*seen_periods.PERIODS, "全部")
#: 順番を問わない券種の表は、同じ組が何回も出てくる。
REPEATS = {"馬連": 2, "ワイド": 2, "3連複": 6}
MIXES = np.arange(-0.5, 2.01, 0.05)
WITHIN = 1.92               # 95%の幅になる、対数の差
HEAD = ["券種", *SCOPES, "いちばん合う混ぜ方"]


def logs(table: list[Case], ticket: str) -> pd.DataFrame:
    """1レース1行: race_id・期間・差・混ぜ方ごとの対数（列は ``MIXES`` の番号）。当たった組が市場の表に無いレースは入れない。"""
    rows = []
    for case in table:
        mine, close, hit = tally.forecast(case, ticket), case_table.close_chance(case, ticket), case.paid[ticket] > 0
        hit = np.triu(hit) if ticket == "枠連" else hit
        if not hit.any() or not (close[hit] > 0).all():
            continue
        p, q, times = mine[hit], close[hit], REPEATS.get(ticket, 1)
        rows.append([case.view.race_id, case.period, np.log(p / q).sum() / times, *[np.log(np.clip(q + mix * (p - q), 1e-9, None)).sum() / times for mix in MIXES]])
    return pd.DataFrame(rows, columns=["race_id", "期間", "差", *range(len(MIXES))])


def within(rows: pd.DataFrame, scope: str) -> pd.DataFrame:
    return rows if scope == "全部" else rows[rows["期間"] == scope]


def best(rows: pd.DataFrame, scope: str = "全部") -> tuple[float, float, float]:
    """いちばん合う混ぜ方と、その95%の幅。"""
    total = within(rows, scope)[list(range(len(MIXES)))].sum().to_numpy(float)
    near = MIXES[total >= total.max() - WITHIN]
    return float(MIXES[total.argmax()]), float(near.min()), float(near.max())


def told(part: pd.Series) -> str:
    """1レースあたりの平均（誤差の何倍か）。"""
    return f"{part.mean():+.3f}（{part.mean() / part.sem():+.1f}）"


def against_market(table: list[Case]) -> list[list[str]]:
    """券種ごとの、予想と締め切りの市場の差と、いちばん合う混ぜ方。"""
    lines = []
    for ticket in case_table.TICKETS:
        rows = logs(table, ticket)
        middle, low, high = best(rows)
        lines.append([ticket, *[told(within(rows, scope)["差"]) for scope in SCOPES], f"{middle:.2f}（{low:.2f}〜{high:.2f}）"])
    return lines
