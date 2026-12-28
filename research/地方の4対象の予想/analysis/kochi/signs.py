"""並行記録で、案の良し悪しがどれくらいのレース数で見えてくるかを数える部品。

- 割安3頭が、締め切りの市場の見込みより多く来ているか（勝ち・3着以内）。買い方によらず、予想に力があるかだけを見る。
- 回収率が 100% と 110% のどちらかを見分けるのに要るレース数。

どちらも「ずれが誤差の2倍になるレース数」で比べる。
"""

from __future__ import annotations

import cases as case_table
import few_horses
import here  # noqa: F401
import numpy as np
import pandas as pd
import seen_periods
from cases import Case

YEAR = 100               # 高知ファイナルの1年のレース数の目安
APART, SURE = 0.10, 2.0
HEAD = ["見るもの", *seen_periods.PERIODS, "3期間の合計", f"{YEAR} レースでの誤差の2倍の幅", "ずれが誤差の2倍になるレース数"]


def horses(table: list[Case]) -> pd.DataFrame:
    """割安3頭の1頭ずつの、結果と締め切りの市場の見込み。"""
    rows = []
    for case in table:
        if case.finish is None:
            continue
        close = case_table.close_chance(case, "3連単")
        first, inside = close.sum(axis=(1, 2)), close.sum(axis=(1, 2)) + close.sum(axis=(0, 2)) + close.sum(axis=(0, 1))
        rows += [(case.period, at == case.finish[0], first[at], at in case.finish, inside[at]) for at in few_horses.cheap_order(case.view)[:3]]
    return pd.DataFrame(rows, columns=["period", "勝ち", "勝ちの見込み", "3着以内", "3着以内の見込み"])


def horse_lines(table: list[Case]) -> list[list[str]]:
    data, out = horses(table), []
    for name in ("勝ち", "3着以内"):
        parts = [data[data["period"] == period] for period in seen_periods.PERIODS] + [data]
        ratios = [part[name].sum() / part[f"{name}の見込み"].sum() for part in parts]
        hope = data[f"{name}の見込み"]
        per_race = 3 * hope.mean()
        error = np.sqrt(3 * (hope * (1 - hope)).mean()) / per_race          # 1レースあたりの、比の誤差
        needed = (SURE * error / abs(ratios[-1] - 1)) ** 2
        out.append([f"割安3頭の{name} ÷ 締め切りの市場の見込み", *[f"{ratio:.2f}" for ratio in ratios], f"±{SURE * error / np.sqrt(YEAR):.2f}", f"約 {needed:,.0f}（{ratios[-1]:.2f} が本物なら）"])
    return out


def rate_lines(races: dict[str, pd.DataFrame]) -> list[list[str]]:
    """方式ごとの、回収率 100% と 110% を見分けるのに要るレース数（もう見た期間のぶれから）。"""
    out = []
    for name, some in races.items():
        some = some[some["stake"] > 0]
        rate = some["back"].sum() / some["stake"].sum()
        error = (some["back"] - rate * some["stake"]).std() / some["stake"].mean()
        by = [some[some["period"] == period] for period in seen_periods.PERIODS]
        out.append([f"{name}の回収率", *[f"{part['back'].sum() / part['stake'].sum():.0%}" for part in by], f"{rate:.0%}", f"±{SURE * error / np.sqrt(YEAR):.0%}", f"約 {(SURE * error / APART) ** 2:,.0f}（100% と 110% を見分ける）"])
    return out
