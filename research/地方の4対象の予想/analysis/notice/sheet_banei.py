"""ばんえいの判断と材料（banei/strategy.py に渡す馬の表）を、通知の Material にする。"""

from __future__ import annotations

import sys
from collections.abc import Collection
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "banei"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import stage2  # noqa: E402
from material import Material  # noqa: E402


def horses_of(part: pd.DataFrame) -> pd.DataFrame:
    """``part`` は1レースの馬の表。オッズの無いレースの win は NaN のまま。"""
    order = stage2.order_of(part)
    first, second, third = order.sum(axis=(1, 2)), order.sum(axis=(0, 2)), order.sum(axis=(0, 1))
    return pd.DataFrame({"horse_no": part["horse_no"].astype(int).to_numpy(), "rank": part["win"].rank(method="first").to_numpy(), "odds": part["win"].to_numpy(float),
                         "p_win": first, "p_top2": first + second, "p_top3": first + second + third})


def material(part: pd.DataFrame, made: decision.Decision, sold: Collection[str]) -> Material:
    return Material(made, horses_of(part), sold)


def collect(period: str) -> list[Material]:
    """保存済みの予想から、期間の全レースの判断。"""
    import backtest
    import money
    import n24_chosen
    import pipeline

    book, backup, (horses, table) = money.Book.read(), pipeline.blind_backup("作る＋選ぶ", n24_chosen.SEEDS), n24_chosen.tables(base.MAIN_MINUTES)
    made, missing = backtest.decisions(period, horses, table, book, backup=backup)
    print("予想できないレース", len(missing), flush=True)
    whole = pd.concat([horses, backup[0][~backup[0]["race_id"].isin(set(horses["race_id"]))]], ignore_index=True)
    parts = dict(list(whole.groupby("race_id")))
    sold = book.sold[book.sold["sold"] == 1].groupby("race_id")["ticket"].agg(set)
    return [material(parts[one.race_id], one, sold[one.race_id]) for one in made]
