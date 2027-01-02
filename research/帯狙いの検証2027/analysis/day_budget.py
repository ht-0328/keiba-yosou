"""1日の上限の中で、レース番号の順に買う（docs/01 の 4）。"""

from __future__ import annotations

import pandas as pd

from .obi_rules import DAY_BUDGET_YEN


def within_day_budget(races: pd.DataFrame, budget: int = DAY_BUDGET_YEN) -> pd.DataFrame:
    """``races``（列 ``date``・``race_no``・``venue``・``cost``）を、開催日ごとにレース番号（同じなら競馬場コード）の順に見て、
    その日の残りで買えるレースだけを残す。残りが足りないレースは買わず、次のレースを見る。"""
    ordered = races[races["cost"] > 0].sort_values(["date", "race_no", "venue"])
    keep, spent, day = [], 0.0, None
    for date, cost in zip(ordered["date"].to_numpy(), ordered["cost"].to_numpy()):
        if date != day:
            day, spent = date, 0.0
        fits = spent + cost <= budget
        spent += cost if fits else 0.0
        keep.append(fits)
    return ordered[keep]
