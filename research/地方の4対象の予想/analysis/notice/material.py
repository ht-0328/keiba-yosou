"""1レースの判断と、通知に載せる馬ごとの値（人気・オッズ・確率）。対象ごとのつなぎ（sheet_<対象>.py）が作り、race_facts.py が馬名などを足す。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import pandas as pd

import decision

#: 買う時刻に見えていない値は NaN のまま渡す（作った値で埋めない）。
COLUMNS = ("horse_no", "rank", "odds", "p_win", "p_top2", "p_top3")


@dataclass(frozen=True)
class Material:
    decision: decision.Decision
    horses: pd.DataFrame                       # COLUMNS の列。走る馬だけ
    sold: Collection[str]

    def __post_init__(self) -> None:
        missing = set(COLUMNS) - set(self.horses.columns)
        if missing:
            raise ValueError(f"馬の値に足りない列: {sorted(missing)}")
