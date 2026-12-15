"""消（危険な人気馬）の決まり。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .late_columns import FREE_RANK, MARKET_TOP3, POPULARITY, TOP3_MODEL

#: 人気馬の範囲（1〜3番人気）。
FAVORITES = 3
#: 当日の予想の 3着以内の確率が、同じオッズの馬が実際に来た率よりこの値以上低い（−0.05 = 5ポイント低い）。
GAP = -0.05
#: 見立て（オッズを使わない出馬表の時点の予想）の 3着以内の順位がこの順位以下。
FREE_RANK_LINE = 5


@dataclass(frozen=True)
class LateDanger:
    """人気馬で、当日の予想も見立ても「オッズほどは来ない」と見ている馬。印にも買い目にも入れない。
    確率や見立ての無い馬は 消 にしない（比べられない）。"""

    favorites: int = FAVORITES
    gap: float = GAP
    free_rank: int = FREE_RANK_LINE

    def mask(self, race: pd.DataFrame) -> pd.Series:
        """``race`` は1レースぶん（何レースぶんでもよい）の表。消 の行が真。"""
        return (race[POPULARITY] <= self.favorites) & (race[TOP3_MODEL] - race[MARKET_TOP3] <= self.gap) & (race[FREE_RANK] >= self.free_rank)
