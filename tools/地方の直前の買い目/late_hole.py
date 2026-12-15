"""穴の候補（☆ を付ける馬の候補）の決まり。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .late_columns import FREE_RANK, MARKET_TOP3, POPULARITY, TOP3_MODEL

#: 人気馬（1〜3番人気）を除く、4番人気以下。
POPULARITY_FROM = 4
#: 当日の予想の 3着以内の確率が、同じオッズの馬が実際に来た率よりこの値以上高い（0.03 = 3ポイント高い）。
GAP = 0.03
#: 見立て（オッズを使わない出馬表の時点の予想）の 3着以内の順位がこの順位以内。
FREE_RANK_LINE = 3


@dataclass(frozen=True)
class LateHole:
    """人気は無いが、当日の予想も見立ても「オッズより来る」と見ている馬。同じオッズの馬より 3着以内に来るが、複勝で元が取れるほどではないので、
    印（☆）で知らせるだけで、買い目の軸にはしない。"""

    popularity_from: int = POPULARITY_FROM
    gap: float = GAP
    free_rank: int = FREE_RANK_LINE

    def mask(self, race: pd.DataFrame) -> pd.Series:
        return (race[POPULARITY] >= self.popularity_from) & (race[TOP3_MODEL] - race[MARKET_TOP3] >= self.gap) & (race[FREE_RANK] <= self.free_rank)
