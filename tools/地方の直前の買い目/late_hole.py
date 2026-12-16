"""穴の候補（☆ を付ける馬の候補）の決まり。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .late_columns import MARKET_TOP3, POPULARITY, TOP3_MODEL

#: 5番人気以下。
POPULARITY_FROM = 5
#: 当日の予想の 3着以内の確率が、同じオッズの馬が実際に来た率よりこの値以上高い（0.03 = 3ポイント高い）。
GAP = 0.03


@dataclass(frozen=True)
class LateHole:
    """人気は無いが、当日の予想が「オッズより来る」と見ている馬。同じオッズの馬より 3着以内に来るが、複勝で元が取れるほどではないので、
    印（☆）で知らせるだけで、買い目には入れない。確率の無い馬は候補にしない（比べられない）。"""

    popularity_from: int = POPULARITY_FROM
    gap: float = GAP

    def mask(self, race: pd.DataFrame) -> pd.Series:
        return (race[POPULARITY] >= self.popularity_from) & (race[TOP3_MODEL] - race[MARKET_TOP3] >= self.gap)
