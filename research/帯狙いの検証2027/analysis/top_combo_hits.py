"""組の確率の高い順に N組を見たとき、当たりの組が入っている割合（docs/01 の 5 の 5番）。"""

from __future__ import annotations

import numpy as np

from .combo_year import ComboYear

#: 見る組の数。
COUNTS = (1, 6, 30, 100, 300)


class TopComboHits:
    """1年の全レースで、``probability`` の高い順の上位 N組に当たりの組が入ったレースの数を数える（同着は1つでも入れば当たり）。"""

    def count(self, year: ComboYear, probability: np.ndarray) -> dict[int, int]:
        hits = dict.fromkeys(COUNTS, 0)
        for at in range(year.race_count):
            part = year.race_slice(at)
            chance, won = probability[part], year.payout[part] > 0
            if not won.any():
                continue
            # 当たりの組より確率の高い組の数 = 当たりの組の順位 − 1。
            better = int((chance > chance[won].max()).sum())
            for size in COUNTS:
                hits[size] += better < size
        return hits
