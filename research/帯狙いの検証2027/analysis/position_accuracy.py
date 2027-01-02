"""3連単の着順（1着・2着・3着）ごとに、予想の当たり方を数える（依頼の「3連単の着順別の予測精度」）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .combo_year import ComboYear

#: 馬番の上限（表の列の数）と、確率の帯の区切り。
_MAX_HORSE = 32
_EDGES = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 1.0001)
_LABELS = ("〜2%", "2〜5%", "5〜10%", "10〜20%", "20〜35%", "35%〜")
POSITIONS = ("1着", "2着", "3着")


class PositionAccuracy:
    """組の確率を馬ごとに足し上げると、「その馬が k 着に来る確率」になる。これを実際の k 着の馬と比べる。

    - ``races``: レース × 着順の1行（実際に来た馬に付けていた確率 ``p``、その馬の確率の順位 ``rank``）。
    - ``cells``: 着順 × 確率の帯ごとの、馬の数・付けた確率の合計・実際に来た数（確率どおりに来ているか）。
    同着のレースは、払戻のいちばん大きい組の着順を実際の着順とする。
    """

    def races(self, year: ComboYear, probability: np.ndarray) -> pd.DataFrame:
        frames = []
        for position, (chance, actual) in enumerate(self._tables(year, probability)):
            mine = chance[np.arange(len(actual)), actual]
            frames.append(pd.DataFrame({"着順": POSITIONS[position], "p": mine, "rank": (chance > mine[:, None]).sum(axis=1) + 1}))
        return pd.concat(frames, ignore_index=True)

    def cells(self, year: ComboYear, probability: np.ndarray) -> pd.DataFrame:
        rows = []
        for position, (chance, actual) in enumerate(self._tables(year, probability)):
            came = np.zeros_like(chance, dtype=bool)
            came[np.arange(len(actual)), actual] = True
            runs = chance > 0
            band = np.searchsorted(_EDGES, chance[runs], side="right") - 1
            for at, label in enumerate(_LABELS):
                inside = band == at
                rows.append({"着順": POSITIONS[position], "確率の帯": label, "馬": int(inside.sum()),
                             "付けた確率の合計": float(chance[runs][inside].sum()), "来た数": int(came[runs][inside].sum())})
        return pd.DataFrame(rows)

    @staticmethod
    def _tables(year: ComboYear, probability: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """着順ごとの（レース × 馬番の確率の表, レースごとの実際の馬番）。当たりの組の無いレースは入れない。"""
        race = year.race_of_row()
        winners = np.array([year.starts[at] + int(np.argmax(year.payout[year.race_slice(at)])) for at in range(year.race_count)])
        settled = year.payout[winners] > 0
        tables = []
        for position in range(3):
            horse = year.h[:, position].astype(np.int64)
            chance = np.bincount(race * _MAX_HORSE + horse, weights=probability, minlength=year.race_count * _MAX_HORSE)
            tables.append((chance.reshape(year.race_count, _MAX_HORSE)[settled], year.h[winners[settled], position].astype(np.int64)))
        return tables
