"""1〜3番人気の支持（人気がどれだけ割れているか）。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .late_columns import ODDS_NOW, POPULARITY

#: 人気馬の範囲（1〜3番人気）。
FAVORITES = 3


@dataclass(frozen=True)
class FavoriteShare:
    """単勝オッズから出した勝つ割合（1 ÷ オッズ を、レースの中で合計 1 にそろえた値）の、1〜3番人気の合計。小さいほど人気が割れている。
    同じオッズで並んだ馬は同じ人気なので、3番人気が2頭いれば4頭ぶんを足す。"""

    favorites: int = FAVORITES

    def of(self, race: pd.DataFrame) -> float:
        """``race`` は人気順（``POPULARITY``）の付いた1レースぶんの表。"""
        inverse = 1.0 / race[ODDS_NOW].astype(float)
        return float(inverse[race[POPULARITY] <= self.favorites].sum() / inverse.sum())
