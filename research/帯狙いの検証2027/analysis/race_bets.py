"""1レースの買い目（3連単の組の行と金額）と、3連単のほかの券の金額と払戻。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RaceBets:
    """``rows`` は年の組の表の行の番号、``stakes`` はその金額（円）。``chance`` は買い方が自分の確率で見た、買った組の当たる確率の合計
    （確率を使わない買い方は NaN）。``extra_cost``・``extra_payout`` は、単勝・複勝・馬単など3連単のほかの券の投資と払戻。"""

    rows: np.ndarray
    stakes: np.ndarray
    chance: float = float("nan")
    extra_cost: float = 0.0
    extra_payout: float = 0.0

    @classmethod
    def nothing(cls) -> RaceBets:
        return cls(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))

    @property
    def cost(self) -> float:
        return float(self.stakes.sum()) + self.extra_cost
