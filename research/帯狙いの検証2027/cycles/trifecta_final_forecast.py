"""発走10分前の全部の券種の板から、確定の3連単のオッズを見立てる式と、見立ての外れ方（帯に届く確率）。

式: log 確定 = b0 + b1×log 3連単の板 + b2×3連複の板との差 + b3×馬単の板との差 + b4×馬連の板との差 + b5×単勝の板との差 + b6×log 頭数。
差は ``combo_pool_gaps.pool_gaps``（同じ出来事に、ほかの券種の板が付けた確率 ÷ 3連単の板を足し合わせた確率、の対数）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analysis.obi_rules import OBI_YEN, RACE_BUDGET_YEN, UNIT_YEN

#: 外れ方をまとめる、見立てのオッズの帯の境目。
BANDS = (0.0, 100.0, 150.0, 250.0, 400.0, 700.0, 1000.0, 2000.0, 4000.0, np.inf)
#: 外れ方の分布を持つ点の数と、買える金額の並び。
_POINTS = 401
STAKES = np.arange(UNIT_YEN, RACE_BUDGET_YEN + UNIT_YEN, UNIT_YEN, dtype=np.float64)


@dataclass(frozen=True)
class TrifectaFinalForecast:
    """``weights``: 式の重み（``None`` なら、3連単の板のオッズをそのまま見立てにする）。``misses``: 帯ごとの、log（確定 ÷ 見立て）の分布（小さい順の ``_POINTS`` 点）。"""

    weights: np.ndarray | None
    misses: np.ndarray

    @classmethod
    def fit(cls, materials: np.ndarray, board: np.ndarray, final: np.ndarray, chance: np.ndarray, inside: np.ndarray, use_formula: bool = True) -> TrifectaFinalForecast:
        """``inside`` の組で、式の重みと外れ方を決める。重み付けは、確定の市場の確率 ``chance``（当たる組の分布で見る）。"""
        weights = None
        if use_formula:
            root = np.sqrt(chance[inside])
            weights = np.linalg.lstsq(materials[inside] * root[:, None], np.log(final[inside]) * root, rcond=None)[0]
        forecast = np.exp(materials[inside] @ weights) if use_formula else board[inside]
        return cls(weights, _miss_points(np.log(final[inside] / forecast), forecast, chance[inside]))

    def odds(self, materials: np.ndarray, board: np.ndarray) -> np.ndarray:
        """確定のオッズの見立て。"""
        return board if self.weights is None else np.exp(materials @ self.weights)

    def reach(self, forecast: np.ndarray, stake: np.ndarray) -> np.ndarray:
        """見立てのオッズ ``forecast`` の組を ``stake`` 円買ったとき、確定の払戻が 100万円に届く確率。"""
        need = np.log(OBI_YEN / stake / forecast)
        band = np.digitize(forecast, BANDS[1:-1])
        below = np.empty(len(forecast))
        levels = np.linspace(0.0, 1.0, _POINTS)
        for index in np.unique(band):
            rows = band == index
            below[rows] = np.interp(need[rows], self.misses[index], levels, left=0.0, right=1.0)
        return 1.0 - below

    def best_stake(self, forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """組ごとに、（届く確率 ÷ 金額 がいちばん高い金額, その比）。"""
        stake, ratio = np.full(len(forecast), STAKES[-1]), np.zeros(len(forecast))
        for amount in STAKES:
            value = self.reach(forecast, np.full(len(forecast), amount)) / amount
            better = value > ratio
            stake[better], ratio[better] = amount, value[better]
        return stake, ratio


def _miss_points(miss: np.ndarray, forecast: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """帯ごとの、外れ方の分布の点（``chance`` で重み付けした分位点）。組の少ない帯は全部の組の分布を使う。"""
    band = np.digitize(forecast, BANDS[1:-1])
    return np.array([_quantiles(miss[band == index], chance[band == index]) if (band == index).sum() >= _POINTS else _quantiles(miss, chance)
                     for index in range(len(BANDS) - 1)])


def _quantiles(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    share = np.cumsum(weight[order])
    return np.interp(np.linspace(0.0, 1.0, _POINTS), share / share[-1], values[order])
