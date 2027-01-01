"""レースの中で1つの組が当たる、条件付きロジットの当てはめ（材料はいくつでもよい）。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class ConditionalLogit:
    """組の確率 ∝ exp(材料 · 重み)。重みは、当たった組の対数尤度が最大になるように決める（``l2`` は重みを 0 に寄せる罰。数1つか、重みごとの並び）。

    ``features`` は（行, 材料の数）、``winners`` は行ごとの当たり、``starts`` はレースごとの最初の行（最後に行の総数を付けない）。
    """

    def __init__(self, l2: float | np.ndarray = 0.0) -> None:
        self._l2 = np.asarray(l2, dtype=np.float64)

    def fit(self, features: np.ndarray, winners: np.ndarray, starts: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
        first = np.zeros(features.shape[1]) if start is None else np.asarray(start, dtype=np.float64)
        result = minimize(self._loss, first, args=(features, winners, starts), jac=True, method="L-BFGS-B")
        return result.x

    def _loss(self, weights: np.ndarray, features: np.ndarray, winners: np.ndarray, starts: np.ndarray) -> tuple[float, np.ndarray]:
        probability, log_total, score = race_softmax(features, weights, starts)
        per_race = np.add.reduceat(winners.astype(np.float64), starts)
        won = winners.sum()
        loss = -(score[winners].sum() - (log_total * per_race).sum()) / won + float((self._l2 * weights * weights).sum())
        expected = np.add.reduceat(features * probability[:, None], starts, axis=0)
        gradient = -(features[winners].sum(axis=0) - (expected * per_race[:, None]).sum(axis=0)) / won + 2.0 * self._l2 * weights
        return float(loss), gradient

    @staticmethod
    def probability(features: np.ndarray, weights: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """重みから、レースごとに合計 1 の組の確率を作る。"""
        return race_softmax(features, np.asarray(weights, dtype=np.float64), starts)[0]


def race_softmax(features: np.ndarray, weights: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """（レースごとに合計 1 の確率, レースごとの合計の対数, 行ごとの点数）。"""
    score = features @ weights
    sizes = np.diff(np.append(starts, len(score)))
    top = np.maximum.reduceat(score, starts)
    shifted = np.exp(score - np.repeat(top, sizes))
    total = np.add.reduceat(shifted, starts)
    return shifted / np.repeat(total, sizes), np.log(total) + top, score
