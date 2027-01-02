"""レースの中の確率の並び（例: 確定の単勝の市場）を、材料から言い当てる当てはめ（正解が 0 か 1 でなく、確率の並び）。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .conditional_logit import race_softmax


class MarketForecastLogit:
    """見立ての確率 ∝ exp(材料 · 重み)。重みは、正解の確率の並びとの交差エントロピー（レースの平均）が最小になるように決める。

    ``features`` は（行, 材料の数）、``target`` は行ごとの正解の確率（レースで合計 1）、``starts`` はレースごとの最初の行。
    """

    def fit(self, features: np.ndarray, target: np.ndarray, starts: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
        first = np.zeros(features.shape[1]) if start is None else np.asarray(start, dtype=np.float64)
        return minimize(self._loss, first, args=(features, target, starts), jac=True, method="L-BFGS-B").x

    def _loss(self, weights: np.ndarray, features: np.ndarray, target: np.ndarray, starts: np.ndarray) -> tuple[float, np.ndarray]:
        probability, log_total, score = race_softmax(features, weights, starts)
        sizes = np.diff(np.append(starts, len(score)))
        loss = -float((target * (score - np.repeat(log_total, sizes))).sum()) / len(starts)
        gradient = ((probability - target)[:, None] * features).sum(axis=0) / len(starts)
        return loss, gradient

    @staticmethod
    def probability(features: np.ndarray, weights: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """重みから、レースごとに合計 1 の見立ての確率を作る。"""
        return race_softmax(features, np.asarray(weights, dtype=np.float64), starts)[0]
