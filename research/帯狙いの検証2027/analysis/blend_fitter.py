"""合わせた確率の重みを、1年ぶんの組の表から推定する（レースの中で1つの組が当たる、条件付きロジット）。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .combo_year import ComboYear

#: 対数を取る前の下限。
_FLOOR = 1e-12


class BlendFitter:
    """組の確率 ∝ exp(a·log 市場 + b·log 予想の Harville + c·比の対数) の重み（a, b, c）を、当たった組の対数尤度が最大になるように決める。"""

    def fit(self, year: ComboYear) -> np.ndarray:
        features = blend_features(year)
        winners = year.payout > 0
        starts = year.starts[:-1]
        result = minimize(self._loss, np.array([1.0, 0.0, 0.0]), args=(features, winners, starts), jac=True, method="L-BFGS-B")
        return result.x

    @staticmethod
    def _loss(weights: np.ndarray, features: np.ndarray, winners: np.ndarray, starts: np.ndarray) -> tuple[float, np.ndarray]:
        score = features @ weights
        top = np.maximum.reduceat(score, starts)
        sizes = np.diff(np.append(starts, len(score)))
        shifted = np.exp(score - np.repeat(top, sizes))
        total = np.add.reduceat(shifted, starts)
        log_total = np.log(total) + top
        won = winners.sum()
        loss = -(score[winners].sum() - (log_total * np.add.reduceat(winners.astype(np.float64), starts)).sum()) / won
        probability = shifted / np.repeat(total, sizes)
        expected = np.add.reduceat(features * probability[:, None], starts, axis=0)
        weight = np.add.reduceat(winners.astype(np.float64), starts)
        gradient = -(features[winners].sum(axis=0) - (expected * weight[:, None]).sum(axis=0)) / won
        return float(loss), gradient


def blend_features(year: ComboYear) -> np.ndarray:
    """重みを掛ける3つの材料（市場の確率の対数・予想の Harville の対数・比の対数）。形は（行, 3）。"""
    return np.column_stack([
        np.log(np.maximum(year.q.astype(np.float64), _FLOOR)),
        np.log(np.maximum(year.hv.astype(np.float64), _FLOOR)),
        year.lr.astype(np.float64),
    ])


def blend_probability(year: ComboYear, weights: np.ndarray) -> np.ndarray:
    """重みから、レースごとに合計 1 の組の確率を作る。"""
    score = blend_features(year) @ np.asarray(weights, dtype=np.float64)
    starts = year.starts[:-1]
    sizes = np.diff(year.starts)
    shifted = np.exp(score - np.repeat(np.maximum.reduceat(score, starts), sizes))
    return shifted / np.repeat(np.add.reduceat(shifted, starts), sizes)
