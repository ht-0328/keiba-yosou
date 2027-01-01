"""年ごとに、その年より前のレースで重みを決めて、その年のレースに当てる（条件付きロジット）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conditional_logit import ConditionalLogit


@dataclass(frozen=True)
class ForwardResult:
    """``probability``: 行ごとの確率（レースで合計 1。当てる年でない行は NaN）。``extra``: 市場の項（先頭の材料）を除いた点数の合計。

    ``weights``: 当てる年 → 決めた重み。
    """

    probability: np.ndarray
    extra: np.ndarray
    weights: dict[int, np.ndarray]


def race_starts(race_ids: np.ndarray) -> np.ndarray:
    """レースごとの最初の行（行はレースごとにまとまって並んでいること）。"""
    return np.flatnonzero(np.append(True, race_ids[1:] != race_ids[:-1]))


def forward_fit(features: np.ndarray, won: np.ndarray, race_ids: np.ndarray, years: np.ndarray, test_years: tuple[int, ...],
                penalty: float | np.ndarray = 0.0) -> ForwardResult:
    """``features`` の先頭の列は市場の確率の対数。当てる年ごとに、それより前の年の行だけで重みを決める。"""
    probability = np.full(len(won), np.nan)
    extra = np.full(len(won), np.nan)
    weights = {}
    first = np.append(1.0, np.zeros(features.shape[1] - 1))
    for test_year in test_years:
        train, test = years < test_year, years == test_year
        fitted = ConditionalLogit(penalty).fit(features[train], won[train], race_starts(race_ids[train]), first)
        probability[test] = ConditionalLogit.probability(features[test], fitted, race_starts(race_ids[test]))
        extra[test] = features[test][:, 1:] @ fitted[1:]
        weights[test_year] = fitted
    return ForwardResult(probability, extra, weights)
