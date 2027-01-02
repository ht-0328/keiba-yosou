"""系統ごとの倍率を、年ごとの重み（条件付きロジット）で重ねて、馬ごとの確率と点数にする。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common_table import EXTRA_FIRST
from .conditional_logit import ConditionalLogit
from .forward_weights import forward_fit, race_starts

#: 重みを年ごとに決めて当てる年（2026年は9月まで。10月から先は、2021年〜2026年9月で決めた固定の重み）。
FORWARD_YEARS = (2021, 2022, 2023, 2024, 2025, 2026)


@dataclass(frozen=True)
class StackedScore:
    """``probability``: 馬ごとの確率（レースで合計 1）。``extra``: 市場の項を除いた点数。``weights``: 10月から先に使う固定の重み（先頭は市場）。"""

    probability: np.ndarray
    extra: np.ndarray
    weights: np.ndarray


def stack_forward(frame: pd.DataFrame, columns: list[str]) -> StackedScore:
    """``frame`` はレース・馬番の順（``complete_races`` の並び）。``columns`` は重ねる列（倍率の対数など）。市場は ``q_final``。

    2026年9月までの行は、当てる年より前の年だけで重みを決める。10月から先（短い表の行）は、2021年〜2026年9月で決めた重みを固定して当てる。
    """
    late = frame["date"].to_numpy() >= EXTRA_FIRST
    years, won, race_ids = frame["date"].dt.year.to_numpy(), frame["won"].to_numpy(), frame["race_id"].to_numpy()
    stacked = np.column_stack([np.log(frame["q_final"].to_numpy()), frame[columns].to_numpy()])
    fit = ~late & (years >= FORWARD_YEARS[0])
    weights = ConditionalLogit().fit(stacked[fit], won[fit], race_starts(race_ids[fit]), np.append(1.0, np.zeros(len(columns))))
    forward = forward_fit(stacked[~late], won[~late], race_ids[~late], years[~late], FORWARD_YEARS)
    probability, extra = np.full(len(frame), np.nan), np.full(len(frame), np.nan)
    probability[~late], extra[~late] = forward.probability, forward.extra
    if late.any():
        probability[late] = ConditionalLogit.probability(stacked[late], weights, race_starts(race_ids[late]))
        extra[late] = stacked[late][:, 1:] @ weights[1:]
    return StackedScore(probability, extra, weights)
