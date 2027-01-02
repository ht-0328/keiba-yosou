"""組の確率が実際の当たりと合うかを、オッズの帯 × 期待値の帯ごとに数える（docs/01 の 5 の 5番）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .combo_year import ComboYear
from .obi_rules import RACE_BUDGET_YEN, obi_stake

#: オッズの帯の境目（倍）と、期待値（組の確率 × オッズ）の帯の境目。
ODDS_EDGES = np.array([0.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, np.inf])
VALUE_EDGES = np.array([0.0, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, np.inf])


class CalibrationCells:
    """1年の全部の組を、オッズの帯 × 期待値の帯に分けて、組の数・確率の合計（当たりの見込み）・実際の当たり・
    100円ずつ買ったときの払戻・帯に要る金額で買ったときの投資と払戻を数える。帯に要る金額は、1レースの予算以下の組だけ。"""

    def count(self, year: ComboYear, probability: np.ndarray, source: str) -> pd.DataFrame:
        odds = year.odds.astype(np.float64)
        cell = (np.searchsorted(ODDS_EDGES, odds, side="right") - 1) * (len(VALUE_EDGES) - 1) + (
            np.searchsorted(VALUE_EDGES, probability * odds, side="right") - 1)
        size = (len(ODDS_EDGES) - 1) * (len(VALUE_EDGES) - 1)
        hit = year.payout > 0
        stake = obi_stake(odds)
        stake = np.where(stake <= RACE_BUDGET_YEN, stake, 0.0)
        back = year.payout.astype(np.float64) / 100.0

        def total(weights: np.ndarray) -> np.ndarray:
            return np.bincount(cell, weights=weights, minlength=size)

        frame = pd.DataFrame({
            "年": year.year, "確率": source,
            "オッズの帯": np.repeat(_labels(ODDS_EDGES, "倍"), len(VALUE_EDGES) - 1),
            "期待値の帯": np.tile(_labels(VALUE_EDGES, ""), len(ODDS_EDGES) - 1),
            "組の数": total(np.ones(len(odds))), "当たりの見込み": total(probability), "当たり": total(hit.astype(np.float64)),
            "100円ずつの払戻（口）": total(back), "帯の金額の投資": total(stake), "帯の金額の払戻": total(stake * back),
        })
        return frame[frame["組の数"] > 0]


def _labels(edges: np.ndarray, unit: str) -> list[str]:
    return [f"{low:g}{unit}〜" + ("" if np.isinf(high) else f"{high:g}{unit}") for low, high in zip(edges[:-1], edges[1:])]
