"""帯の効率の順に、帯に要る金額で 1万円まで買う（docs/01 の 6 の「市」「予」「合」）。"""

from __future__ import annotations

import numpy as np

from .combo_year import ComboYear
from .obi_rules import RACE_BUDGET_YEN, UNIT_YEN, obi_stake
from .race_bets import RaceBets


class EfficiencyPicker:
    """組の確率 ``probability``（年の全部の行）から、レースごとに買い目を決める。

    候補は、帯に要る金額が1レースの予算以下で、期待値（確率 × オッズ）が ``floor`` 以上、オッズが ``max_odds`` 未満の組。
    帯の効率（確率 ÷ 帯に要る金額）の高い順に積み、足すと予算を超える組は飛ばして、次の（金額の小さい）組を見る。``margin`` は帯に要る金額の余裕。
    """

    def __init__(self, floor: float = 0.0, margin: float = 1.0, budget: int = RACE_BUDGET_YEN, max_odds: float = float("inf")) -> None:
        self._floor = floor
        self._margin = margin
        self._budget = budget
        self._max_odds = max_odds

    def pick(self, year: ComboYear, at: int, probability: np.ndarray) -> RaceBets:
        part = year.race_slice(at)
        odds, chance = year.odds[part].astype(np.float64), probability[part]
        stake = obi_stake(odds, self._margin)
        candidates = np.flatnonzero((stake <= self._budget) & (chance * odds >= self._floor) & (odds < self._max_odds))
        if len(candidates) == 0:
            return RaceBets(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 0.0)
        order = candidates[np.argsort(-(chance[candidates] / stake[candidates]), kind="stable")]
        chosen = order[self._fit(stake[order])]
        return RaceBets(chosen + part.start, stake[chosen], float(chance[chosen].sum()))

    def _fit(self, stakes: np.ndarray) -> list[int]:
        """並びの順に積む。入らない組は飛ばし、残りの予算で入るいちばん先の組へ進む。"""
        chosen: list[int] = []
        remaining, at = float(self._budget), 0
        while remaining >= UNIT_YEN and at < len(stakes):
            if stakes[at] <= remaining:
                chosen.append(at)
                remaining -= stakes[at]
                at += 1
                continue
            ahead = np.flatnonzero(stakes[at:] <= remaining)
            if len(ahead) == 0:
                break
            at += int(ahead[0])
        return chosen
