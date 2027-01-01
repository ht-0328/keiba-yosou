"""帯の効率の順に、帯に要る金額で1レースの上限まで買う。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from 帯狙い.virtual_rules import MARGIN, OBI_YEN, RACE_BUDGET_YEN, UNIT_YEN, VirtualStrategy


class VirtualPicker:
    """``pick`` は買い目の表（列 ``combo``・``odds``・``stake``・``probability``・``value``）を返す。買える組が無ければ空の表。

    帯に要る金額 = 100万円 × 余裕 ÷ オッズ を 100円単位に切り上げた額。帯の効率 = 確率 ÷ 帯に要る金額。
    効率の高い順に積み、足すと上限を超える組は飛ばして、残りで買えるいちばん先の組へ進む。

    例: 余裕 1.25・オッズ 500倍 → 2,500円。オッズ 3,000倍 → 417円 → 500円。
    """

    def __init__(self, margin: float = MARGIN, budget: int = RACE_BUDGET_YEN) -> None:
        self._margin = margin
        self._budget = budget

    def pick(self, combos: pd.DataFrame, strategy: VirtualStrategy) -> pd.DataFrame:
        odds = combos["odds"].to_numpy(dtype=float)
        chance = combos[strategy.source].to_numpy(dtype=float)
        stake = self.stake(odds)
        candidates = np.flatnonzero((stake <= self._budget) & (chance * odds >= strategy.floor) & (odds < strategy.max_odds))
        order = candidates[np.argsort(-(chance[candidates] / stake[candidates]), kind="stable")]
        chosen = order[self._fit(stake[order])]
        return pd.DataFrame({
            "combo": combos["combo"].to_numpy()[chosen], "odds": odds[chosen], "stake": stake[chosen].astype(int),
            "probability": chance[chosen], "value": chance[chosen] * odds[chosen],
        })

    def stake(self, odds: np.ndarray) -> np.ndarray:
        """帯に要る金額（円）。オッズ 0 以下は買えないので無限大。"""
        need = np.where(odds > 0, OBI_YEN * self._margin / np.where(odds > 0, odds, 1.0) / UNIT_YEN, np.inf)
        # 浮動小数の誤差で 4.000000001 が 5 にならないように、わずかに引いてから切り上げる。
        return np.ceil(need - 1e-9) * UNIT_YEN

    def _fit(self, stakes: np.ndarray) -> list[int]:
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
