"""既存の帯狙いの買い方「全部帯」を、保存済みの組の表の上で写す（docs/01 の 6 の「甲」）。"""

from __future__ import annotations

import numpy as np

from .combo_year import ComboYear
from .efficiency_picker import EfficiencyPicker
from .obi_rules import BIG_ODDS
from .race_bets import RaceBets

#: 候補でない組（確率 0）を落とすための、ごく小さい期待値の下限。
_ANY_VALUE = 1e-12


class OldObiPicker:
    """甲: 3着以内の確率の上位8頭で作った 1,000倍以上の組を、帯の効率（予想の Harville ÷ 帯に要る金額）の順に、帯に要る金額で 1万円まで。"""

    def __init__(self) -> None:
        self._picker = EfficiencyPicker(floor=_ANY_VALUE)

    def pick(self, year: ComboYear, at: int, pool: np.ndarray) -> RaceBets:
        part = year.race_slice(at)
        inside = np.isin(year.h[part], pool).all(axis=1) & (year.odds[part] >= BIG_ODDS)
        chance = np.zeros(len(year.odds), dtype=np.float64)
        chance[part] = np.where(inside, year.hv[part].astype(np.float64), 0.0)
        return self._picker.pick(year, at, chance)
