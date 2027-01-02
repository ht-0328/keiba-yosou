"""既存の帯狙いの買い方「一律」を、保存済みの組の表の上で写す（docs/01 の 6 の「律」）。"""

from __future__ import annotations

import numpy as np

from .combo_year import ComboYear
from .obi_rules import BIG_ODDS, RACE_BUDGET_YEN, UNIT_YEN
from .race_bets import RaceBets


class FlatBigPicker:
    """律: 1,000倍以上の組を、予想の Harville の確率の高い順に、1点 100円で予算ぶん（100点）。"""

    def pick(self, year: ComboYear, at: int) -> RaceBets:
        part = year.race_slice(at)
        chance = year.hv[part].astype(np.float64)
        big = np.flatnonzero(year.odds[part] >= BIG_ODDS)
        order = big[np.argsort(-chance[big], kind="stable")][: RACE_BUDGET_YEN // UNIT_YEN]
        return RaceBets(order + part.start, np.full(len(order), float(UNIT_YEN)), float(chance[order].sum()))
