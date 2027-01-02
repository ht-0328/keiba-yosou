"""発走前の期間の組の表に、仮想運用と同じ決まり（余裕・線・1日の上限）を当てて、確定の払戻で精算する。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .combo_year import ComboYear
from .day_budget import within_day_budget
from .efficiency_picker import EfficiencyPicker
from .obi_rules import VIRTUAL_MARGIN, VIRTUAL_MARKET_FOLLOWS, VIRTUAL_STRATEGIES
from .race_result import settle
from .result_summary import ResultSummary

_MARKET = "市"


class VirtualReplay:
    """``table`` は買い方（合2・合・予・市）ごとの成績の表を返す。``combos`` の ``odds`` は発走前のオッズ、``payout`` は確定の払戻。

    買うレースの線は、確定オッズで決めた線を余裕で割った値（帯に要る金額が余裕の分だけ増え、同じ 1万円で買える組の確率の合計がその分だけ減るため）。
    1日の上限は、開催日ごとにレース番号（同じなら競馬場コード）の順に当てる。
    """

    def table(self, combos: ComboYear, blend: np.ndarray) -> pd.DataFrame:
        sources = {_MARKET: combos.q.astype(np.float64), "予": combos.hv.astype(np.float64), "合": blend}
        bought: dict[str, pd.DataFrame] = {}
        for name, (source, floor, max_odds, line) in VIRTUAL_STRATEGIES.items():
            picker = EfficiencyPicker(floor=floor, margin=VIRTUAL_MARGIN, max_odds=max_odds)
            races = self._races(combos, picker, sources[source], blend)
            bought[name] = within_day_budget(races[races["chance"] >= line / VIRTUAL_MARGIN])
        market = self._races(combos, EfficiencyPicker(margin=VIRTUAL_MARGIN), sources[_MARKET], blend)
        bought[_MARKET] = within_day_budget(market[market["rid"].isin(bought[VIRTUAL_MARKET_FOLLOWS]["rid"])])
        summary = ResultSummary()
        years = (combos.dates.max() - combos.dates.min()).astype(int) / 365.25
        return pd.DataFrame([{"買い方": name, **summary.row(part, combos.race_count, float(years))} for name, part in bought.items()])

    @staticmethod
    def _races(combos: ComboYear, picker: EfficiencyPicker, chance: np.ndarray, blend: np.ndarray) -> pd.DataFrame:
        rows = []
        for at, rid in enumerate(combos.rids.tolist()):
            text = str(rid)
            rows.append({"rid": rid, "date": combos.dates[at], "venue": int(text[8:10]), "race_no": int(text[14:16]),
                         **settle(combos, picker.pick(combos, at, chance), blend)})
        return pd.DataFrame(rows)
