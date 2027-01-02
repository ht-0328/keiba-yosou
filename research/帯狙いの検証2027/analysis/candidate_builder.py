"""1年ぶんの全レースに、比べる買い方を全部当てて精算する（1日の上限と買うレースの線は、あとで当てる）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .blend_fitter import blend_probability
from .combo_year import ComboYear
from .efficiency_picker import EfficiencyPicker
from .flat_big_picker import FlatBigPicker
from .mark_picker import MarkPicker
from .obi_rules import BIG_ODDS, OLD_SCORE_LINE, SECOND_FLOOR, SECOND_MAX_ODDS, TOP_VALUE_LINE, VALUE_FLOORS
from .old_obi_picker import OldObiPicker
from .race_bets import RaceBets
from .race_result import settle
from .race_table import RaceTable

#: 買い方の名前。帯の効率の買い方は、確率の出どころ（市・予・合）と期待値の下限を並べる。
MARKET, MODEL, BLEND = "市", "予", "合"
NOW, NOW_WIDE, OLD_FLAT, OLD_OBI = "現", "注", "律", "甲"
#: 結果を見てから足した案（合わせた確率の期待値 1.2 以上・1,000倍未満の組だけ）。
SECOND = "合2"


def efficiency_key(source: str, floor: float) -> str:
    return f"{source}{floor:g}"


class CandidateBuilder:
    """``races`` はレース単位の表。``build`` は1年の全レース × 買い方の行（列 ``key``・``rid``・精算の列・``old_score``）を返す。"""

    def __init__(self, races: RaceTable) -> None:
        self._races = races
        self._pickers = {floor: EfficiencyPicker(floor=floor) for floor in VALUE_FLOORS}
        self._second = EfficiencyPicker(floor=SECOND_FLOOR, max_odds=SECOND_MAX_ODDS)
        self._flat, self._obi = FlatBigPicker(), OldObiPicker()
        self._now, self._now_wide = MarkPicker(wide_second=False), MarkPicker(wide_second=True)

    def build(self, year: ComboYear, weights: np.ndarray) -> pd.DataFrame:
        sources = self.sources(year, weights)
        rows: list[dict[str, float]] = []
        for at, rid in enumerate(year.rids.tolist()):
            if not self.knows(rid):
                continue
            bets, old_score = self.race_bets(year, at, rid, sources)
            rows += [{"key": key, "rid": rid, "old_score": old_score, **settle(year, bet, sources[BLEND])} for key, bet in bets.items()]
        return pd.DataFrame(rows)

    def knows(self, rid: int) -> bool:
        """レース単位の表にあるレースか（無いレースは比べない）。"""
        return rid in self._races.frame.index

    @staticmethod
    def sources(year: ComboYear, weights: np.ndarray) -> dict[str, np.ndarray]:
        """確率の出どころ（市・予・合）ごとの、年の全部の組の確率。"""
        return {MARKET: year.q.astype(np.float64), MODEL: year.hv.astype(np.float64), BLEND: blend_probability(year, weights)}

    def race_bets(self, year: ComboYear, at: int, rid: int, sources: dict[str, np.ndarray]) -> tuple[dict[str, RaceBets], float]:
        """1レースの、買い方の名前（``key``）ごとの買い目と、既存の帯狙いのレース選びの点数。"""
        race = self._races.frame.loc[rid]
        bets: dict[str, RaceBets] = {}
        for source, chance in sources.items():
            floors = VALUE_FLOORS[:1] if source == MARKET else VALUE_FLOORS
            bets.update({efficiency_key(source, floor): self._pickers[floor].pick(year, at, chance) for floor in floors})
        bets[SECOND] = self._second.pick(year, at, sources[BLEND])
        part = year.race_slice(at)
        old_score = (race["upset_big"] + float(year.hv[part][year.odds[part] >= BIG_ODDS].sum())) / 2.0
        if old_score >= OLD_SCORE_LINE:
            bets[OLD_FLAT] = self._flat.pick(year, at)
            bets[OLD_OBI] = self._obi.pick(year, at, self._races.pool[rid])
        if race["top_value"] >= TOP_VALUE_LINE:
            marks, exacta = self._races.marks[rid], self._races.exacta.get(rid, [])
            bets[NOW] = self._now.pick(year, at, marks, exacta, race["top_win"], race["top_place"])
            bets[NOW_WIDE] = self._now_wide.pick(year, at, marks, exacta, race["top_win"], race["top_place"])
        return bets, old_score
