"""今の通知の ◎ の買い目の形（単勝・複勝・馬単・3連単）を、保存済みの印で写す（docs/01 の 6 の「現」「注」）。"""

from __future__ import annotations

import numpy as np

from .combo_year import ComboYear
from .obi_rules import MARK_CODES, TOP_EXACTA_YEN, TOP_PLACE_YEN, TOP_TRIFECTA_YEN, TOP_WIN_YEN, UNIT_YEN
from .race_bets import RaceBets

_TOP = MARK_CODES["◎"]
#: 相手（○▲△）と、3着に足す印（☆・注）。
_MATES = [MARK_CODES["○"], MARK_CODES["▲"], MARK_CODES["△"]]
_WIDE = [*_MATES, MARK_CODES["☆"], MARK_CODES["注"]]


class MarkPicker:
    """単勝 ◎・複勝 ◎・馬単 ◎→○▲△・3連単 ◎→2着→○▲△☆注。``wide_second`` が真なら、3連単の2着にも ☆・注 を入れる（「注」）。

    ``marks`` は馬番ごとの印の番号、``exacta`` は馬単の当たりの並び、``win``・``place`` は ◎ の単勝・複勝の払戻（100円あたり）。
    """

    def __init__(self, wide_second: bool) -> None:
        self._second = _WIDE if wide_second else _MATES

    def pick(self, year: ComboYear, at: int, marks: np.ndarray, exacta: list[tuple[int, int, float]], win: float, place: float) -> RaceBets:
        part = year.race_slice(at)
        codes = year.m[part]
        rows = np.flatnonzero((codes[:, 0] == _TOP) & np.isin(codes[:, 1], self._second) & np.isin(codes[:, 2], _WIDE))
        mates = np.flatnonzero(np.isin(marks, _MATES))
        top = int(np.flatnonzero(marks == _TOP)[0])
        hit = sum(payout for first, second, payout in exacta if first == top and second in mates)
        extra_cost = TOP_WIN_YEN + TOP_PLACE_YEN + TOP_EXACTA_YEN * len(mates)
        extra_payout = (win * TOP_WIN_YEN + place * TOP_PLACE_YEN + hit * TOP_EXACTA_YEN) / UNIT_YEN
        return RaceBets(rows + part.start, np.full(len(rows), float(TOP_TRIFECTA_YEN)), extra_cost=float(extra_cost), extra_payout=float(extra_payout))
