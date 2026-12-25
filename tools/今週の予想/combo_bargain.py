"""組（馬連・3連複・馬単の馬の組）の割安さ: 予想から見た組の確率 ÷ 単勝オッズから見た組の確率。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any

from 今週の予想.corrected_win import corrected_win
from 今週の予想.forecast_columns import HORSE_NO, MARKET_WIN, OWN_WIN_PROBABILITY


@dataclass(frozen=True)
class ComboBargain:
    """組の割安さ（``ratio``）。1 より大きい組は、予想がオッズより来ると見ている組（来る見込みのわりに払戻が高い組）。

    - 予想の勝つ確率: 見立て（オッズを見ない予想の1着の確率）と、直した1着の確率を、それぞれレースの中で合計 1 にそろえて平均したもの。
    - オッズから見た勝つ確率: 単勝オッズから見た勝率（``market_win``）を、合計 1 にそろえたもの。
    - 組の確率: 勝つ確率から順に引いていく近似（1着の確率 × 残りの中での2着の確率 × …）を、着順の並び全部で足したもの。
    馬連・3連複の組のオッズは、発走10分前のものが過去に残っていない。そのため単勝オッズだけで作れるこの形で組を選び、過去の確かめも同じ形で行った。
    着順の決まった組（馬単）は ``ordered_ratio``。同じ近似で、その並びの1通りだけを比べる。
    ``model``・``market`` は 馬番 → 勝つ確率（合計 1）。``runners`` は単勝オッズのある馬の数（消 の馬も数える）。

    例: 予想の組の確率が 2%、オッズから見た組の確率が 1% なら、割安さは 2.0。
    """

    model: dict[int, float]
    market: dict[int, float]
    runners: int = 0

    @classmethod
    def of(cls, forecast: dict[str, Any], excluded: tuple[int, ...] = ()) -> ComboBargain | None:
        """単勝オッズのある馬の全部に、見立てと直した1着の確率がそろっていなければ None（割安さを出せない）。
        ``excluded``（消 の馬）を渡すと、その馬を除いた残りの馬で、どの確率も合計 1 にそろえる（消 の馬のぶんを残りに配る）。"""
        priced = _values(forecast, MARKET_WIN)
        own, corrected = _values(forecast, OWN_WIN_PROBABILITY), corrected_win(forecast)
        if not priced or not set(priced) <= set(own) or not set(priced) <= set(corrected):
            return None
        market = _shares({number: value for number, value in priced.items() if number not in excluded})
        own_shares = _shares({number: own[number] for number in market})
        corrected_shares = _shares({number: corrected[number] for number in market})
        if not market or not own_shares or not corrected_shares:
            return None
        return cls(_shares({number: (own_shares[number] + corrected_shares[number]) / 2 for number in market}), market, len(priced))

    @property
    def field(self) -> int:
        """単勝オッズのある馬の数（消 の馬も数える）。"""
        return self.runners or len(self.market)

    def ratio(self, combo: tuple[int, ...]) -> float:
        """組の割安さ（予想の組の確率 ÷ オッズから見た組の確率）。オッズから見た確率が 0 の組は 0。"""
        market = _combo_probability(self.market, combo)
        return _combo_probability(self.model, combo) / market if market > 0 else 0.0

    def ordered_ratio(self, order: tuple[int, ...]) -> float:
        """着順の決まった組（馬単なら（1着, 2着））の割安さ。オッズから見た確率が 0 の組は 0。"""
        market = _ordered_probability(self.market, order)
        return _ordered_probability(self.model, order) / market if market > 0 else 0.0


def _values(forecast: dict[str, Any], column: str) -> dict[int, float]:
    """馬番 → ``column`` の値（数の無い馬は入らない）。"""
    found = {}
    for horse in forecast.get("horses") or []:
        value = horse.get(column)
        if horse.get(HORSE_NO) is not None and isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
            found[int(horse[HORSE_NO])] = float(value)
    return found


def _shares(values: dict[int, float]) -> dict[int, float]:
    """合計 1 にそろえた値（負の値は 0 にする）。合計が 0 なら空。"""
    total = sum(max(0.0, value) for value in values.values())
    return {number: max(0.0, value) / total for number, value in values.items()} if total > 0 else {}


def _combo_probability(shares: dict[int, float], combo: tuple[int, ...]) -> float:
    """組の馬が、着順を問わず上から組の頭数ぶんを占める確率（並び全部の和）。"""
    return sum(_ordered_probability(shares, order) for order in permutations(combo))


def _ordered_probability(shares: dict[int, float], order: tuple[int, ...]) -> float:
    """``order`` の並びで1着から順に来る確率（勝つ確率から順に引いていく近似）。"""
    probability, left = 1.0, 1.0
    for number in order:
        if left <= 0:
            return 0.0
        probability *= shares.get(number, 0.0) / left
        left -= shares.get(number, 0.0)
    return probability
