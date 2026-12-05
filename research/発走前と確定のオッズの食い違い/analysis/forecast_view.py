"""1レースの予想（予想の JSON）から、比べるのに使う値を取り出す。"""

from __future__ import annotations

import math
from typing import Any

from yosou.shared.race_grade import SKIP_GRADE

from 今週の予想.mark_rule import NO_MARK, OUT_MARK, RANK_MARKS, TOP_MARK

#: 期待値がこの値以上なら、◎ の単勝を「買える」とみる線（買い方の決まりの線と同じ）。
VALUE_LINE = 1.0
#: 上位の印（◎○▲）。
LEADING_MARKS: tuple[str, ...] = (TOP_MARK, *RANK_MARKS[:2])


class ForecastView:
    """``forecast`` は ``RaceForecaster.forecast`` の辞書（``horses`` に馬ごとの確率・単勝オッズ・印）。"""

    def __init__(self, forecast: dict[str, Any]) -> None:
        self._forecast = forecast
        self._horses = {int(horse["horse_no"]): horse for horse in forecast["horses"] if horse.get("horse_no") is not None}

    @property
    def rid(self) -> str:
        return str(self._forecast["rid"])

    @property
    def day(self) -> str:
        """開催日（``2026-11-30`` の形）。"""
        return str(self._forecast["header"]["日付"])

    @property
    def grade(self) -> str:
        """期待度（S・A・B・C・見送り）。無ければ空。"""
        return str(self._forecast.get("rank") or "")

    @property
    def skipped(self) -> bool:
        """期待度が見送りか。"""
        return self.grade == SKIP_GRADE

    @property
    def pool_free(self) -> bool:
        """券種の支持を使わないモデルで予想したか。"""
        return bool(self._forecast.get("pool_free"))

    def marks(self) -> dict[str, list[int]]:
        """印 → その印の馬番の並び（消と無印は入れない）。"""
        found: dict[str, list[int]] = {}
        for number, horse in sorted(self._horses.items()):
            if horse.get("mark") not in (None, NO_MARK, OUT_MARK):
                found.setdefault(str(horse["mark"]), []).append(number)
        return found

    def leading(self) -> set[int]:
        """上位の印（◎○▲）の馬番。"""
        marks = self.marks()
        return {number for mark in LEADING_MARKS for number in marks.get(mark, [])}

    def top(self) -> int | None:
        """◎ の馬番。無ければ None。"""
        return self._horse_with(TOP_MARK)

    def danger(self) -> int | None:
        """消の馬番。無ければ None。"""
        return self._horse_with(OUT_MARK)

    def top_value(self) -> float | None:
        """◎ の単勝の期待値（1着になる確率 × 単勝オッズ）。無ければ None。"""
        top = self.top()
        return None if top is None else self._number(top, "win_value")

    def top_odds(self) -> float | None:
        """◎ の単勝オッズ。無ければ None。"""
        top = self.top()
        return None if top is None else self._number(top, "win_odds")

    def values(self, key: str) -> dict[int, float]:
        """馬番 → その値（``probability``・``win_probability``・``win_odds`` など）。値の無い馬は入らない。"""
        found = {number: self._number(number, key) for number in self._horses}
        return {number: value for number, value in found.items() if value is not None}

    def market_gap(self) -> float | None:
        """1着の確率が、単勝オッズから見た勝率とどれだけ離れているか（比の対数の絶対値の、馬の平均）。比べる馬が無ければ None。"""
        model, market = self.values("win_probability"), self.values("market_win")
        gaps = [abs(math.log(model[number] / market[number])) for number in model if model[number] > 0 and market.get(number, 0) > 0]
        return sum(gaps) / len(gaps) if gaps else None

    def _horse_with(self, mark: str) -> int | None:
        return next((number for number, horse in sorted(self._horses.items()) if horse.get("mark") == mark), None)

    def _number(self, horse_no: int, key: str) -> float | None:
        value = self._horses[horse_no].get(key)
        if value is None or isinstance(value, bool):
            return None
        return float(value)
