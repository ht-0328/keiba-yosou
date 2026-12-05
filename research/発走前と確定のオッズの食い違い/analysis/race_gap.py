"""同じレースの2つの予想の違い。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .forecast_view import ForecastView


@dataclass(frozen=True)
class RaceGap:
    """``base`` の予想から見た ``other`` の予想の違い。

    - ``same_top``: ◎ が同じ馬か。
    - ``same_marks``・``marks``: ``base`` の印（◎○▲△☆注）のうち、``other`` でも同じ馬に同じ印が付いた数と、``base`` の印の数。
    - ``same_danger``: 消が同じか（どちらにも無いのも同じ）。
    - ``top3_gap``・``win_gap``: 3着以内・1着の確率の差の絶対値の、馬の平均（比べる馬が無ければ None）。
    - ``odds_gap``: 単勝オッズの比の対数の絶対値の、馬の平均（0.1 なら、平均して約1割ずれている）。
    """

    rid: str
    same_top: bool
    same_marks: int
    marks: int
    same_danger: bool
    top3_gap: float | None
    win_gap: float | None
    odds_gap: float | None

    @classmethod
    def of(cls, base: ForecastView, other: ForecastView) -> RaceGap:
        base_marks, other_marks = base.marks(), other.marks()
        same = sum(len(set(horses) & set(other_marks.get(mark, []))) for mark, horses in base_marks.items())
        return cls(
            rid=base.rid, same_top=base.top() == other.top(), same_marks=same, marks=sum(len(horses) for horses in base_marks.values()),
            same_danger=base.danger() == other.danger(),
            top3_gap=_mean_gap(base.values("probability"), other.values("probability")),
            win_gap=_mean_gap(base.values("win_probability"), other.values("win_probability")),
            odds_gap=_mean_log_ratio(base.values("win_odds"), other.values("win_odds")),
        )


def _mean_gap(base: dict[int, float], other: dict[int, float]) -> float | None:
    """両方にある馬の、差の絶対値の平均。"""
    gaps = [abs(base[number] - other[number]) for number in base if number in other]
    return sum(gaps) / len(gaps) if gaps else None


def _mean_log_ratio(base: dict[int, float], other: dict[int, float]) -> float | None:
    """両方にある馬（値が正）の、比の対数の絶対値の平均。"""
    gaps = [abs(math.log(other[number] / base[number])) for number in base if number in other and base[number] > 0 and other[number] > 0]
    return sum(gaps) / len(gaps) if gaps else None
