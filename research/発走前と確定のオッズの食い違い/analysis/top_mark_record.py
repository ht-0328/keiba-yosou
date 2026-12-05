"""1つのオッズの状態の、◎ の成績を1行にまとめる。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd

from 共通.bootstrap_interval import BootstrapInterval
from その日の結果.race_result import Settled

from .forecast_view import ForecastView
from .period_outcome import PeriodOutcome

#: ◎ の着順の呼び名（``RaceResult.top_finish`` が返すもの）。
_FINISHES: tuple[str, ...] = ("1着", "2着", "3着", "着外")
_WIN = "単勝"
_PLACE = "複勝"


class TopMarkRecord:
    """``row`` は、予想の並びの ◎ の着順の数と、◎ の単勝・複勝を 1点ずつ買ったときの回収率と 90% の幅を、表の1行（辞書）にする。
    ``difference_row`` は、同じレースの2つの状態の ◎ の回収率の差（比べる状態 − もとの状態。ポイント）と、その 90% の幅の1行。
    幅は、開催日を単位にしたブートストラップ（``BootstrapInterval``。道具「印の成績」と同じ決まり）。結果の届いていないレースは数えない。"""

    def __init__(self, outcome: PeriodOutcome) -> None:
        self._outcome = outcome

    def row(self, label: str, forecasts: Sequence[dict[str, Any]]) -> dict[str, Any]:
        results = [(ForecastView(forecast), self._outcome.result(forecast)) for forecast in forecasts]
        finished = [(view, result) for view, result in results if result.finished]
        finishes = [result.top_finish() for _, result in finished]
        days = [view.day for view, _ in finished]
        wins = [self._outcome.flat(view.rid, _WIN, view.top()) for view, _ in finished]
        places = [self._outcome.flat(view.rid, _PLACE, view.top()) for view, _ in finished]
        return {
            "状態": label, "レース": len(finished), **{finish: finishes.count(finish) for finish in _FINISHES},
            "◎ の単勝の回収率": _rate(wins), "単勝の 90% の幅": _width(days, wins),
            "◎ の複勝の回収率": _rate(places), "複勝の 90% の幅": _width(days, places),
        }

    def difference_row(self, label: str, base: Sequence[dict[str, Any]], other: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """``base`` と ``other`` は、同じレースを同じ順に並べた2つの状態の予想。幅が 0 をまたげば、差は偶然と区別できない。"""
        pairs = [(ForecastView(one), ForecastView(two)) for one, two in zip(base, other) if self._outcome.result(one).finished]
        days = [view.day for view, _ in pairs]
        cells: dict[str, Any] = {"比べ": label, "レース": len(pairs)}
        for ticket in (_WIN, _PLACE):
            before = [self._outcome.flat(view.rid, ticket, view.top()) for view, _ in pairs]
            after = [self._outcome.flat(view.rid, ticket, view.top()) for _, view in pairs]
            cells[f"{ticket}の回収率の差（ポイント）"] = _points(before, after)
            cells[f"{ticket}の差の 90% の幅"] = _difference_width(days, before, after)
        return cells


def _rate(settled: Sequence[Settled]) -> str:
    stake, back = sum(one.stake for one in settled), sum(one.back for one in settled)
    return f"{back / stake:.1%}" if stake else "-"


def _width(days: Sequence[str], settled: Sequence[Settled]) -> str:
    """回収率の 90% の幅（``下〜上``）。買った点が無ければ ``-``。"""
    low, high = BootstrapInterval().of(pd.Series(list(days), dtype=object), _series(settled, "stake"), _series(settled, "back"))
    return "-" if math.isnan(low) else f"{low:.1%}〜{high:.1%}"


def _points(before: Sequence[Settled], after: Sequence[Settled]) -> str:
    """回収率の差（``after`` − ``before``）をポイントで。どちらかに買った点が無ければ ``-``。"""
    stakes = sum(one.stake for one in before), sum(one.stake for one in after)
    if not all(stakes):
        return "-"
    return f"{(sum(one.back for one in after) / stakes[1] - sum(one.back for one in before) / stakes[0]) * 100:+.1f}"


def _difference_width(days: Sequence[str], before: Sequence[Settled], after: Sequence[Settled]) -> str:
    """回収率の差の 90% の幅（ポイント。``下〜上``）。どちらかに買った点が無ければ ``-``。"""
    low, high = BootstrapInterval().difference(pd.Series(list(days), dtype=object), _series(before, "stake"), _series(before, "back"),
                                               _series(after, "stake"), _series(after, "back"))
    return "-" if math.isnan(low) else f"{low * 100:+.1f}〜{high * 100:+.1f}"


def _series(settled: Sequence[Settled], name: str) -> pd.Series:
    return pd.Series([float(getattr(one, name)) for one in settled], dtype=float)
