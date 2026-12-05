"""1つのオッズの状態の、◎ の成績を1行にまとめる。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from その日の結果.race_result import Settled

from .forecast_view import ForecastView
from .period_outcome import PeriodOutcome

#: ◎ の着順の呼び名（``RaceResult.top_finish`` が返すもの）。
_FINISHES: tuple[str, ...] = ("1着", "2着", "3着", "着外")
_WIN = "単勝"
_PLACE = "複勝"


class TopMarkRecord:
    """``row`` は、予想の並びの ◎ の着順の数と、◎ の単勝・複勝を 1点ずつ買ったときの回収率を、表の1行（辞書）にする。
    結果の届いていないレースは数えない。"""

    def __init__(self, outcome: PeriodOutcome) -> None:
        self._outcome = outcome

    def row(self, label: str, forecasts: Sequence[dict[str, Any]]) -> dict[str, Any]:
        results = [(ForecastView(forecast), self._outcome.result(forecast)) for forecast in forecasts]
        finished = [(view, result) for view, result in results if result.finished]
        finishes = [result.top_finish() for _, result in finished]
        return {
            "状態": label, "レース": len(finished), **{finish: finishes.count(finish) for finish in _FINISHES},
            "◎ の単勝の回収率": _rate([self._outcome.flat(view.rid, _WIN, view.top()) for view, _ in finished]),
            "◎ の複勝の回収率": _rate([self._outcome.flat(view.rid, _PLACE, view.top()) for view, _ in finished]),
        }


def _rate(settled: Sequence[Settled]) -> str:
    stake, back = sum(one.stake for one in settled), sum(one.back for one in settled)
    return f"{back / stake:.1%}" if stake else "-"
