"""1つのオッズの状態の、買い方ごとの成績の行を作る。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

from その日の結果.day_tables import DayTables

from .period_outcome import PeriodOutcome


class BetsRecord:
    """``rows`` は、予想の並びを道具「その日の結果」と同じ買い方（印の買い目・公開ルール・推奨買目・高配当の買い目）で精算し、
    買い方ごとの行（辞書）にする。期間の全部のレースを1つの合計にする。「実際に買う買い目」は、買う計画を持つ予想（通知の記録）でだけ数が入る。"""

    def __init__(self, outcome: PeriodOutcome) -> None:
        self._outcome = outcome

    def rows(self, label: str, forecasts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if not forecasts:
            return []
        pairs = [(forecast, self._outcome.result(forecast)) for forecast in forecasts]
        totals = DayTables().build(date.fromisoformat(forecasts[0]["header"]["日付"]), pairs)[1]
        return [{"状態": label, **dict(zip(totals.columns, row))} for row in totals.rows]
