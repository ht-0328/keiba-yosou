"""開催日の予想（今週の予想の JSON）と結果（元DB の着順・払戻）を突き合わせて、レースごとの結果の並びにする。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from 共通 import db
from 今週の予想.forecast_store import ForecastStore
from 発走前の通知.race_styles import RaceStyles

from その日の結果.day_finishes import DayFinishes
from その日の結果.day_payouts import DayPayouts
from その日の結果.race_result import RaceResult

#: 表を書く場所（``<開催日>.md``。Git 対象外）。
OUT_DIR = Path(__file__).resolve().parents[2] / "reports" / "その日の結果"


class DayReport:
    """``read`` は（予想の JSON, そのレースの結果）を rid の順に返す。予想の無い開催日は空（元DB は開かない）。
    道具「その日の結果」（``results.py``）と、発走前の通知のその日の成績（``発走前の通知/jra_day_results.py``）が同じ読み方で使う。"""

    def __init__(self, store: ForecastStore | None = None, db_path: Path | None = None) -> None:
        self._store = store or ForecastStore()
        self._db = db_path

    def read(self, day: date) -> list[tuple[dict[str, Any], RaceResult]]:
        forecasts = self._store.load_day(day)
        if not forecasts:
            return []
        with db.open_db(self._db) as con:
            finishes = DayFinishes().read(con, day)
            payouts = DayPayouts().read(con, day)
        styles = RaceStyles(self._db)
        return [(forecast, RaceResult(forecast, finishes.get(str(forecast["rid"]), []), payouts, styles.read(str(forecast["rid"]))))
                for forecast in forecasts]
