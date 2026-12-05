"""1つのオッズの状態で、対象のレースを予想し直す。"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import duckdb

from 共通 import db
from 今週の予想.forecast_store import ForecastStore
from yosou.shared.feature import PredictionTiming

from .folders import FORECASTS
from .notified_race import NotifiedRace
from .odds_state import OddsState


class Forecaster(Protocol):
    """1レースを予想して、結果の辞書を返すもの（本番の ``RaceForecaster``）。"""

    def forecast(self, con: duckdb.DuckDBPyConnection, race_id: str, timing: PredictionTiming | None = None) -> dict[str, Any]: ...


class RaceRerun:
    """``run`` は、写しの DB を1回だけ開いて、対象のレースを当日の時点で1つずつ予想し、``<置き場所>/<状態の名前>/<開催日>/<rid>.json`` に書く。

    ``copy`` はその状態にそろえた元DB の写し（``prepare_copy.py``）、``forecaster`` は本番の道具「今週の予想」と同じ予想の部品。
    結果の置き場所は本番（``reports/今週の予想``）と別で、回顧の書き足しも買う計画（財布の記録）もしない。本番の記録は変わらない。
    もう結果のあるレースは飛ばす（途中で止めても続きから動かせる）。予想できないレース（障害など）は理由を出して次へ進む。
    """

    def __init__(self, state: OddsState, copy: Path, forecaster: Forecaster, root: Path = FORECASTS) -> None:
        self._copy = Path(copy)
        self._forecaster = forecaster
        self._store = ForecastStore(Path(root) / state.label)

    @property
    def out(self) -> Path:
        """結果の置き場所。"""
        return self._store.folder

    def run(self, races: Sequence[NotifiedRace]) -> list[str]:
        """予想し直したレースの rid（飛ばしたレース・予想できなかったレースは入らない）。"""
        waiting = [race for race in races if self._store.load(race.rid) is None]
        done = []
        with db.open_db(self._copy) as con:
            for number, race in enumerate(waiting, start=1):
                print(f"[{number}/{len(waiting)}] {race.rid} を予想します", file=sys.stderr, flush=True)
                try:
                    forecast = self._forecaster.forecast(con, race.rid, PredictionTiming.RACE_DAY)
                except (ValueError, LookupError, FileNotFoundError) as error:
                    print(f"  予想できません: {error}", file=sys.stderr, flush=True)
                    continue
                self._store.save(forecast)
                done.append(race.rid)
        return done
