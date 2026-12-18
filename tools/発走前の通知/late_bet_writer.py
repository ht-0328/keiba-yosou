"""発走前の予想と同じ接続で、印と直前の買い目（道具「地方の直前の買い目」）を出してファイルに書く。"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from yosou.shared.feature import PredictionTiming

from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_bets import LateBets
from 地方の直前の買い目.late_columns import HORSE_NO, ODDS_NOW
from 地方の直前の買い目.late_model_store import LateModelStore
from 地方の直前の買い目.late_predictor import LatePredictor
from 地方の直前の買い目.late_probabilities import LateProbabilities
from 地方の直前の買い目.repository import OddsSnapshotRepository


class LateBetWriter:
    """材料は、そのレースの時系列オッズ（``odds_db``。元DB とは別の DuckDB）の断面と、学んだときと同じ全頭の予想のモデルの確率
    （``LateProbabilities``。元DB の接続 ``con`` で出す。予想と同じ接続なので、事実表を作り直さない）。
    当日の予想には、その断面の単勝オッズを渡す（確率・人気・1〜3番人気の支持・◎ の候補を、同じ時刻の同じオッズから作る。
    元DB のいちばん新しい断面に任せると、時系列オッズの断面と時刻がずれることがある）。
    判断を比べるモデルの組（今のモデルを1本ずつに分けたものと、別の種で学んだ組）も渡して、記録に残す（買い目には使わない）。
    当日の時点でだけ出す（前日の時点は馬体重が無く、学んだときと材料が違う）。出せないときは失敗にせず、理由つきの「なし」を書く
    （通知は、直前の買い目が出せなくても、予想の確率だけで付けた印で届ける）。"""

    def __init__(self, store: LateModelStore | None = None, probabilities: LateProbabilities | None = None,
                 file: LateBetFile | None = None) -> None:
        self._store = store or LateModelStore()
        self._probabilities = probabilities or LateProbabilities()
        self._file = file or LateBetFile()

    def write(self, con: duckdb.DuckDBPyConnection, rid: str, out: Path, odds_db: Path | None, db_path: Path | None,
              timing: PredictionTiming) -> LateBets:
        self._file.clear(out)
        try:
            bets = self._bets(con, rid, odds_db, db_path, timing)
        except Exception as error:  # noqa: BLE001 — 直前の買い目が出せなくても、予想は通知する
            bets = LateBets.none(f"{type(error).__name__}: {error}")
        self._file.write(out, bets)
        return bets

    def _bets(self, con: duckdb.DuckDBPyConnection, rid: str, odds_db: Path | None, db_path: Path | None,
              timing: PredictionTiming) -> LateBets:
        if timing is not PredictionTiming.RACE_DAY:
            return LateBets.none("馬体重が届く前の前日の時点では出さない")
        snapshot = self._snapshot(rid, odds_db)
        if snapshot.empty:
            return LateBets.none("時系列オッズの断面がまだ無い")
        models = self._store.load()
        predictor = LatePredictor(models, self._store.load_scale(), checks=[*models.members(), *self._store.load_checks()],
                                  model=self._store.identity())
        return predictor.bets(rid, snapshot, self._probabilities.of(con, rid, db_path, self._odds(snapshot)))

    @staticmethod
    def _odds(snapshot: pd.DataFrame) -> dict[int, float]:
        """今の断面にオッズのある馬の、馬番 → 単勝オッズ。"""
        priced = snapshot[snapshot[ODDS_NOW] > 0]
        return {int(horse_no): float(odds) for horse_no, odds in zip(priced[HORSE_NO], priced[ODDS_NOW])}

    @staticmethod
    def _snapshot(rid: str, odds_db: Path | None) -> pd.DataFrame:
        """時系列オッズの断面。ファイルがまだ無ければ（取り込めなかった）空の表。"""
        if odds_db is None or not Path(odds_db).is_file():
            return pd.DataFrame()
        history = duckdb.connect(str(odds_db), read_only=True)
        try:
            return OddsSnapshotRepository(history).load(rid)
        finally:
            history.close()
