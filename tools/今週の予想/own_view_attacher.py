"""予想の全頭に、見立て（オッズを見ない予想。木曜の時点のモデルの1着の確率と3着以内の確率）を付ける。"""

from __future__ import annotations

from collections.abc import Callable

import duckdb
import pandas as pd

from yosou.shared.dataset import column_names as ids
from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow import PROBABILITY, WIN_PROBABILITY

from 今週の予想.own_view_store import OwnViewStore

#: 1レースを木曜の時点のモデルで予測する関数（元DB への接続, rid → 予測の表。``FormAptitudePrediction.run`` の時点を木曜にしたもの）。
ThursdayPredict = Callable[[duckdb.DuckDBPyConnection, str], pd.DataFrame]


class OwnViewAttacher:
    """見立ては、今回のレースのオッズを使わずに学んだ木曜の時点のモデル（予想「近走と適性から3着以内を予想」の木曜のモデル）の予測。
    印の ○▲△ の順と 消 に使う（設計書「買うレースと買い目を決める」08 の 2）。

    - 木曜の時点の予想は、予想そのものが見立てなので、その予測を使う（保存しない）。
    - ほかの時点は、保存した見立て（``OwnViewStore``）を読む。無いか、今の出走馬に保存に無い馬がいれば、木曜の時点のモデルで出し直して保存する。
      取消で馬が減っただけなら、保存したものを使う（残った馬の順は変わらない）。
    馬番の決まっていない予想（出走馬名表の段階）は、見立てを付けない（空）。
    """

    def __init__(self, predict: ThursdayPredict, store: OwnViewStore) -> None:
        self._predict = predict
        self._store = store

    def view(self, con: duckdb.DuckDBPyConnection, race_id: str, timing: PredictionTiming, table: pd.DataFrame) -> dict[int, tuple[float, float]]:
        """馬番 →（見立ての1着の確率, 見立ての3着以内の確率）。``table`` はその時点の予測の表（列は ``PredictionWorkflow.run`` と同じ）。"""
        if timing is PredictionTiming.THURSDAY:
            return _view_of(table)
        numbers = {int(number) for number in table[ids.HORSE_NO].dropna()}
        if not numbers:
            return {}
        saved = self._store.read(race_id)
        if saved is not None and numbers <= set(saved):
            return {number: saved[number] for number in numbers}
        view = _view_of(self._predict(con, race_id))
        if view:
            self._store.write(race_id, view)
        return {number: view[number] for number in numbers if number in view}


def _view_of(table: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """予測の表から、馬番 →（1着の確率, 3着以内の確率）。馬番か確率の無い馬は入らない。1着のモデルが無ければ空。"""
    if WIN_PROBABILITY not in table.columns:
        return {}
    view = {}
    for number, win, top3 in zip(table[ids.HORSE_NO], table[WIN_PROBABILITY], table[PROBABILITY]):
        if pd.notna(number) and pd.notna(win) and pd.notna(top3):
            view[int(number)] = (float(win), float(top3))
    return view
