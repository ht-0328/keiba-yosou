"""点数のまだ無い開催日の、馬ごとの段ごとの点数を作って、仮想運用の置き場所に書く。"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

from 共通 import db

from 帯狙い.stage_scorer import STAGE_COLUMNS, StageScorer
from 帯狙い.stage_table import StageTable
from 帯狙い.virtual_store import VirtualStore

#: 点数を付ける最初の開催日（研究の「封をした期間」の最初の日。これより前は、研究がとっておいた点数を使う）。
SCORE_FIRST_DAY = date(2026, 12, 14)
#: 置き場所の下の、元DB の写しと、スピード指数をとっておく場所。
_COPY, _FIGURES = Path("cache") / "jvdata-copy.duckdb", Path("cache") / "能力指数"


class StageScoreRun:
    """``run`` は、``first_day`` から先の開催日のうち、点数のまだ無い日の点数を作って書き、書いた開催日を返す。

    1. 元DB を置き場所の下に写す（``copy`` を渡せば写さずにそれを使う。終わったら自分で作った写しは消す）。
    2. 写しから材料の表を作る（``StageTable``）。確定成績のあるレースだけが入るので、その日の最終レースのあとに動かす。
    3. 固定したモデルと重みで点数を出し（``StageScorer``）、開催日ごとに書く（``VirtualStore.write_scores``。書いたら上書きしない）。
    着順・払戻・オッズは点数に使わない（材料の表の、モデルに渡す列に入っていない）。
    """

    def __init__(self, store: VirtualStore, scorer: StageScorer, source: Path | None = None) -> None:
        self._store = store
        self._scorer = scorer
        self._source = source

    def run(self, first_day: date, copy: Path | None = None) -> list[str]:
        made = copy is None
        target = self._store.folder / _COPY
        used = StageTable.copy_database(db.resolve_db(self._source), target) if made else Path(copy)
        try:
            data = StageTable(self._store.folder / _FIGURES).build(used, max(first_day, SCORE_FIRST_DAY))
        finally:
            if made:
                target.unlink(missing_ok=True)
        return self.write_days(data.ids, data.features)

    def write_days(self, ids: pd.DataFrame, features: pd.DataFrame) -> list[str]:
        """材料の表（``ids`` は レースID・開催日・馬番 の列を持つ）の開催日ごとに、点数のまだ無い日の点数を書く。書いた開催日を返す。"""
        days = pd.to_datetime(ids["開催日"]).dt.date
        written = []
        for day in sorted(set(days)):
            if self._store.has_scores(day.isoformat()):
                continue
            rows = (days == day).to_numpy()
            scores = self._scorer.score(features[rows], day.year)
            table = pd.DataFrame({"race_id": ids.loc[rows, "レースID"].astype(str).to_numpy(), "no": ids.loc[rows, "馬番"].astype(int).to_numpy()})
            for name in STAGE_COLUMNS:
                table[name] = scores[name].to_numpy()
            self._store.write_scores(day.isoformat(), table)
            written.append(day.isoformat())
            print(f"{day}: {table['race_id'].nunique()} レース・{len(table)} 頭の点数を書きました", file=sys.stderr, flush=True)
        return written
