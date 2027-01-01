"""元DB の写しから、ある開催日から先の材料の表（本番の当日のモデルの学習用の表と同じ作り）を作る。"""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

from 共通 import db
from 共通.db_lock import DatabaseLock

from yosou.shared.dataset import TrainingData, TrainingPeriod
from yosou.shared.dataset.form_aptitude_assembly import race_day_dataset_builder

#: 過去走の計算にだけ使う期間の最初の開催日（本番の学習と同じ）。
WARMUP_FIRST_DAY = date(2020, 1, 1)
#: 学習データの区切り（表を作るだけなので使わない。DB の最後より後の日を入れておく）。
_FAR_VALID, _FAR_TEST = date(2100, 1, 1), date(2100, 1, 2)
#: 元DB を写す間、取得の道具を待つ上限（秒）。
_LOCK_SECONDS = 60.0


class StageTable:
    """``figure_cache`` はスピード指数をとっておく場所（本番の置き場とは別のフォルダを渡す。本番の置き場を書き換えないため）。

    - ``copy_database``: 元DB を ``target`` に写す（取得の道具と同じ規約のロックを取ってから写す。取得中なら ``BlockingIOError``）。
    - ``build``: 写しを開いて、``first_day`` から先の、確定成績のある平地のレースの表を作る。元DB そのものを渡すと ``ValueError``
      （数分かかる読み込みなので、元DB を開いたままにしない）。
    """

    def __init__(self, figure_cache: Path) -> None:
        self._figure_cache = Path(figure_cache)

    @staticmethod
    def copy_database(source: Path, target: Path) -> Path:
        lock = DatabaseLock(source)
        if not lock.acquire(timeout=_LOCK_SECONDS):
            raise BlockingIOError("元DB を取得の道具が使用中です。終わってから実行してください。")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        finally:
            lock.release()
        return target

    def build(self, copy: Path, first_day: date) -> TrainingData:
        if Path(copy).resolve() == db.JRA.path.resolve():
            raise ValueError("元DB そのものは開きません。元DB の写しを渡してください")
        self._figure_cache.mkdir(parents=True, exist_ok=True)
        with db.open_db(copy, use_lock=False) as con:
            builder = race_day_dataset_builder(con, self._figure_cache)
            return builder.build_training_data(TrainingPeriod(WARMUP_FIRST_DAY, first_day, _FAR_VALID, _FAR_TEST))
