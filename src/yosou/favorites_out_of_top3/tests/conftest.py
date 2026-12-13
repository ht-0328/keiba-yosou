"""この予想のテストの準備。実DB は使わず、合成DB（架空の1シーズン）だけを使う。

合成DB（``season_db``）・速い設定（``fast_settings_path``）・期間（``season_period``）は
``src/yosou/conftest.py``。ここには、この予想の組み立てで作るものを置く。

| フィクスチャ | 中身 |
|---|---|
| ``figure_cache`` | スピード指数をとっておく一時フォルダ（本物の ``reports/能力指数/cache/`` を書き換えない） |
| ``training_data`` | 前日のモデルの学習データ（人気馬の行・4着以下・特徴量 A〜I と J・K・L） |
| ``race_day_training_data`` | 当日のモデルの学習データ（上に N と M を足したもの） |
| ``trained`` | 学習の流れを1回通した結果（モデルを置いたフォルダと、時点 →（人気帯, ``TrainingReport``）の並び） |
"""

from __future__ import annotations

from pathlib import Path

import pytest

from 共通 import db

from yosou.shared.dataset import TrainingData, TrainingPeriod
from yosou.shared.evaluation import TrainingReport
from yosou.shared.feature import PredictionTiming

from ..dataset import dataset_builder, dataset_builders, race_day_dataset_builder
from ..setting import DEFAULT_SETTINGS_PATH
from ..workflow import TimedTraining


@pytest.fixture(scope="session")
def figure_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """スピード指数をとっておく一時フォルダ。"""
    return tmp_path_factory.mktemp("figures")


@pytest.fixture(scope="session")
def training_data(season_db: Path, season_period: TrainingPeriod) -> TrainingData:
    """架空の1シーズンの学習データ（人気馬の行だけ。前日のモデルの材料）。"""
    with db.open_db(season_db) as con:
        return dataset_builder(con).build_training_data(season_period)


@pytest.fixture(scope="session")
def race_day_training_data(season_db: Path, season_period: TrainingPeriod, figure_cache: Path) -> TrainingData:
    """架空の1シーズンの学習データ（人気馬の行だけ。当日のモデルの材料）。"""
    with db.open_db(season_db) as con:
        return race_day_dataset_builder(con, figure_cache).build_training_data(season_period)


@pytest.fixture(scope="session")
def trained(season_db: Path, fast_settings_path: Path, season_period: TrainingPeriod, figure_cache: Path,
            tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[PredictionTiming, list[tuple[str, TrainingReport]]]]:
    """時点ごと・人気帯ごとの学習を1回通して、モデルを置いたフォルダと、時点 →（人気帯, 学習の結果）の並びを返す。"""
    models = tmp_path_factory.mktemp("favorite-models")
    with db.open_db(season_db) as con:
        training = TimedTraining(dataset_builders(con, figure_cache), season_period, models, DEFAULT_SETTINGS_PATH)
        training_data = training.read_training_data()
    return models, training.train(training_data, fast_settings_path)
