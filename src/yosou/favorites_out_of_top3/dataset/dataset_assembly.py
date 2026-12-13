"""この予想の決めごとを渡して、共通の ``DatasetBuilder`` を組み立てる。"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from yosou.shared.dataset import DatasetBuilder, HistoryRecordsLoader, RaceRecordsLoader
from yosou.shared.dataset.ability_sources_loader import AbilitySourcesLoader
from yosou.shared.dataset.pool_probability_loader import PoolProbabilityLoader
from yosou.shared.feature import PEOPLE_WINDOW_DAYS, POOL_SUPPORT_NAMES, EntryColumns, FeatureBuilder, PredictionTiming
from yosou.shared.feature.group import (
    AptitudeFeatures,
    GivenAbilityFeatures,
    HorseAbilityFeatures,
    HorseFeatures,
    OddsFeatures,
    PedigreeFeatures,
    PeopleFeatures,
    PeopleMarketFeatures,
    PoolSupportFeatures,
    PopularityHistoryFeatures,
    PreviousRunFeatures,
    RaceConditionFeatures,
    RecentFormFeatures,
    WorkoutFeatures,
)
from yosou.shared.repository import MarketRunRepository
from yosou.shared.repository.speed_figure_repository import DEFAULT_FOLDER

from ..feature import CATALOG, RACE_DAY_CATALOG, RACE_DAY_FEATURES
from .column_names import FAVORITE_BAND
from .favorite_rule import FavoriteRule
from .favorite_selector import FavoriteSelector
from .out_of_top3_baseline import OutOfTop3Baseline
from .out_of_top3_target_builder import OutOfTop3TargetBuilder

#: ``FeatureBuilder`` に渡すまとまり（G 以外）。共通の A〜F・H・I に、共通の J（人気の履歴）と K（単勝オッズ）と
#: L（騎手・調教師・血統の市場に対する成績）を足す。
_FEATURE_GROUPS = (
    RaceConditionFeatures(), HorseFeatures(), PeopleFeatures(), PreviousRunFeatures(),
    RecentFormFeatures(), AptitudeFeatures(), PedigreeFeatures(), WorkoutFeatures(),
    PopularityHistoryFeatures(), OddsFeatures(), PeopleMarketFeatures(),
)
#: 当日のモデルだけが使う M（馬の力の材料）の列の名前（``RACE_DAY_FEATURES`` から、N の6個を除いたもの）。
RACE_DAY_ABILITY_NAMES: tuple[str, ...] = tuple(feature.name for feature in RACE_DAY_FEATURES if feature.name not in POOL_SUPPORT_NAMES)
#: 当日のモデルのまとまり（前日のまとまりに、N. 券種ごとのオッズから見た支持と M. 馬の力の材料を足す）。
_RACE_DAY_FEATURE_GROUPS = (*_FEATURE_GROUPS, PoolSupportFeatures(), HorseAbilityFeatures(RACE_DAY_ABILITY_NAMES))
#: 出走の行から、学習データの評価用の列と予測の結果に残す列（人気帯。帯ごとに学ぶのと、出力の表に使う）。
_EXTRA_COLUMNS = EntryColumns({FAVORITE_BAND: FAVORITE_BAND})


def _market_runs(con: duckdb.DuckDBPyConnection) -> MarketRunRepository:
    """L（騎手・調教師・血統の市場に対する成績）の材料の、過去の全出走を読むリポジトリ。"""
    return MarketRunRepository(con, PEOPLE_WINDOW_DAYS)


def dataset_builder(con: duckdb.DuckDBPyConnection) -> DatasetBuilder:
    """元DB への接続から、この予想の学習データ・予測用データを作るクラスを組み立てる。

    この予想の決めごとは3つ: 人気馬の行だけを入れる（``FavoriteSelector``）、4着以下なら 1
    （``OutOfTop3TargetBuilder``）、特徴量に まとまり J・K・L を足す（``CATALOG`` と ``_FEATURE_GROUPS``。
    L の材料の過去の全出走は ``MarketRunRepository`` で読む）。
    ほかの予想は、同じ ``DatasetBuilder`` に別のクラスを渡す（設計書 04）。

    オッズから見た4着以下の確率（``OutOfTop3Baseline``）を出発点にして、「同じオッズの馬より負けやすいか」だけを学ぶ
    （既存モデルの修正計画の 1「人気馬の4着以下」）。基準は人気馬に絞る前の全頭のオッズで作る。
    """
    return DatasetBuilder(
        HistoryRecordsLoader(con, market_runs=_market_runs(con)), RaceRecordsLoader(con, market_runs=_market_runs(con)),
        FavoriteSelector(FavoriteRule()), OutOfTop3TargetBuilder(),
        FeatureBuilder(CATALOG, _FEATURE_GROUPS), _EXTRA_COLUMNS, baseline=OutOfTop3Baseline(),
    )


def race_day_dataset_builder(con: duckdb.DuckDBPyConnection, figure_folder: Path = DEFAULT_FOLDER) -> DatasetBuilder:
    """当日のモデルの学習データ・予測用データを作るクラス（``dataset_builder`` の 82個に N と M を足した ``RACE_DAY_CATALOG``）。

    行の選び方・目的変数・基準は ``dataset_builder`` と同じ。ローダーには、L の過去の全出走（``MarketRunRepository``）に加えて、
    N の券種ごとのオッズから見た確率（``PoolProbabilityLoader``。終わったレースは確定、これから走るレースは締め切り前の最新の断面）と、
    M の元の記録（``AbilitySourcesLoader``）を渡す。``figure_folder`` はスピード指数をとっておく場所（テストでは一時フォルダを渡す）。
    特徴量は人気馬に絞る前の全頭で作るので、M の「同じレースの馬との比べ」は出走する全頭の中での順位になる。
    """
    pools, sources = PoolProbabilityLoader(con), AbilitySourcesLoader(con, figure_folder)
    return DatasetBuilder(
        HistoryRecordsLoader(con, market_runs=_market_runs(con), ability_sources=sources, pool_probabilities=pools),
        RaceRecordsLoader(con, market_runs=_market_runs(con), ability_sources=sources, pool_probabilities=pools),
        FavoriteSelector(FavoriteRule()), OutOfTop3TargetBuilder(),
        FeatureBuilder(RACE_DAY_CATALOG, _RACE_DAY_FEATURE_GROUPS), _EXTRA_COLUMNS, baseline=OutOfTop3Baseline(),
    )


def given_ability_dataset_builder(con: duckdb.DuckDBPyConnection, ability: pd.DataFrame) -> DatasetBuilder:
    """当日のモデルの予測用データを、M を作り直さずに作るクラス（1レースの予測だけに使う。学習には使わない）。

    ``ability`` は、同じレースを同じ時点で予測した全頭の当日の予想が作った M の表（1行 = 1頭。列は ``horse_id`` と
    ``RACE_DAY_ABILITY_NAMES``）。M は過去の全出走から作るので時間がかかり、全頭の予想と同じ値になるので、受け取って付けるだけにする
    （``GivenAbilityFeatures``）。M の元の記録は読まない。ほかは ``race_day_dataset_builder`` と同じ。
    """
    pools = PoolProbabilityLoader(con)
    groups = (*_FEATURE_GROUPS, PoolSupportFeatures(), GivenAbilityFeatures(RACE_DAY_ABILITY_NAMES, ability))
    return DatasetBuilder(
        HistoryRecordsLoader(con, market_runs=_market_runs(con), pool_probabilities=pools),
        RaceRecordsLoader(con, market_runs=_market_runs(con), pool_probabilities=pools),
        FavoriteSelector(FavoriteRule()), OutOfTop3TargetBuilder(),
        FeatureBuilder(RACE_DAY_CATALOG, groups), _EXTRA_COLUMNS, baseline=OutOfTop3Baseline(),
    )


def dataset_builder_at(con: duckdb.DuckDBPyConnection, timing: PredictionTiming,
                       figure_folder: Path = DEFAULT_FOLDER, ability: pd.DataFrame | None = None) -> DatasetBuilder:
    """その時点のモデルの学習データ・予測用データを作るクラス（当日は ``race_day_dataset_builder``、ほかは ``dataset_builder``）。

    ``ability`` を渡すと、当日は M を作り直さずにその表から付ける（``given_ability_dataset_builder``。1レースの予測だけ）。
    """
    if timing is not PredictionTiming.RACE_DAY:
        return dataset_builder(con)
    if ability is not None:
        return given_ability_dataset_builder(con, ability)
    return race_day_dataset_builder(con, figure_folder)


def dataset_builders(con: duckdb.DuckDBPyConnection, figure_folder: Path = DEFAULT_FOLDER) -> dict[PredictionTiming, DatasetBuilder]:
    """学習する2つの時点（前日・当日）→ その時点の学習データを作るクラス。"""
    return {timing: dataset_builder_at(con, timing, figure_folder)
            for timing in (PredictionTiming.DAY_BEFORE, PredictionTiming.RACE_DAY)}
