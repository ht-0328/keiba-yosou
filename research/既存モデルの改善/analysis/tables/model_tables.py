"""4つの予想の学習データの作り方と、作る期間（と、当日のモデルの材料の表・材料の実験の表）。重賞の予想の表は ``stakes_rebuild/``。"""

from __future__ import annotations

from datetime import date

from yosou.favorites_out_of_top3.dataset import dataset_builder as favorites_builder
from yosou.favorites_out_of_top3.dataset import race_day_dataset_builder as favorites_race_day_builder
from yosou.favorites_out_of_top3.feature import CATALOG as FAVORITES_CATALOG
from yosou.favorites_out_of_top3.feature import RACE_DAY_CATALOG as FAVORITES_RACE_DAY_CATALOG
from yosou.shared.dataset.form_aptitude_assembly import dataset_builder as form_builder
from yosou.shared.feature.form_aptitude_catalog import CATALOG as FORM_CATALOG
from yosou.longshots_in_top3.dataset import dataset_builder as longshots_builder
from yosou.longshots_in_top3.feature import CATALOG as LONGSHOTS_CATALOG
from yosou.shared.dataset import TrainingPeriod
from yosou.shared.feature import FeatureCatalog
from yosou.upset_level.dataset import UpsetLevel, race_dataset_builder
from yosou.upset_level.feature import CATALOG as UPSET_CATALOG

from ..experiments.experiment_table_builder import experiment_features
from .model_table_spec import ModelTableSpec

#: 学習データを作る期間。ウォームアップは 2016年（DB にある最初の年）、サンプルは 2017年1月から。
#: 使うのはウォームアップと学習の始まりだけで、検証・テストの始まりは期間の後のダミー（区切りは検証の側で決める）。
TABLE_PERIOD = TrainingPeriod(date(2016, 1, 1), date(2017, 1, 1), date(2027, 1, 1), date(2027, 1, 2))
#: 重賞の予想の学習データを作る期間。重賞は1年に約125レースしかないので、予想の設計（設計書 08 の 4）と同じく、
#: ウォームアップは 2011年（特別競走番号でレースを同定できると確かめた最初の年）、サンプルは 2012年1月から。
STAKES_TABLE_PERIOD = TrainingPeriod(date(2011, 1, 1), date(2012, 1, 1), date(2027, 1, 1), date(2027, 1, 2))
#: 荒れ具合の予想の学習データを作る期間。予想の学習の既定（2026-09-30 に 2017年から延ばした。荒れ具合の設計書 15 の 5）と同じく、
#: ウォームアップは 2011年、サンプルは 2012年1月から。
UPSET_TABLE_PERIOD = TrainingPeriod(date(2011, 1, 1), date(2012, 1, 1), date(2027, 1, 1), date(2027, 1, 2))

#: 人気馬の予想の、当日のモデルの材料の表の名前。
FAVORITES_RACE_DAY = "favorites_race_day"

MODEL_TABLES: tuple[ModelTableSpec, ...] = (
    ModelTableSpec("form_aptitude_top3", "近走と適性から3着以内を予想（全頭）", form_builder, FORM_CATALOG),
    ModelTableSpec("longshots_in_top3", "穴馬が3着以内に入るかを予想", longshots_builder, LONGSHOTS_CATALOG),
    ModelTableSpec("favorites_out_of_top3", "人気馬が4着以下になるかを予想", favorites_builder, FAVORITES_CATALOG),
    ModelTableSpec("upset_level", "レースの荒れ具合を4段階で予想", race_dataset_builder, UPSET_CATALOG,
                   UpsetLevel.class_labels(), period=UPSET_TABLE_PERIOD),
)


#: 当日のモデルの材料で作る表（``build_tables.py --only <名前>`` で作る。既定では作らない）。人気馬の予想の当日のモデルは、
#: 前日のモデルの材料（``favorites_out_of_top3`` の表）に、券種ごとのオッズから見た支持と馬の力の材料を足して学ぶ。
RACE_DAY_TABLES: tuple[ModelTableSpec, ...] = (
    ModelTableSpec(FAVORITES_RACE_DAY, "人気馬が4着以下になるかを予想（当日のモデルの材料）", favorites_race_day_builder,
                   FAVORITES_RACE_DAY_CATALOG),
)


def _not_built_from_the_database(con):
    raise ValueError("form_experiments は build_experiments.py で作る（build_tables.py では作らない）")


#: 材料の実験の表（全頭の学習データに、実験の材料と区分の列を足したもの。build_experiments.py で作る）。
EXPERIMENT_TABLES: tuple[ModelTableSpec, ...] = (
    ModelTableSpec("form_experiments", "全頭の予想（材料を足す実験）", _not_built_from_the_database,
                   FeatureCatalog(FORM_CATALOG.features + experiment_features())),
)


def spec_named(name: str) -> ModelTableSpec:
    """名前から ``ModelTableSpec`` を引く（当日のモデルの材料の表・実験の表も）。重賞の予想の表は ``stakes_rebuild.rebuild_table_named``。
    知らなければ ``ValueError``。"""
    known = (*MODEL_TABLES, *RACE_DAY_TABLES, *EXPERIMENT_TABLES)
    for spec in known:
        if spec.name == name:
            return spec
    names = " / ".join(spec.name for spec in known)
    raise ValueError(f"知らない予想です: {name}（{names}）")
