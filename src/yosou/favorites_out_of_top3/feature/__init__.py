"""この予想の特徴量の一覧（設計書 09）。

特徴量を作るクラス（``FeatureBuilder``・まとまり A〜N）は ``yosou.shared.feature``。まとまり J（人気と人気の履歴）は
穴馬の予想とも共通なので、そこにある。ここには、A〜I に J・K・L を足した一覧と、当日のモデルがそれに N・M を足した一覧を置く。

| 名前 | 中身 |
|---|---|
| ``CATALOG`` | 前日のモデルの特徴量 82個の一覧（``BASE_FEATURES`` + ``POPULARITY_FEATURES`` + ``ODDS_FEATURES`` + ``PEOPLE_MARKET_FEATURES``）。展開の予想も、この一覧の学習データを材料に使う |
| ``RACE_DAY_FEATURES`` | 当日のモデルだけが足す特徴量 206個（N. 券種ごとのオッズから見た支持の6個と、M. 馬の力の材料のうち名前の重ならない 200個） |
| ``RACE_DAY_CATALOG`` | 当日のモデルの特徴量 288個の一覧（``CATALOG`` + ``RACE_DAY_FEATURES``） |
"""

from yosou.shared.feature import (
    ABILITY_FEATURES,
    BASE_FEATURES,
    ODDS_FEATURES,
    PEOPLE_MARKET_FEATURES,
    POOL_SUPPORT_FEATURES,
    POPULARITY_FEATURES,
    Feature,
    FeatureCatalog,
)

#: 前日のモデルの特徴量の一覧（まとまり A〜I と J・K・L）。K（単勝オッズから見た評価）は前日から使う（既存モデルの修正計画の 1）。
#: L（騎手・調教師・血統の市場に対する成績）は木曜から使う（2026-09-30 に採用）。
CATALOG = FeatureCatalog(BASE_FEATURES + POPULARITY_FEATURES + ODDS_FEATURES + PEOPLE_MARKET_FEATURES)

#: 当日のモデルだけが足す特徴量（206個）。全頭の予想（近走と適性から3着以内を予想）の当日のモデルが足している材料と同じもの。
#: N（券種ごとのオッズから見た支持の6個。馬単・3連単などのオッズから見た評価と、単勝オッズから見た評価の食い違い）と、
#: M（馬の力の材料のうち、``CATALOG`` と名前の重ならない 200個）。危険と判定した1番人気のうち、来た馬と来なかった馬を
#: 分けていたのがこの材料で、足すと危険度の見分ける力が上がった（設計書 15）。
RACE_DAY_FEATURES: tuple[Feature, ...] = POOL_SUPPORT_FEATURES + tuple(
    feature for feature in ABILITY_FEATURES if feature.name not in CATALOG.names
)

#: 当日のモデルの特徴量の一覧（288個）。前日のモデルは ``CATALOG`` のまま（M を前日のモデルに足す形は確かめていない）。
RACE_DAY_CATALOG = FeatureCatalog(CATALOG.features + RACE_DAY_FEATURES)

__all__ = ["CATALOG", "RACE_DAY_CATALOG", "RACE_DAY_FEATURES"]
