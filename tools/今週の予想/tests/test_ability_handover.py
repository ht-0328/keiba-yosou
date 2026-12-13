"""AbilityHandover（全頭の当日の予想の馬の力の材料を、危険な人気馬の判定に渡す表にする）のテスト。値は架空。"""

from __future__ import annotations

import pandas as pd
import pytest

from yosou.favorites_out_of_top3.dataset import RACE_DAY_ABILITY_NAMES
from yosou.shared.dataset import column_names as ids
from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow import ExplainedPrediction

from 今週の予想.ability_handover import AbilityHandover

HORSES = ["2019100001", "2019100002", "2019100003"]


def _explained(timing: PredictionTiming, names: list[str]) -> ExplainedPrediction:
    """3頭の予測の結果。特徴量は ``names`` の列で、値は行の番号 + 列の番号 / 1000。"""
    index = pd.Index([10, 11, 12])
    features = pd.DataFrame({name: [row + column / 1000 for row in range(3)] for column, name in enumerate(names)}, index=index)
    table = pd.DataFrame({ids.HORSE_ID: HORSES}, index=index)
    return ExplainedPrediction(table=table, features=features, contributions=pd.DataFrame(index=index), timing=timing)


def test_当日の予想の馬の力の材料を馬ごとの表にする() -> None:
    names = ["人気順位", *RACE_DAY_ABILITY_NAMES]   # 全頭の予想の特徴量には、馬の力の材料のほかの列もある
    table = AbilityHandover().table(_explained(PredictionTiming.RACE_DAY, names))
    assert table is not None
    assert list(table.columns) == ["horse_id", *RACE_DAY_ABILITY_NAMES]
    assert table["horse_id"].tolist() == HORSES
    # 値は全頭の予想の特徴量のまま（2頭目の、馬の力の材料の最初の列）
    assert table.loc[1, RACE_DAY_ABILITY_NAMES[0]] == pytest.approx(1 + 1 / 1000)


@pytest.mark.parametrize("timing", [PredictionTiming.THURSDAY, PredictionTiming.DAY_BEFORE])
def test_当日でない予想からは渡さない(timing: PredictionTiming) -> None:
    assert AbilityHandover().table(_explained(timing, list(RACE_DAY_ABILITY_NAMES))) is None


def test_馬の力の材料を使わないモデルで予測したレースでは渡さない() -> None:
    # 券種のオッズが無いレースは、馬の力の材料を持たないモデルで予測するので、特徴量に列がそろわない
    names = list(RACE_DAY_ABILITY_NAMES[:-1])
    assert AbilityHandover().table(_explained(PredictionTiming.RACE_DAY, names)) is None
