"""GivenAbilityFeatures（作ってある馬の力の材料の表を、出走の行に付ける）のテスト。値は架空。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from yosou.shared.feature.group import GivenAbilityFeatures

COLUMNS = ("指数の平均", "指数の順位")


def test_表の値を出走の行の並びと_index_で付ける():
    table = pd.DataFrame({"horse_id": ["B", "A"], "指数の平均": [52.0, 61.5], "指数の順位": [2.0, 1.0], "使わない列": [9.0, 9.0]})
    entries = pd.DataFrame({"horse_id": ["A", "B"]}, index=[7, 3])
    built = GivenAbilityFeatures(COLUMNS, table).build(SimpleNamespace(entries=entries))
    assert list(built.columns) == list(COLUMNS)
    assert list(built.index) == [7, 3]
    assert built.loc[7].tolist() == [61.5, 1.0] and built.loc[3].tolist() == [52.0, 2.0]


def test_表に無い馬の行は欠損値にする():
    table = pd.DataFrame({"horse_id": [101], "指数の平均": [50.0], "指数の順位": [1.0]})   # 馬の ID が数でも、文字にそろえて突き合わせる
    entries = pd.DataFrame({"horse_id": ["101", "202"]})
    built = GivenAbilityFeatures(COLUMNS, table).build(SimpleNamespace(entries=entries))
    assert built.loc[0].tolist() == [50.0, 1.0]
    assert np.isnan(built.loc[1]).all()
