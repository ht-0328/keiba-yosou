"""LateTrainingField（学習用の表から、通知のときと同じ条件にならないレースを外す）のテスト。値は架空。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_features import LateFeatures
from 地方の直前の買い目.late_training_field import ROWS_DIFFER, TOO_FEW, LateTrainingField
from 地方の直前の買い目.late_training_table import LateTrainingTable

from 地方の直前の買い目.testing.late_samples import material


def _table() -> pd.DataFrame:
    """8頭のレース 3つ・4頭のレース 1つ・頭数の列は 8 なのに 1頭の行が欠けたレース 1つ。"""
    full = material(races=3, heads=8)
    small = material(races=1, heads=4, start="2024-02-01")
    lost = material(races=1, heads=8, start="2024-03-01").iloc[:-1]
    return pd.concat([full, small, lost], ignore_index=True)


def test_行の数が頭数と違うレースと_5頭未満のレースを外す() -> None:
    rows = LateFeatures().build(_table())
    field = LateTrainingField()
    kept = field.keep(rows)
    assert kept[c.RACE_ID].nunique() == 3 and len(kept) == 24
    assert field.excluded(rows) == {TOO_FEW: 1, ROWS_DIFFER: 1}


def test_学習用の表を読むときに外し_外した数も分かる(tmp_path: Path) -> None:
    path = tmp_path / "学習用の表.pkl"
    _table().to_pickle(path)
    table = LateTrainingTable(path)
    assert table.load()[c.RACE_ID].nunique() == 3 and table.excluded() == {TOO_FEW: 1, ROWS_DIFFER: 1}
