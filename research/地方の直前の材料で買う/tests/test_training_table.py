"""学習用の表の作り方のうち、表の顔ぶれを通知のときにそろえる部品を、架空の値で確かめる。"""

from __future__ import annotations

import pandas as pd

from 地方の直前の買い目 import late_columns as c

from 地方の直前の材料で買う.analysis.training_table import STALE_MINUTES, same_field


def _now() -> pd.DataFrame:
    """今の断面にオッズのあった馬。レース a は 3頭、レース b は 2頭。"""
    return pd.DataFrame({"key": ["a", "a", "a", "b", "b"], c.HORSE_NO: [1, 2, 3, 1, 2], c.ODDS_NOW: [2.0, 4.0, 8.0, 1.5, 3.0]})


def test_今の断面にいた馬が全部そろっているレースだけを残す() -> None:
    table = pd.DataFrame({"key": ["a", "a", "b", "b"], c.HORSE_NO: [1, 2, 1, 2]})   # レース a は 3番が抜けている（取消・除外など）
    kept = same_field(table, _now())
    assert kept["key"].tolist() == ["b", "b"] and kept[c.HORSE_NO].tolist() == [1, 2]


def test_全部そろっていれば何も外さない_着順の無い馬も行として数える() -> None:
    table = pd.DataFrame({"key": ["a", "a", "a", "b", "b"], c.HORSE_NO: [1, 2, 3, 1, 2], "finish": [1.0, None, 2.0, 2.0, 1.0]})
    assert len(same_field(table, _now())) == 5                                    # a の 2番は着順が無い（競走中止）が、買えた馬なので残っている


def test_今の断面は_当日の予想に渡したオッズと同じ時刻() -> None:
    assert STALE_MINUTES == 12                                                    # pred-stale12 の 12分前。変えるなら予想の作り直しとそろえる
