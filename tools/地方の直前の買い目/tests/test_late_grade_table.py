"""LateGradeTable（期待度ごとの、軸の馬の単勝の成績）のテスト。値は架空。"""

from __future__ import annotations

import pandas as pd

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_grade_table import LateGradeTable

from 地方の直前の買い目.testing.late_race import race


def _scored() -> pd.DataFrame:
    """軸はどのレースも 5番（12頭）。A は線以上（S）、B は 0.9（A）、C は 0.6（B）、D は 0.3（C）。E は払戻の表に無い。"""
    races = [("A", "2024-07-01", 0.70, 1.2), ("B", "2024-07-02", 0.54, 1.2), ("C", "2025-01-05", 0.70, 0.6), ("D", "2025-01-06", 0.18, 1.2),
             ("E", "2025-01-07", 0.90, 1.5)]
    return pd.concat([race({5: likeness}, {5: payback}).assign(**{c.RACE_ID: rid, c.RACE_DATE: day}) for rid, day, likeness, payback in races],
                     ignore_index=True)


def _wins() -> pd.DataFrame:
    return pd.DataFrame({"race_id": ["A", "B", "C", "D"], "horse_no": [5, 2, 5, 1], "payout": [1500, 300, 400, 250]})


def test_レースごとに軸の馬を選び_線への近さで等級を付ける() -> None:
    races = LateGradeTable().races(_scored(), _wins()).set_index(c.RACE_ID)
    assert list(races.index) == ["A", "B", "C", "D"]                       # E は結果が無いので数えない
    assert races[c.HORSE_NO].tolist() == [5, 5, 5, 5] and races["grade"].tolist() == ["S", "A", "B", "C"]
    assert races["payout"].tolist() == [1500.0, 0.0, 400.0, 0.0]


def test_表は_全体と年ごとに_等級の行を並べる() -> None:
    table = LateGradeTable().table(_scored(), _wins(), "題")
    assert table.rows[0] == ["全体", "S", 1, "25.0%", "100.0%", "1500.0%"]
    assert table.rows[1] == ["全体", "A", 1, "25.0%", "0.0%", "0.0%"]
    assert table.rows[4] == ["2024年", "S", 1, "50.0%", "100.0%", "1500.0%"]
    assert table.rows[6] == ["2024年", "B", 0, "—", "—", "—"]
    assert table.rows[10] == ["2025年", "B", 1, "50.0%", "100.0%", "400.0%"]
