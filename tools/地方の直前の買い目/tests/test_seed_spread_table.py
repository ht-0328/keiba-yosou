"""乱数の種ごとの成績の表のテスト。買い目と払戻は架空。"""

from __future__ import annotations

import pandas as pd

from 地方の直前の買い目.late_settlement import COLUMNS
from 地方の直前の買い目.seed_spread_table import AGREED, SPLIT, SeedSpreadTable

#: 買った額は、どの馬も 単勝 100円・ほかの券種 200円ずつ（合計 1,100円）。
_COSTS = {"win_cost": 100, "exacta_cost": 200, "trifecta_cost": 200, "wide_cost": 200, "quinella_cost": 200, "trio_cost": 200}


def _settled(picks: list[tuple[str, int, float]]) -> pd.DataFrame:
    """（レースID, 軸の馬番, 単勝の払戻）の並びから成績の表を作る。ほかの券種の払戻は 0。"""
    rows = [{"race_id": rid, "day": pd.Timestamp(f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"), "horse_no": horse_no, **_COSTS, "win_back": back,
             "exacta_back": 0.0, "trifecta_back": 0.0, "wide_back": 0.0, "quinella_back": 0.0, "trio_back": 0.0} for rid, horse_no, back in picks]
    return pd.DataFrame(rows, columns=list(COLUMNS))


A, B, C = "2026120244120105", "2026120244120106", "2026120344120107"


def test_組ごとの成績と_基準の買い目をそろったレースと割れたレースに分けた成績を出す() -> None:
    settled = {
        "種 1": _settled([(A, 3, 550.0), (B, 4, 0.0), (C, 5, 2200.0)]),
        "種 2": _settled([(A, 3, 550.0), (B, 6, 0.0)]),                   # B は軸が違う・C は見送り
    }
    lines = {row[0]: row for row in SeedSpreadTable().table(settled).rows}
    assert lines["種 1"][1:5] == [3, "66.7%", "916.7%", "83.3%"]           # 3レース・単勝 2/3・単勝 2,750 ÷ 300・合計 2,750 ÷ 3,300
    assert lines["種 2"][1:5] == [2, "50.0%", "275.0%", "25.0%"]
    assert lines[AGREED][1:5] == [1, "100.0%", "550.0%", "50.0%"]          # 軸も同じなのは A だけ
    assert lines[SPLIT][1:5] == [2, "50.0%", "1100.0%", "100.0%"]          # B（軸が違う）と C（片方だけ勝負）


def test_買ったレースの無い組は_数を0にして成績を出さない() -> None:
    settled = {"種 1": _settled([(A, 3, 550.0)]), "種 2": _settled([])}
    lines = {row[0]: row for row in SeedSpreadTable().table(settled).rows}
    assert lines["種 2"] == ["種 2", 0, "—", "—", "—", "—"]
    assert lines[AGREED][1] == 0 and lines[SPLIT][1] == 1
