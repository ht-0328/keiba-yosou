"""締め切りの見立ての期待値と単勝の狙い馬（notice/close_value.py）のテスト。馬と数字は架空。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import close_value  # noqa: E402


def test_期待値は_確率にオッズと動きの予想を掛ける_動きの予想は幅に収める() -> None:
    chance, odds = pd.Series([0.20, 0.10, 0.10, 0.02]), pd.Series([5.0, 20.0, 20.0, 100.0])
    drift = pd.Series([0.0, np.log(0.8), -9.0, 0.0])                    # 2頭目は 2 割下がる見込み、3頭目は外れた予想
    found = close_value.values(chance, odds, drift, close_value.ANY)    # 条件の無い決まりは、全部の馬に値を付ける
    assert found.iloc[0] == pytest.approx(1.0) and found.iloc[1] == pytest.approx(1.6)
    assert found.iloc[2] == pytest.approx(2.0 * np.exp(-close_value.CLIP)) and found.iloc[3] == pytest.approx(2.0)
    south = close_value.values(chance, odds, drift)                     # 南関東の決まり: オッズが下がる見込みの馬と、確率が下限より低い馬は選ばない
    assert south.iloc[0] == pytest.approx(1.0) and south.iloc[1:].isna().all()


def test_狙い馬は_線以上でいちばん高い馬_いないレースは入らない() -> None:
    table = pd.DataFrame({"race_id": ["a", "a", "a", "b", "b", "c", "c"], "horse_no": [1, 2, 3, 1, 2, 5, 4],
                          close_value.COLUMN: [1.35, 1.80, np.nan, 1.29, 0.70, 1.50, 1.50]})
    assert close_value.picks(table).to_dict() == {"a": 2, "c": 4}       # b は線に届かない。同じ値なら馬番の小さい馬
    assert close_value.picks(table, 1.2).to_dict() == {"a": 2, "b": 1, "c": 4}


def test_1レースの狙い馬_列の無いときと_決まりの無い対象には無い() -> None:
    horses = pd.DataFrame({"horse_no": [1, 2, 3], "p_win": [0.35, 0.35, 0.30], close_value.COLUMN: [0.9, 1.4, 1.31]})
    assert close_value.pick(horses, base.SOUTH) == 2
    assert close_value.pick(horses.assign(**{close_value.COLUMN: [0.9, 1.1, np.nan]}), base.SOUTH) is None
    assert close_value.pick(horses.drop(columns=close_value.COLUMN), base.SOUTH) is None and close_value.pick(horses.head(0), base.SOUTH) is None
    assert close_value.pick(horses, base.BANEI) is None          # ばんえいには、単勝の狙い馬の決まりが無い


def test_南関東は_固い型のレースと_型を決められないレースでは選ばない() -> None:
    horses = pd.DataFrame({"horse_no": [1, 2, 3], "p_win": [0.35, 0.35, 0.30], close_value.COLUMN: [0.9, 1.4, 1.31]})
    assert close_value.pick(horses.assign(p_win=[0.50, 0.30, 0.20]), base.SOUTH) is None          # 勝つ確率1位が 40% 以上
    assert close_value.pick(horses.assign(p_win=[0.70, 0.70, 0.60]), base.SOUTH) == 2             # 確率は、足して 1 にそろえてから線と比べる（1位は 35%）
    assert close_value.pick(horses.drop(columns="p_win"), base.SOUTH) is None and close_value.pick(horses.assign(p_win=[0.35, np.nan, 0.30]), base.SOUTH) is None
    assert close_value.pick(horses.assign(p_win=[0.50, 0.30, 0.20]), base.KOCHI_FINAL) == 2       # 高知ファイナルの決まりには、型の条件が無い
    rule = close_value.RULES[base.SOUTH]
    assert (rule.line, rule.chance_min, rule.stay, rule.open_only, rule.tickets) == (1.3, 0.03, 0.0, True, ("単勝", "複勝"))


def test_狙い馬の買い目は_南関東だけ_発売のある券種を100円ずつ() -> None:
    horses = pd.DataFrame({"horse_no": [1, 2, 3], "p_win": [0.35, 0.35, 0.30], close_value.COLUMN: [0.9, 1.4, 1.31]})
    assert close_value.bets(horses, base.SOUTH, {"単勝", "複勝", "枠連"}) == [("単勝", 2, 0, 0, 100), ("複勝", 2, 0, 0, 100)]
    assert close_value.bets(horses, base.SOUTH, {"単勝", "枠連"}) == [("単勝", 2, 0, 0, 100)]          # 複勝の発売が無いレース
    assert close_value.bets(horses.assign(p_win=[0.50, 0.30, 0.20]), base.SOUTH, {"単勝", "複勝"}) == []          # 狙い馬がいない
    assert close_value.bets(horses, base.KOCHI_FINAL, {"単勝", "複勝"}) == [] and close_value.bets(horses, base.BANEI, {"単勝", "複勝"}) == []          # 狙い馬を印にだけ使う対象・決まりの無い対象


def test_高知ファイナルの決まりは_線が低く_確率とオッズの動きの条件が付く() -> None:
    rule = close_value.RULES[base.KOCHI_FINAL]
    chance, odds = pd.Series([0.20, 0.02, 0.10, 0.10]), pd.Series([6.0, 80.0, 12.0, 11.0])
    drift = pd.Series([0.0, 0.1, -0.01, 0.0])                           # 2頭目は確率が低い。3頭目はオッズが下がる見込み
    found = close_value.values(chance, odds, drift, rule)
    assert found.iloc[0] == pytest.approx(1.2) and np.isnan(found.iloc[1]) and np.isnan(found.iloc[2]) and found.iloc[3] == pytest.approx(1.1)
    assert close_value.values(chance, odds, drift, close_value.ANY).notna().all()        # 条件の無い決まりなら、全部の馬に値がある
    horses = pd.DataFrame({"horse_no": [1, 2, 3, 4], close_value.COLUMN: found})
    assert close_value.pick(horses, base.KOCHI_FINAL) == 1 and close_value.pick(horses, base.SOUTH) is None          # 南関東の線（1.3）には届かない
    assert close_value.pick(horses.assign(**{close_value.COLUMN: [0.99, np.nan, np.nan, 0.5]}), base.KOCHI_FINAL) is None
    assert "オッズが下がらない見込み" in rule.means and rule.means != close_value.RULES[base.SOUTH].means


def test_交流重賞の決まりは_線が1で_確率が10パーセント以上_オッズの動きの条件は無い() -> None:
    rule = close_value.RULES[base.GRADED]
    chance, odds = pd.Series([0.20, 0.09, 0.10, 0.50]), pd.Series([6.0, 30.0, 12.0, 1.8])
    drift = pd.Series([0.0, 0.0, -0.1, 0.0])                            # 2頭目は確率が低い。3頭目はオッズが下がる見込み（条件には無いが、値は下がる）
    found = close_value.values(chance, odds, drift, rule)
    assert found.iloc[0] == pytest.approx(1.2) and np.isnan(found.iloc[1]) and found.iloc[2] == pytest.approx(1.2 * np.exp(-0.1)) and found.iloc[3] == pytest.approx(0.9)
    horses = pd.DataFrame({"horse_no": [1, 2, 3, 4], close_value.COLUMN: found})
    assert close_value.pick(horses, base.GRADED) == 1 and close_value.pick(horses.tail(1), base.GRADED) is None          # 線（1.0）に届かない馬だけなら、いない
    assert (rule.line, rule.chance_min, rule.stay) == (1.0, 0.10, None) and "10%" in rule.means
    assert rule.teacher == "both" and close_value.RULES[base.KOCHI_FINAL].teacher == "all"          # 先生の形は、対象ごとに違う
