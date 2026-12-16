"""LateRule（勝負のレースの線と買い目）と LatePick（券種ごとの組）のテスト。"""

from __future__ import annotations

import pandas as pd

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_flow import LateFlow
from 地方の直前の買い目.late_pick import LatePick
from 地方の直前の買い目.late_rule import LateRule

from 地方の直前の買い目.testing.late_race import race


def _head(likeness: dict[int, float], payback: dict[int, float]) -> pd.Series:
    """架空の12頭のレースの軸の馬（消 は除かない）。"""
    return LateRule().head(LateFlow.ranked(race(likeness, payback)))


def test_軸は_1番人気を除いた_買う馬らしさがいちばん高い馬_同じなら馬番の若い馬() -> None:
    assert _head({5: 0.7, 9: 0.7}, {})[c.HORSE_NO] == 5
    assert _head({1: 0.9, 5: 0.7}, {})[c.HORSE_NO] == 5                                      # 1番は 1番人気
    assert LateRule(head_popularity_from=1).head(LateFlow.ranked(race({1: 0.9, 5: 0.7}, {})))[c.HORSE_NO] == 1
    assert LateRule().head(LateFlow.ranked(race({}, {})).iloc[0:0]) is None


def test_勝負のレースは_頭数と支持と_軸の2つの値がそろって線を満たす() -> None:
    rule = LateRule()
    head = _head({5: 0.7}, {5: 1.2})
    assert rule.battle(head, 12, 0.6) and rule.battle(head, 11, 0.699) and not rule.battle(head, 10, 0.6)
    assert not rule.battle(head, 12, 0.70) and not rule.battle(head, 12, 0.8)                # 支持は線未満で買う
    assert rule.battle(_head({5: 0.55}, {5: 1.0}), 12, 0.6)
    assert not rule.battle(_head({5: 0.54}, {5: 1.2}), 12, 0.6) and not rule.battle(_head({5: 0.7}, {5: 0.99}), 12, 0.6)
    assert LateRule(field_min=9, share_line=0.9, likeness_line=0.5).battle(_head({5: 0.54}, {5: 1.2}), 10, 0.8)   # 線は変えられる


def test_線への近さは_4つの比のいちばん小さい値_見送りのレースは1未満() -> None:
    rule = LateRule()
    assert round(rule.closeness(_head({5: 0.9}, {5: 1.1}), 12, 0.5), 3) == 1.091    # min(0.9 / 0.55, 1.1 / 1.0, 12 / 11, 0.70 / 0.5)
    assert round(rule.closeness(_head({5: 0.9}, {5: 1.1}), 12, 0.67), 3) == 1.045   # 0.70 / 0.67
    assert round(rule.closeness(_head({5: 0.9}, {5: 0.7}), 12, 0.5), 3) == 0.7
    assert round(rule.closeness(_head({5: 0.33}, {5: 1.5}), 12, 0.5), 3) == 0.6
    assert round(rule.closeness(_head({5: 0.9}, {5: 1.1}), 12, 0.8), 3) == 0.875    # 0.70 / 0.8
    assert rule.closeness(_head({5: 0.9}, {5: 1.1}), 12, 0.70) == 0.9999            # 支持がちょうど線なら見送りなので、1 にしない


def test_見送りの理由は_線に届かなかったものを全部() -> None:
    rule = LateRule()
    assert rule.skip_reason(_head({5: 0.7}, {5: 1.2}), 12, 0.6) == ""
    assert rule.skip_reason(_head({5: 0.4}, {5: 0.9}), 9, 0.752) == (
        "9頭（11頭以上で買う）・1〜3番人気の支持 75.2%（70% 未満で買う）・買う馬らしさ 0.40（0.55 以上で買う）・戻りの見込み 0.90（1.00 以上で買う）")


def test_買い目は_軸から近い相手の1頭へ_3頭めは相手の4頭() -> None:
    rule = LateRule()
    pick = rule.pick(_head({5: 0.7}, {5: 1.2}), [2, 3, 4, 6, 8, 7])
    assert pick == LatePick(5, 9.0, 0.7, 1.2, (2, 3, 4, 6), (2,), (2,), (2,))
    assert pick.exactas() == [(5, 2)] and pick.trifectas() == [(5, 2, 3), (5, 2, 4), (5, 2, 6)]
    assert pick.trifecta_places() == ((2,), (3, 4, 6))                    # 通知には、3着の相手から 2着の馬を除いて書く
    assert pick.duos() == [(2, 5)] and pick.trios() == [(2, 3, 5), (2, 4, 5), (2, 5, 6)]   # 並びを問わない券種は、馬番の若い順
    assert pick.trio_places() == ((2,), (3, 4, 6))
    wide = LateRule(opponents=6, near_opponents=2).pick(_head({5: 0.7}, {5: 1.2}), [2, 3, 4, 6, 8, 7])
    assert wide.seconds == (2, 3) and len(wide.trifectas()) == 10         # 2着 2頭 × 3着 6頭（2着と同じ馬の組を除く）
    assert wide.trifecta_places() == ((2, 3), (2, 3, 4, 6, 8, 7))         # 2着が 2頭以上なら、3着の相手はそのまま書く
    assert wide.duos() == [(2, 5), (3, 5)] and len(wide.trios()) == 9     # 軸 − 2頭 − 6頭（同じ組は1つ）
    assert wide.trio_places() == ((2, 3), (2, 3, 4, 6, 8, 7))


def test_前の決まりで書いた買い目は_2着も3着も同じ相手から取り_複系の組は無い() -> None:
    old = LatePick(3, 15.0, 0.5, 1.1, (1, 2, 7, 4, 6), (1, 4))          # 3連単の 2着の指定も、ワイドと馬連の相手も無い
    combos = old.trifectas()
    assert len(combos) == 20 and all(combo[0] == 3 and combo[1] != combo[2] for combo in combos)
    assert old.trifecta_places() == ((1, 2, 7, 4, 6), (1, 2, 7, 4, 6))
    assert old.duos() == [] and old.trios() == []
    assert LatePick(3, 15.0, 0.5, 1.1, (1,)).trifectas() == []


def test_辞書にして戻せる() -> None:
    rule = LateRule()
    pick = rule.pick(_head({5: 0.7}, {5: 1.2}), [2, 3, 4, 6])
    assert LatePick.from_dict(pick.to_dict()) == pick
    old = {key: value for key, value in pick.to_dict().items() if key not in ("馬単の相手", "3連単の2着", "ワイドと馬連の相手")}
    restored = LatePick.from_dict(old)
    assert restored.exacta_opponents == () and restored.seconds == () and restored.pairs == ()   # 前に書いたファイルも読める
