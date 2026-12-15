"""LateRule（勝負のレースの線と買い目）と LatePick（馬単・3連単の組）のテスト。"""

from __future__ import annotations

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_pick import LatePick
from 地方の直前の買い目.late_rule import LateRule

from 地方の直前の買い目.testing.late_race import race


def test_軸は_買う馬らしさがいちばん高い馬_同じなら馬番の若い馬() -> None:
    assert LateRule().head(race({5: 0.7, 9: 0.7}, {}))[c.HORSE_NO] == 5
    assert LateRule().head(race({}, {}).iloc[0:0]) is None


def test_勝負のレースは_頭数と_軸の2つの値がそろって線以上() -> None:
    rule = LateRule()
    head = rule.head(race({5: 0.7}, {5: 1.2}))
    assert rule.battle(head, 12) and rule.battle(head, 11) and not rule.battle(head, 10)
    assert not rule.battle(rule.head(race({5: 0.59}, {5: 1.2})), 12) and not rule.battle(rule.head(race({5: 0.7}, {5: 0.99})), 12)
    assert LateRule(field_min=9, likeness_line=0.5).battle(rule.head(race({5: 0.59}, {5: 1.2})), 10)   # 線は変えられる


def test_線への近さは_3つの比のいちばん小さい値() -> None:
    rule = LateRule()
    assert round(rule.closeness(rule.head(race({5: 0.9}, {5: 1.1})), 12), 3) == 1.091    # min(0.9 / 0.6, 1.1 / 1.0, 12 / 11)
    assert round(rule.closeness(rule.head(race({5: 0.9}, {5: 0.7})), 12), 3) == 0.7
    assert round(rule.closeness(rule.head(race({5: 0.3}, {5: 1.5})), 12), 3) == 0.5


def test_見送りの理由は_線に届かなかったものを全部() -> None:
    rule = LateRule()
    assert rule.skip_reason(rule.head(race({5: 0.7}, {5: 1.2})), 12) == ""
    assert rule.skip_reason(rule.head(race({5: 0.4}, {5: 0.9})), 9) == "9頭（11頭以上で買う）・買う馬らしさ 0.40（0.60 以上で買う）・戻りの見込み 0.90（1.00 以上で買う）"


def test_買い目は_軸から_相手の1頭めへの馬単と_3着は相手の4頭() -> None:
    rule = LateRule()
    pick = rule.pick(rule.head(race({5: 0.7}, {5: 1.2})), [2, 3, 4, 6, 8, 7])
    assert pick == LatePick(5, 9.0, 0.7, 1.2, (2, 3, 4, 6), (2,), (2,))
    assert pick.exactas() == [(5, 2)] and pick.trifectas() == [(5, 2, 3), (5, 2, 4), (5, 2, 6)]
    assert pick.trifecta_places() == ((2,), (3, 4, 6))                    # 通知には、3着の相手から 2着の馬を除いて書く
    wide = LateRule(opponents=6, exacta_opponents=2).pick(rule.head(race({5: 0.7}, {5: 1.2})), [2, 3, 4, 6, 8, 7])
    assert wide.seconds == (2, 3) and len(wide.trifectas()) == 10         # 2着 2頭 × 3着 6頭（2着と同じ馬の組を除く）
    assert wide.trifecta_places() == ((2, 3), (2, 3, 4, 6, 8, 7))         # 2着が 2頭以上なら、3着の相手はそのまま書く


def test_前の決まりで書いた買い目は_2着も3着も同じ相手から取る() -> None:
    old = LatePick(3, 15.0, 0.5, 1.1, (1, 2, 7, 4, 6), (1, 4))          # 3連単の 2着の指定が無い
    combos = old.trifectas()
    assert len(combos) == 20 and all(combo[0] == 3 and combo[1] != combo[2] for combo in combos)
    assert old.trifecta_places() == ((1, 2, 7, 4, 6), (1, 2, 7, 4, 6))
    assert LatePick(3, 15.0, 0.5, 1.1, (1,)).trifectas() == []


def test_辞書にして戻せる() -> None:
    rule = LateRule()
    pick = rule.pick(rule.head(race({5: 0.7}, {5: 1.2})), [2, 3, 4, 6])
    assert LatePick.from_dict(pick.to_dict()) == pick
    old = {key: value for key, value in pick.to_dict().items() if key not in ("馬単の相手", "3連単の2着")}
    assert LatePick.from_dict(old).exacta_opponents == () and LatePick.from_dict(old).seconds == ()   # 前に書いたファイルも読める
