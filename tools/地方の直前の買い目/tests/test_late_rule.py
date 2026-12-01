"""LateRule（買う馬を選ぶ決まり）と LatePick（馬単・3連単の組）のテスト。"""

from __future__ import annotations

import pandas as pd

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_pick import LatePick
from 地方の直前の買い目.late_rule import LateRule


def _race() -> pd.DataFrame:
    return pd.DataFrame({c.HORSE_NO: [1, 2, 3, 4, 5, 6, 7, 8, 9], c.ODDS_NOW: [2.0, 4.0, 15.0, 6.0, 30.0, 8.0, 4.0, 50.0, 40.0],
                         c.LIKENESS: [0.1, 0.2, 0.65, 0.45, 0.34, 0.1, 0.1, 0.1, 0.1], c.PAYBACK: [0.8, 0.9, 1.1, 0.91, 1.3, 0.9, 0.9, 0.5, 0.5],
                         c.TOP3_MODEL: [0.60, 0.30, 0.70, 0.45, 0.10, 0.45, None, 0.05, 0.05]})


def test_2つがそろって線以上の馬だけ_相手はその馬を除いた3着以内の確率の高い順() -> None:
    picks = LateRule().picks(_race())
    assert [pick.horse_no for pick in picks] == [3]            # 4番は戻りの見込み、5番は買う馬らしさが線に届かない
    assert picks[0].exacta_opponents == (1,) and picks[0].seconds == (1,)   # 3番（軸）を除いて、3着以内の確率がいちばん高い 1番
    assert picks[0].opponents == (1, 4, 6, 2)                  # 4番と6番は同じ確率なので馬番の若い順。確率の無い7番は入らない
    assert picks[0].odds == 15.0


def test_馬単は_その馬から_3着以内の確率のいちばん高い馬へ() -> None:
    pick = LateRule().picks(_race())[0]
    assert pick.exactas() == [(3, 1)]
    assert LateRule(exacta_opponents=3).picks(_race())[0].exacta_opponents == (1, 4, 6)
    assert LateRule().picks(_race().drop(columns=c.TOP3_MODEL))[0].exactas() == []   # 確率の列が無ければ馬単は組まない
    assert LateRule().picks(_race().drop(columns=c.TOP3_MODEL))[0].trifectas() == []   # 3連単も組まない


def test_線を変えると買う馬が増え_買う馬らしさの高い順に並ぶ() -> None:
    picks = LateRule(likeness_line=0.3, payback_line=0.9).picks(_race())
    assert [pick.horse_no for pick in picks] == [3, 4, 5]


def test_買う馬らしさが馬単と3連単の線に届かない馬は_単勝だけ() -> None:
    picks = LateRule(likeness_line=0.3, payback_line=0.9).picks(_race())
    assert [(pick.horse_no, bool(pick.exactas()), bool(pick.trifectas())) for pick in picks] == [(3, True, True), (4, False, False), (5, False, False)]
    assert picks[1].opponents == () and picks[1].exacta_opponents == () and picks[1].seconds == ()
    lowered = LateRule(likeness_line=0.3, payback_line=0.9, combo_likeness_line=0.45).picks(_race())   # 線を下げると 4番（0.45）も組を買う
    assert [bool(pick.trifectas()) for pick in lowered] == [True, True, False]


def test_3連単は_軸から_馬単と同じ2着_3着は確率の高い順の相手() -> None:
    pick = LateRule().picks(_race())[0]
    assert pick.trifectas() == [(3, 1, 4), (3, 1, 6), (3, 1, 2)]       # 2着は 1番。3着は相手の 4頭（1・4・6・2）のうち 2着でない馬。3点
    assert pick.trifecta_places() == ((1,), (4, 6, 2))                 # 通知には、3着の相手から 2着の馬を除いて書く
    wide = LateRule(opponents=7, exacta_opponents=2).picks(_race())[0]
    assert wide.seconds == (1, 4) and len(wide.trifectas()) == 12      # 2着 2頭 × 3着 7頭（2着と同じ馬の組を除く）
    assert wide.trifecta_places() == ((1, 4), (1, 4, 6, 2, 5, 8, 9))   # 2着が 2頭以上なら、3着の相手はそのまま書く


def test_前の決まりで書いた買い目は_2着も3着も同じ相手から取る() -> None:
    old = LatePick(3, 15.0, 0.5, 1.1, (1, 2, 7, 4, 6), (1, 4))          # 3連単の 2着の指定が無い
    combos = old.trifectas()
    assert len(combos) == 20 and all(combo[0] == 3 and combo[1] != combo[2] for combo in combos)
    assert old.trifecta_places() == ((1, 2, 7, 4, 6), (1, 2, 7, 4, 6))
    assert LatePick(3, 15.0, 0.5, 1.1, (1,)).trifectas() == []


def test_線への近さは_馬ごとの小さいほうの比の_レースでいちばん大きい値() -> None:
    # 3番: min(0.65/0.35, 1.1/0.92) = 1.196、4番: min(1.286, 0.989) = 0.989、5番: min(0.971, 1.413) = 0.971
    assert round(LateRule().closeness(_race()), 3) == 1.196
    assert round(LateRule().closeness(_race()[lambda race: race[c.HORSE_NO] != 3]), 3) == 0.989   # 買う馬がいなければ 1 未満
    assert LateRule().closeness(_race().iloc[0:0]) is None


def test_辞書にして戻せる() -> None:
    pick = LateRule().picks(_race())[0]
    assert LatePick.from_dict(pick.to_dict()) == pick
    old = {key: value for key, value in pick.to_dict().items() if key not in ("馬単の相手", "3連単の2着")}
    assert LatePick.from_dict(old).exacta_opponents == () and LatePick.from_dict(old).seconds == ()   # 前に書いたファイルも読める
    single = LateRule(likeness_line=0.3, payback_line=0.9).picks(_race())[1]
    assert LatePick.from_dict(single.to_dict()) == single      # 単勝だけの馬も戻せる
