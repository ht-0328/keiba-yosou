"""LateFlow（消 → 軸 → 型 → 印 → 買い目）と、その部品（LateDanger・LateHole・LateMarkRule）のテスト。値は架空。"""

from __future__ import annotations

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_bets import BATTLE, SKIP, UNDECIDED, LateBets
from 地方の直前の買い目.late_danger import LateDanger
from 地方の直前の買い目.late_flow import LateFlow
from 地方の直前の買い目.late_hole import LateHole
from 地方の直前の買い目.late_pick import LatePick

from 地方の直前の買い目.testing.late_race import race


def test_消は_人気馬で_予想が同じオッズの馬より低く_見立ても低い馬() -> None:
    ranked = LateFlow.ranked(race({}, {}))
    assert ranked.loc[LateDanger().mask(ranked), c.HORSE_NO].tolist() == [1]
    assert ranked.loc[LateDanger(gap=-0.25).mask(ranked), c.HORSE_NO].tolist() == []          # 差の線を厳しくすると 消 にならない
    assert ranked.loc[LateDanger(free_rank=7).mask(ranked), c.HORSE_NO].tolist() == []        # 見立ては 6位
    assert ranked[c.POPULARITY].tolist() == list(range(1, 13)) and ranked.loc[ranked[c.HORSE_NO] == 8, c.FREE_RANK].item() == 2


def test_穴の候補は_4番人気以下で_予想が同じオッズの馬より高く_見立ても高い馬() -> None:
    ranked = LateFlow.ranked(race({}, {}))
    assert ranked.loc[LateHole().mask(ranked), c.HORSE_NO].tolist() == [8]                    # 6番は差が 3 ポイントでも見立てが 7位
    assert ranked.loc[LateHole(free_rank=1).mask(ranked), c.HORSE_NO].tolist() == []


def test_勝負のレースは_軸が本命で_単勝と馬単と3連単() -> None:
    bets = LateFlow().decide(race({1: 0.9, 5: 0.7}, {1: 1.5, 5: 1.2}), "12161530")
    assert bets.kind == BATTLE and bets.announced == "12161530" and bets.reason == ""
    # 買う馬らしさがいちばん高い 1番は 消 なので軸にしない。相手は、軸と 消 を除いた、3着以内の確率の高い順
    assert bets.picks == (LatePick(5, 9.0, 0.7, 1.2, (2, 3, 4, 6), (2,), (2,)),) and bets.points == 5
    assert bets.marks.marks == {5: "◎", 2: "○", 3: "▲", 4: "△", 6: "△", 8: "☆", 7: "注", 1: "消"}
    assert "買う馬らしさ 0.70・戻りの見込み 1.20" in bets.marks.reasons[5]
    assert bets.marks.top3[2] == 0.55 and len(bets.marks.top3) == 12              # 印を決めた 3着以内の確率（全頭）
    assert bets.marks.win[2] == 0.30 and len(bets.marks.win) == 12                # 同じ予想の勝つ確率（全頭）
    assert bets.marks.reasons[8] == "8番人気だが、3着以内の確率が同じオッズの馬より 10 ポイント高く、見立ても 2位"
    assert bets.marks.reasons[1] == "1番人気だが、3着以内の確率が同じオッズの馬より 20 ポイント低く、見立ては 6位"
    assert round(bets.closeness, 3) == 1.091                                                   # min(0.7 / 0.6, 1.2 / 1.0, 12 / 11)
    assert bets.lines() == ["単勝 5（決めたときの単勝 9.0倍）100円", "馬単 5 → 2（1点 100円）", "3連単 5 → 2 → 3,4,6（3点 300円）"]


def test_線に届かなければ見送りで_本命は勝つ確率1位_買い目は無く理由を書く() -> None:
    bets = LateFlow().decide(race({5: 0.5}, {5: 1.2}))
    assert bets.kind == SKIP and bets.empty and bets.reason == "買う馬らしさ 0.50（0.60 以上で買う）"
    assert bets.marks.marks == {2: "◎", 3: "○", 4: "▲", 5: "△", 6: "△", 8: "☆", 7: "注", 1: "消"}   # 勝つ確率1位は 2番（1番は 消）
    assert bets.marks.reasons[2] == "勝つ確率がいちばん高い馬" and round(bets.closeness, 3) == 0.833
    low = LateFlow().decide(race({5: 0.5}, {5: 0.9}))
    assert low.reason == "買う馬らしさ 0.50（0.60 以上で買う）・戻りの見込み 0.90（1.00 以上で買う）"


def test_頭数が少ないレースは_軸が線以上でも見送り() -> None:
    bets = LateFlow().decide(race({5: 0.7}, {5: 1.2}, heads=10))
    assert bets.kind == SKIP and bets.reason == "10頭（11頭以上で買う）" and round(bets.closeness, 3) == 0.909


def test_穴の候補が相手の印なら_星は付けず_注は次の馬() -> None:
    table = race({5: 0.7}, {5: 1.2})
    table.loc[table[c.HORSE_NO] == 8, c.TOP3_MODEL] = 0.50                                      # 8番が 3着以内の確率の 2位になる
    marks = LateFlow().decide(table).marks.marks
    assert marks == {5: "◎", 2: "○", 8: "▲", 3: "△", 4: "△", 6: "注", 1: "消"}


def test_軸の馬番と線への近さ() -> None:
    assert LateFlow().closest(race({5: 0.5}, {5: 1.2})) == (5, 0.5 / 0.6)
    assert LateFlow().closest(race({}, {}).assign(**{c.LIKENESS: None})) is None
    none = LateFlow().decide(race({}, {}).assign(**{c.LIKENESS: None}))
    assert none.kind == UNDECIDED and none.marks is None


def test_辞書にして戻せる_前の決まりのファイルは型が空() -> None:
    bets = LateFlow().decide(race({5: 0.7}, {5: 1.2}), "12161530")
    assert LateBets.from_dict(bets.to_dict()).marks == bets.marks and LateBets.from_dict(bets.to_dict()).kind == BATTLE
    old = LateBets.from_dict({"買う馬": [], "理由": "前の形のファイル"})
    assert old.kind == "" and old.marks is None and old.closeness is None
