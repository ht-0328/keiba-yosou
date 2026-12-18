"""LateFlow（消 → 人気の割れ具合 → 軸 → 型 → 印 → 買い目）と、その部品（LateDanger・LateHole・FavoriteShare・LateMarkRule）のテスト。値は架空。"""

from __future__ import annotations

from dataclasses import replace

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.favorite_share import FavoriteShare
from 地方の直前の買い目.late_bets import BATTLE, RULE, SKIP, UNDECIDED, LateBets
from 地方の直前の買い目.late_danger import LateDanger
from 地方の直前の買い目.late_flow import LateFlow
from 地方の直前の買い目.late_hole import LateHole
from 地方の直前の買い目.late_pick import LatePick

from 地方の直前の買い目.testing.late_race import race

#: 架空の12頭のレースの 1〜3番人気の支持（(1/2 + 1/3 + 1/5) ÷ 全頭の 1/オッズ の合計）。
SHARE = (1 / 2 + 1 / 3 + 1 / 5) / sum(1 / odds for odds in (2, 3, 5, 7, 9, 12, 15, 20, 25, 30, 40, 50))


def test_消は_人気馬で_予想が同じオッズの馬より低く_見立ても低い馬() -> None:
    ranked = LateFlow.ranked(race({}, {}))
    assert ranked.loc[LateDanger().mask(ranked), c.HORSE_NO].tolist() == [1]
    assert ranked.loc[LateDanger(gap=-0.25).mask(ranked), c.HORSE_NO].tolist() == []          # 差の線を厳しくすると 消 にならない
    assert ranked.loc[LateDanger(free_rank=7).mask(ranked), c.HORSE_NO].tolist() == []        # 見立ては 6位
    assert ranked[c.POPULARITY].tolist() == list(range(1, 13)) and ranked.loc[ranked[c.HORSE_NO] == 8, c.FREE_RANK].item() == 2


def test_穴の候補は_5番人気以下で_予想が同じオッズの馬より高い馬() -> None:
    ranked = LateFlow.ranked(race({}, {}))
    assert ranked.loc[LateHole().mask(ranked), c.HORSE_NO].tolist() == [6, 8]                 # 5番と 7番は差が 2 ポイント
    assert ranked.loc[LateHole(popularity_from=7).mask(ranked), c.HORSE_NO].tolist() == [8]
    assert ranked.loc[LateHole(gap=0.05).mask(ranked), c.HORSE_NO].tolist() == [8]


def test_1から3番人気の支持は_単勝オッズから出した勝つ割合の合計_同じ人気の馬は全部足す() -> None:
    ranked = LateFlow.ranked(race({}, {}))
    assert round(FavoriteShare().of(ranked), 6) == round(SHARE, 6) and round(SHARE, 3) == 0.644
    assert FavoriteShare(favorites=1).of(ranked) < FavoriteShare().of(ranked)
    tied = race({}, {})
    tied.loc[tied[c.HORSE_NO] == 4, c.ODDS_NOW] = 5.0                                          # 3番人気が 2頭（3番と 4番）
    total = sum(1 / odds for odds in (2, 3, 5, 5, 9, 12, 15, 20, 25, 30, 40, 50))
    assert round(FavoriteShare().of(LateFlow.ranked(tied)), 6) == round((1 / 2 + 1 / 3 + 2 / 5) / total, 6)


def test_勝負のレースは_軸が本命で_単系と複系の6つの券種() -> None:
    bets = LateFlow().decide(race({1: 0.9, 5: 0.7}, {1: 1.5, 5: 1.2}), "12161530")
    assert bets.kind == BATTLE and bets.announced == "12161530" and bets.reason == "" and bets.current
    # 買う馬らしさがいちばん高い 1番は 1番人気（で 消）なので軸にしない。相手は、軸と 消 を除いた、3着以内の確率の高い順
    assert bets.picks == (LatePick(5, 9.0, 0.7, 1.2, (2, 3, 4, 6), (2,), (2,), (2,)),) and bets.points == 10
    assert bets.marks.marks == {5: "◎", 2: "○", 3: "▲", 4: "△", 6: "△", 8: "☆", 7: "注", 1: "消"}
    assert bets.marks.reasons[5] == "1番人気と 消 を除いた馬で、確定のときのモデルが単勝に妙味ありと見そうな馬（買う馬らしさ 0.70・戻りの見込み 1.20）"
    assert bets.marks.top3[2] == 0.55 and len(bets.marks.top3) == 12              # 印を決めた 3着以内の確率（全頭）
    assert bets.marks.win[2] == 0.30 and len(bets.marks.win) == 12                # 同じ予想の勝つ確率（全頭）
    assert bets.marks.reasons[8] == "人気は無いが、3着以内の確率が同じオッズの馬より 10 ポイント高い"
    assert bets.marks.reasons[1] == "人気だが、3着以内の確率が同じオッズの馬より 20 ポイント低く、見立ては 6位"
    assert round(bets.share, 6) == round(SHARE, 6)
    assert round(bets.closeness, 3) == round(0.70 / SHARE, 3) == 1.088                         # min(0.7 / 0.55, 1.2 / 1.0, 12 / 11, 0.70 / 支持)
    assert bets.lines() == ["単勝 5（決めたときの単勝 9.0倍）100円", "馬単 5 → 2（1点 100円）", "3連単 5 → 2 → 3,4,6（3点 300円）",
                            "ワイド 5 − 2（1点 100円）", "馬連 5 − 2（1点 100円）", "3連複 5 − 2 − 3,4,6（3点 300円）"]


def test_1番人気は_消でなくても軸にせず_相手には入る() -> None:
    flow = LateFlow(danger=LateDanger(gap=-0.25))                                               # 1番を 消 にしない
    bets = flow.decide(race({1: 0.9, 5: 0.7}, {1: 1.5, 5: 1.2}))
    assert bets.kind == BATTLE and bets.picks[0].horse_no == 5
    assert bets.marks.marks == {5: "◎", 2: "○", 3: "▲", 1: "△", 4: "△", 8: "☆", 6: "注"}       # 1番は 3着以内の確率の 3番め


def test_線に届かなければ見送りで_本命は同じ決め方_買い目は無く理由を書く() -> None:
    bets = LateFlow().decide(race({5: 0.5}, {5: 1.2}))
    assert bets.kind == SKIP and bets.empty and bets.reason == "買う馬らしさ 0.50（0.55 以上で買う）"
    assert bets.marks.marks == {5: "◎", 2: "○", 3: "▲", 4: "△", 6: "△", 8: "☆", 7: "注", 1: "消"}   # 勝負のレースと同じ印
    assert round(bets.closeness, 3) == 0.909
    low = LateFlow().decide(race({5: 0.5}, {5: 0.9}))
    assert low.reason == "買う馬らしさ 0.50（0.55 以上で買う）・戻りの見込み 0.90（1.00 以上で買う）"


def test_頭数が少ないレースと_人気が割れていないレースは_軸が線以上でも見送り() -> None:
    bets = LateFlow().decide(race({5: 0.7}, {5: 1.2}, heads=10))
    assert bets.kind == SKIP and bets.reason == "10頭（11頭以上で買う）" and round(bets.closeness, 3) == 0.909
    solid = race({5: 0.7}, {5: 1.2})
    solid.loc[solid[c.HORSE_NO] == 1, c.ODDS_NOW] = 1.2                                         # 1番人気に支持が集まる
    held = LateFlow().decide(solid)
    assert held.kind == SKIP and held.reason == "1〜3番人気の支持 70.5%（70% 未満で買う）" and round(held.closeness, 3) == 0.993


def test_穴の候補が相手の印なら_星は次の候補で_注はその次の馬() -> None:
    table = race({5: 0.7}, {5: 1.2})
    table.loc[table[c.HORSE_NO] == 8, c.TOP3_MODEL] = 0.50                                      # 8番が 3着以内の確率の 2位になる
    marks = LateFlow().decide(table).marks.marks
    assert marks == {5: "◎", 2: "○", 8: "▲", 3: "△", 4: "△", 6: "☆", 7: "注", 1: "消"}
    assert LateFlow(hole=LateHole(gap=0.05)).decide(table).marks.marks == {5: "◎", 2: "○", 8: "▲", 3: "△", 4: "△", 6: "注", 1: "消"}


def test_軸の馬番と線への近さ() -> None:
    assert LateFlow().closest(race({5: 0.5}, {5: 1.2})) == (5, 0.5 / 0.55)
    assert LateFlow().closest(race({}, {}).assign(**{c.LIKENESS: None})) is None
    none = LateFlow().decide(race({}, {}).assign(**{c.LIKENESS: None}))
    assert none.kind == UNDECIDED and none.marks is None and none.share is None


def test_辞書にして戻せる_前の決まりのファイルは決まりの名前が違う() -> None:
    bets = LateFlow().decide(race({5: 0.7}, {5: 1.2}), "12161530")
    assert LateBets.from_dict(bets.to_dict()) == replace(bets, closeness=round(bets.closeness, 4), share=round(bets.share, 4))
    assert bets.to_dict()["決まり"] == RULE and bets.to_dict()["1〜3番人気の支持"] == round(SHARE, 4)
    old = LateBets.from_dict({"買う馬": [], "理由": "前の形のファイル"})
    assert old.kind == "" and old.marks is None and old.closeness is None and old.share is None and not old.current
    assert not LateBets.from_dict({"型": "勝負", "買う馬": [], "理由": ""}).current               # 型はあるが、決まりの名前の無いファイル
