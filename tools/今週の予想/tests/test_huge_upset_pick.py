"""HugeUpsetPick（3連複が超荒れの見込みのレースで買う組）のテスト。値は架空。"""

from __future__ import annotations

from typing import Any

from 今週の予想.huge_upset_pick import HugeUpsetPick, is_third
from 今週の予想.race_marks import RaceMarks

#: 10頭の単勝オッズ（1番が1番人気）。7番は 19.9倍（大穴の線の 20倍に届かない）、8番は 20倍ちょうど、10番は 100倍ちょうど。
WIN_ODDS = {1: 2.8, 2: 4.0, 3: 5.5, 4: 7.0, 5: 9.0, 6: 12.0, 7: 19.9, 8: 20.0, 9: 45.0, 10: 100.0}
#: 複勝の最低オッズ。逆数を合計 3 にそろえた3着以内率は 1番 0.66・2番 0.57・3番 0.44・4番 0.36・5番 0.28・6番 0.23・7番 0.18・
#: 8番 0.13・9番 0.09・10番 0.05。
PLACE_ODDS = {1: 1.2, 2: 1.4, 3: 1.8, 4: 2.2, 5: 2.8, 6: 3.5, 7: 4.5, 8: 6.0, 9: 9.0, 10: 15.0}
#: 予想の3着以内の確率: 7番（+0.06）と 10番（+0.07）を、複勝オッズより来ると見る（穴）。6番・8番・9番は少し上に見るだけ（差 0.05 未満）。
TOP3 = {1: 0.55, 2: 0.50, 3: 0.45, 4: 0.40, 5: 0.25, 6: 0.25, 7: 0.24, 8: 0.15, 9: 0.10, 10: 0.12}
#: ◎1 ○3 ▲4 △5 △6・注7 8・消2。
MARKS = RaceMarks(1, (3, 4, 5, 6), None, (2,), False, {}, (7, 8))


def _forecast(upset: str | None = "超荒れ", top3: dict[int, float] | None = None, place_odds: dict[int, float] | None = None,
              win_odds: dict[int, float] | None = None) -> dict[str, Any]:
    """3連複の荒れ具合が ``upset`` の予想（保存した JSON と同じ形）。人気は単勝オッズの低い順。"""
    top3, place_odds, win_odds = top3 or TOP3, place_odds or PLACE_ODDS, win_odds or WIN_ODDS
    horses = [{"horse_no": number, "popularity": number, "win_odds": win_odds[number], "place_odds_low": place_odds.get(number),
               "probability": top3[number]} for number in WIN_ODDS]
    return {"horses": horses, "trio_upset": upset}


def test_超荒れでないレースは買わず_理由も出さない() -> None:
    assert HugeUpsetPick.of(_forecast(upset="大荒れ"), MARKS) == HugeUpsetPick()
    assert HugeUpsetPick.of(_forecast(upset=None), MARKS) == HugeUpsetPick()


def test_3連複の3頭目は単勝20倍以上100倍未満の大穴() -> None:
    assert not is_third(19.9) and is_third(20.0) and is_third(99.9) and not is_third(100.0) and not is_third(None)


def test_穴は6番人気以下で予想が複勝オッズより5ポイント以上来ると見る馬_3連複は穴と本命対抗単穴と大穴の組() -> None:
    picked = HugeUpsetPick.of(_forecast(), MARKS)
    assert picked.longshots == (7, 10) and picked.found and picked.reason == ""
    # 3連複は 穴（7・10）− ◎○▲（1・3・4）− 単勝 20〜100倍の大穴（8・9）の、3頭が違う組を1点ずつ
    assert set(picked.trios) == {tuple(sorted((longshot, head, third))) for longshot in (7, 10) for head in (1, 3, 4) for third in (8, 9)}
    assert len(picked.trios) == 12
    # 穴の 7（19.9倍）と 10（100倍）は、穴にはなるが3頭目にはならない。消 の 2 と、印の △ の 5・6 も入れない
    assert (1, 7, 10) not in picked.trios and all(not {2, 5, 6} & set(trio) for trio in picked.trios)


def test_消の馬は3頭目にもしない() -> None:
    marks = RaceMarks(1, (3, 4, 5, 6), None, (2, 9), False, {}, (7, 8))          # 9番（45倍）が 消
    picked = HugeUpsetPick.of(_forecast(), marks)
    assert set(picked.trios) == {tuple(sorted((longshot, head, 8))) for longshot in (7, 10) for head in (1, 3, 4)}


def test_3頭目にする大穴がいなければ買わず_理由を出す() -> None:
    # 8番を 19.95倍、9番を 100倍にすると、単勝 20〜100倍の馬がいない
    picked = HugeUpsetPick.of(_forecast(win_odds={**WIN_ODDS, 8: 19.95, 9: 100.0}), MARKS)
    assert picked.longshots == (7, 10) and not picked.found
    assert picked.reason == "3連複は超荒れの見込みだが、穴と ◎○▲ のほかに、3頭目にする単勝 20〜100倍の大穴がいない"


def test_穴がいなければ買わず_理由を出す() -> None:
    picked = HugeUpsetPick.of(_forecast(top3={**TOP3, 7: 0.10, 10: 0.05}), MARKS)
    assert not picked.found and picked.reason == "3連複は超荒れの見込みだが、穴（6番人気以下で、予想が複勝オッズより来ると見ている馬）がいない"


def test_単勝と複勝のオッズがそろう馬が8頭に届かなければ買わない() -> None:
    few = {number: odds for number, odds in PLACE_ODDS.items() if number not in (1, 2, 3)}
    picked = HugeUpsetPick.of(_forecast(place_odds=few), MARKS)
    assert not picked.found and picked.reason == "3連複は超荒れの見込みだが、8頭以上で単勝と複勝のオッズがそろうレースだけ買う"
