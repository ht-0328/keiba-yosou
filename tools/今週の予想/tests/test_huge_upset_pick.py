"""HugeUpsetPick（3連複が超荒れの見込みのレースで買う組）のテスト。値は架空。"""

from __future__ import annotations

from typing import Any

from 今週の予想.huge_upset_pick import HugeUpsetPick
from 今週の予想.race_marks import RaceMarks

#: 8頭の単勝オッズ（1番が1番人気）と、複勝の最低オッズ。複勝の最低オッズの逆数を合計 3 にそろえた3着以内率は
#: 1番 0.72・2番 0.62・3番 0.48・4番 0.39・5番 0.31・6番 0.25・7番 0.14・8番 0.10。
WIN_ODDS = {1: 3.0, 2: 3.5, 3: 5.0, 4: 7.0, 5: 9.0, 6: 12.0, 7: 20.0, 8: 25.0}
PLACE_ODDS = {1: 1.2, 2: 1.4, 3: 1.8, 4: 2.2, 5: 2.8, 6: 3.5, 7: 6.0, 8: 9.0}
#: 予想の3着以内の確率: 3番・4番（人気馬）と 7番・8番（6番人気以下）を、複勝オッズより来ると見る。6番は少し下に見る。
TOP3 = {1: 0.29, 2: 0.28, 3: 0.55, 4: 0.45, 5: 0.25, 6: 0.24, 7: 0.23, 8: 0.22}
#: ◎6 ○5 ▲4 △1 △7・注3 8・消2。
MARKS = RaceMarks(6, (5, 4, 1, 7), None, (2,), False, {}, "", (3, 8))


def _forecast(upset: str | None = "超荒れ", top3: dict[int, float] | None = None, place_odds: dict[int, float] | None = None) -> dict[str, Any]:
    """3連複の荒れ具合が ``upset`` の予想（保存した JSON と同じ形）。人気は単勝オッズの低い順。"""
    top3, place_odds = top3 or TOP3, place_odds or PLACE_ODDS
    horses = [{"horse_no": number, "popularity": number, "win_odds": WIN_ODDS[number], "place_odds_low": place_odds.get(number),
               "probability": top3[number]} for number in WIN_ODDS]
    return {"horses": horses, "trio_upset": upset}


def test_超荒れでないレースは買わず_理由も出さない() -> None:
    assert HugeUpsetPick.of(_forecast(upset="大荒れ"), MARKS) == HugeUpsetPick()
    assert HugeUpsetPick.of(_forecast(upset=None), MARKS) == HugeUpsetPick()


def test_穴は6番人気以下で予想が複勝オッズより5ポイント以上来ると見る馬_強い人気馬は5番人気までで消でなく複勝オッズ以上の馬() -> None:
    picked = HugeUpsetPick.of(_forecast(), MARKS)
    # 差: 3番 +0.07・4番 +0.06（強い人気馬）、6番 −0.01（穴に届かない）・7番 +0.09・8番 +0.12（穴）。2番は消なので強い人気馬に入れない
    assert picked.longshots == (7, 8) and picked.found and picked.reason == ""
    assert picked.quinellas == ((3, 7), (3, 8), (4, 7), (4, 8))
    # 3連複は 穴（7・8）− ◎○▲（6・5・4）− 消を除いた全頭（1・3・4・5・6・7・8）の、3頭が違う組を1点ずつ
    assert len(picked.trios) == 21 and all({7, 8} & set(trio) and {4, 5, 6} & set(trio) and 2 not in trio for trio in picked.trios)


def test_強い人気馬がいなければ馬連は買わず_3連複だけ() -> None:
    picked = HugeUpsetPick.of(_forecast(top3={**TOP3, 3: 0.30, 4: 0.30}), MARKS)
    assert picked.longshots == (7, 8) and picked.quinellas == () and len(picked.trios) == 21


def test_穴がいなければ買わず_理由を出す() -> None:
    picked = HugeUpsetPick.of(_forecast(top3={**TOP3, 7: 0.10, 8: 0.10}), MARKS)
    assert not picked.found and picked.reason == "3連複は超荒れの見込みだが、穴（6番人気以下で、予想が複勝オッズより来ると見ている馬）がいない"


def test_単勝と複勝のオッズがそろう馬が8頭に届かなければ買わない() -> None:
    picked = HugeUpsetPick.of(_forecast(place_odds={number: odds for number, odds in PLACE_ODDS.items() if number != 1}), MARKS)
    assert not picked.found and picked.reason == "3連複は超荒れの見込みだが、8頭以上で単勝と複勝のオッズがそろうレースだけ買う"
