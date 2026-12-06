"""BigUpsetPick（3連複が大荒れの見込みのレースで買う組）のテスト。値は架空。"""

from __future__ import annotations

from typing import Any

from 今週の予想.big_upset_pick import QUINELLA, TRIO, BigUpsetPick
from 今週の予想.combo_bargain import ComboBargain
from 今週の予想.race_marks import RaceMarks

#: 8頭の市場の勝率（1番が1番人気）。
MARKET = {1: 0.30, 2: 0.20, 3: 0.15, 4: 0.10, 5: 0.08, 6: 0.07, 7: 0.06, 8: 0.04}
#: 予想の勝つ確率: 6・7 を市場より上に見る（1番が見立て1位）。
MODEL = {1: 0.25, 2: 0.15, 3: 0.12, 4: 0.08, 5: 0.06, 6: 0.16, 7: 0.14, 8: 0.04}
#: ◎1 ○2 ▲3 △4 △5 注6 注7。
MARKS = RaceMarks(1, (2, 3, 4, 5), None, (), False, {}, "", (6, 7))


def _forecast(own: dict[int, float], upset: str | None = "大荒れ", market: dict[int, float] | None = None) -> dict[str, Any]:
    """3連複の荒れ具合が ``upset`` で、見立てが ``own``、直した1着の確率が ``MODEL`` の予想（保存した JSON と同じ形）。"""
    market = market or MARKET
    horses = [{"horse_no": number, "market_win": market[number], "own_win_probability": own[number]} for number in market]
    return {"horses": horses, "trio_upset": upset, "public_rule": {"corrected": {str(number): MODEL[number] for number in market}}}


def test_大荒れでないレースは買わず_理由も出さない() -> None:
    assert BigUpsetPick.of(_forecast(MODEL, upset="中荒れ"), MARKS) == BigUpsetPick()
    assert BigUpsetPick.of(_forecast(MODEL, upset=None), MARKS) == BigUpsetPick()


def test_本命が見立てでも上位なら自信ありで_馬連の本命と印の組のうち割安な組だけ() -> None:
    picked = BigUpsetPick.of(_forecast(MODEL), MARKS)
    # ◎1 は見立て 1位。馬連 1−6 と 1−7 は割安さ 1.9 ほど、1−2〜1−5 は 0.6 ほど（1.3 未満なので買わない）
    assert picked.ticket_type == QUINELLA and picked.confident and picked.own_rank == 1
    assert picked.combos == ((1, 6), (1, 7))
    assert picked.why == "3連複は大荒れの見込み。◎ は見立て 1位で自信ありなので、馬連 ◎−印 の割安な組に絞る"


def test_本命の見立てが3位より下なら自信なしで_本命か対抗を含む印の3連複のうち割安でない組を除く() -> None:
    own = {2: 0.30, 6: 0.20, 1: 0.15, 3: 0.10, 7: 0.09, 4: 0.07, 5: 0.05, 8: 0.04}   # ◎1 は見立て 3位
    picked = BigUpsetPick.of(_forecast(own), MARKS)
    assert picked.ticket_type == TRIO and not picked.confident and picked.own_rank == 3
    bargain = ComboBargain.of(_forecast(own))
    assert bargain is not None and picked.combos
    assert all(len(trio) == 3 and {1, 2} & set(trio) and 8 not in trio for trio in picked.combos)   # 印の7頭だけで、◎ か ○ を含む
    assert all(bargain.ratio(trio) >= 1.0 for trio in picked.combos)
    assert (3, 4, 5) not in picked.combos   # ◎ も ○ も含まない組は買わない
    assert "◎ は見立て 3位で自信がないので、◎か○を含む印の組を広く（割安でない組は除く）" in picked.why


def test_印の馬がそろわないか_頭数が足りなければ_大荒れでも買わない() -> None:
    short = RaceMarks(1, (2, 3, 4, 5), None, (), False, {}, "", (6,))
    assert BigUpsetPick.of(_forecast(MODEL), short).reason == "3連複は大荒れの見込みだが、印の馬（○▲△△注注）がそろわない"
    seven = {number: share for number, share in MARKET.items() if number != 8}
    found = BigUpsetPick.of(_forecast(MODEL, market=seven), MARKS)
    assert not found.combos and found.reason == "3連複は大荒れの見込みだが、8頭以上で見立てと単勝オッズがそろうレースだけ買う"


def test_割安な組が無ければ買わない() -> None:
    picked = BigUpsetPick.of(_forecast(MODEL, market=MODEL), MARKS)   # 予想が市場と同じなら、どの馬連も割安さ 1.0
    assert not picked.combos and picked.reason == "3連複は大荒れの見込みだが、馬連の割安な組が無い"
