"""BigUpsetPick（3連複が大荒れの見込みのレースで買う組）のテスト。値は架空。"""

from __future__ import annotations

from itertools import combinations
from typing import Any

from 今週の予想.big_upset_pick import TRIO, TRIO_LINE, BigUpsetPick
from 今週の予想.combo_bargain import ComboBargain
from 今週の予想.race_marks import RaceMarks

#: 8頭の市場の勝率（1番が1番人気）。
MARKET = {1: 0.30, 2: 0.20, 3: 0.15, 4: 0.10, 5: 0.08, 6: 0.07, 7: 0.06, 8: 0.04}
#: 単勝オッズ。印の馬の中で大穴（単勝 20倍以上）は 注 の 7 だけ（8 は印の無い大穴）。
ODDS = {1: 2.7, 2: 4.0, 3: 5.3, 4: 8.0, 5: 10.0, 6: 11.4, 7: 21.0, 8: 25.0}
#: 予想の勝つ確率: 6・7 を市場より上に見る（1番が見立て1位）。
MODEL = {1: 0.25, 2: 0.15, 3: 0.12, 4: 0.08, 5: 0.06, 6: 0.16, 7: 0.14, 8: 0.04}
#: 見立て: ◎1 は 3位。
LOW_VIEW = {2: 0.30, 6: 0.20, 1: 0.15, 3: 0.10, 7: 0.09, 4: 0.07, 5: 0.05, 8: 0.04}
#: ◎1 ○2 ▲3 △4 △5 注6 注7。
MARKS = RaceMarks(1, (2, 3, 4, 5), None, (), False, {}, (6, 7))


def _forecast(own: dict[int, float], upset: str | None = "大荒れ", market: dict[int, float] | None = None,
              odds: dict[int, float] | None = None) -> dict[str, Any]:
    """3連複の荒れ具合が ``upset`` で、見立てが ``own``、直した1着の確率が ``MODEL``、単勝オッズが ``odds`` の予想（保存した JSON と同じ形）。"""
    market, odds = market or MARKET, odds or ODDS
    horses = [{"horse_no": number, "market_win": market[number], "own_win_probability": own[number], "win_odds": odds[number]} for number in market]
    return {"horses": horses, "trio_upset": upset, "public_rule": {"corrected": {str(number): MODEL[number] for number in market}}}


def test_大荒れでないレースは買わず_理由も出さない() -> None:
    assert BigUpsetPick.of(_forecast(LOW_VIEW, upset="中荒れ"), MARKS) == BigUpsetPick()
    assert BigUpsetPick.of(_forecast(LOW_VIEW, upset=None), MARKS) == BigUpsetPick()


def test_本命が見立てでも2位以内なら_大荒れの買い目を買わない() -> None:
    picked = BigUpsetPick.of(_forecast(MODEL), MARKS)   # ◎1 は見立て 1位
    assert not picked.combos and picked.own_rank == 1
    assert picked.reason == "3連複は大荒れの見込みだが、◎ が見立てでも 1位のレースは、大荒れの買い目を買わない"


def test_本命の見立てが3位より下なら_本命か対抗を含み大穴の入る印の3連複のうち割安さが線以上の組を買う() -> None:
    picked = BigUpsetPick.of(_forecast(LOW_VIEW), MARKS)
    assert picked.ticket_type == TRIO and picked.own_rank == 3
    bargain = ComboBargain.of(_forecast(LOW_VIEW))
    assert bargain is not None and picked.combos
    # 印の7頭だけで、◎ か ○ と、大穴の 7 を含む（印の無い大穴の 8 は入れない）
    assert all(len(trio) == 3 and {1, 2} & set(trio) and 7 in trio and 8 not in trio for trio in picked.combos)
    assert all(bargain.ratio(trio) >= TRIO_LINE for trio in picked.combos)
    assert (3, 4, 5) not in picked.combos   # ◎ も ○ も含まない組は買わない
    # 割安でも、大穴の入らない組（人気馬だけの組）は買わない
    cheap = [trio for trio in combinations(range(1, 8), 3) if {1, 2} & set(trio) and 7 not in trio and bargain.ratio(trio) >= 1.3]
    assert cheap and not set(cheap) & set(picked.combos)
    assert picked.why == "3連複は大荒れの見込み。◎ は見立て 3位なので、◎か○を含む印の組のうち、大穴（単勝 20倍以上）が入る組（割安さ 1.3 未満の組は除く）"


def test_オッズより来ると見ている組でも_割安さが線に届かなければ買わない() -> None:
    view = {**LOW_VIEW, 4: 0.10, 7: 0.06}          # 1-2-7 の割安さが 1.0 と 1.3 の間になる見立て
    picked, bargain = BigUpsetPick.of(_forecast(view), MARKS), ComboBargain.of(_forecast(view))
    assert bargain is not None and TRIO_LINE == 1.3 and 1.0 < bargain.ratio((1, 2, 7)) < 1.3
    wide = [trio for trio in combinations(range(1, 8), 3) if {1, 2} & set(trio) and 7 in trio]
    assert (1, 2, 7) not in picked.combos and set(picked.combos) == {trio for trio in wide if bargain.ratio(trio) >= 1.3}


def test_割安な組に大穴が入らなければ買わず_理由を出す() -> None:
    picked = BigUpsetPick.of(_forecast(LOW_VIEW, odds={**ODDS, 7: 19.9}), MARKS)   # 7 が 19.9倍なら、印の馬に大穴がいない
    assert not picked.combos and picked.own_rank == 3
    assert picked.reason == "3連複は大荒れの見込みだが、割安な組に大穴（単勝 20倍以上の馬）が入らない"


def test_割安さは_消の馬を除いた残りの馬で出す() -> None:
    whole, without = ComboBargain.of(_forecast(LOW_VIEW)), ComboBargain.of(_forecast(LOW_VIEW), (8,))
    assert whole is not None and without is not None
    assert 8 in whole.market and 8 not in without.market and abs(sum(without.market.values()) - 1.0) < 1e-9
    assert whole.field == without.field == 8          # 頭数は 消 の馬も数える
    marks = RaceMarks(1, (2, 3, 4, 5), None, (8,), False, {}, (6, 7))
    assert all(8 not in trio for trio in BigUpsetPick.of(_forecast(LOW_VIEW), marks).combos)


def test_印の馬がそろわないか_頭数が足りなければ_大荒れでも買わない() -> None:
    short = RaceMarks(1, (2, 3, 4, 5), None, (), False, {}, (6,))
    assert BigUpsetPick.of(_forecast(LOW_VIEW), short).reason == "3連複は大荒れの見込みだが、印の馬（○▲△△注注）がそろわない"
    seven = {number: share for number, share in MARKET.items() if number != 8}
    found = BigUpsetPick.of(_forecast(LOW_VIEW, market=seven), MARKS)
    assert not found.combos and found.reason == "3連複は大荒れの見込みだが、8頭以上で見立てと単勝オッズがそろうレースだけ買う"


def test_割安な組が無ければ買わない() -> None:
    # 見立ても直した確率も、印の無い 8 だけを市場より上に見る（印の馬の組は、どれも割安さ 1.0 未満）
    low = {**{number: share * 0.5 for number, share in MARKET.items()}, 8: 0.52}
    horses = [{"horse_no": number, "market_win": MARKET[number], "own_win_probability": low[number], "win_odds": ODDS[number]} for number in MARKET]
    forecast = {"horses": horses, "trio_upset": "大荒れ", "public_rule": {"corrected": {str(number): low[number] for number in MARKET}}}
    picked = BigUpsetPick.of(forecast, RaceMarks(3, (1, 2, 4, 5), None, (), False, {}, (6, 7)))   # ◎3 は見立て 4位
    assert not picked.combos and picked.own_rank == 4 and picked.reason == "3連複は大荒れの見込みだが、3連複の割安な組が無い"
