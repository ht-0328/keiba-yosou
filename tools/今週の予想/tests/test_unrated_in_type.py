"""評価できない馬を、型・型ごとの印・型ごとの買い目のどの経路でも候補にしないことと、型を判定できない重賞の買い目のテスト。値は架空。"""

from __future__ import annotations

from typing import Any

import pytest

from 今週の予想.huge_upset_pick import HugeUpsetPick
from 今週の予想.race_marks import RaceMarks
from 今週の予想.race_type import HIT, VALUE
from 今週の予想.stakes_combo_pick import BOUGHT, DANGER_STATE, LACK_STATE, NO_CANDIDATE_STATE, StakesComboPick
from 今週の予想.stakes_materials import NO_DANGER_MODEL, NO_PLACE_ODDS, StakesMaterials
from 今週の予想.tests.typed_sample import PLACE_ODDS, huge_upset, stakes_tickets, typed_forecast
from 今週の予想.typed_forecast import TypedForecast
from 今週の予想.unrated_guard import UnratedGuard
from 今週の予想.unrated_numbers import unrated_numbers

#: 8頭の直した1着の確率と単勝オッズ（1番が1番人気）。8番は 25倍で期待値 1.25（☆ の線以上）。
WIN = dict(enumerate([0.27, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.05], start=1))
ODDS = dict(enumerate([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 12.0, 25.0], start=1))


def _numbers(tickets) -> set[int]:
    """買う点に入っている馬番の全部。"""
    return {int(combo[index:index + 2]) for _, combo, _ in tickets for index in range(0, len(combo), 2)}


def _forecast(**kwargs: Any) -> dict[str, Any]:
    return typed_forecast(WIN, ODDS, top=1, **kwargs)


def test_評価できない馬の馬番は_置き換えられなかった馬だけ() -> None:
    forecast = _forecast(extras={3: {"unrated": True}, 5: {"unrated": False}})
    assert unrated_numbers(forecast) == frozenset({3})
    assert unrated_numbers(_forecast()) == frozenset()


def test_期待値の高い大穴でも_評価できない馬なら印を付けず買い目にも入れない() -> None:
    # 評価できる馬なら、期待値1位（1.25）の 8番は ◎ で、大穴の買い方（単勝・複勝と3連複）をする
    rated = TypedForecast.of(_forecast(top3={1: 0.58, 2: 0.50}))
    assert rated.marks.get(8) == "◎" and 8 in _numbers(rated.stakes())
    unrated = TypedForecast.of(_forecast(extras={8: {"unrated": True}}, top3={1: 0.58, 2: 0.50}))
    assert 8 not in unrated.marks and 8 not in _numbers(unrated.stakes())


def test_1番人気が評価できない馬なら_的中狙いにせず_本命にもしない() -> None:
    rated = TypedForecast.of(_forecast(top3={1: 0.76, 2: 0.56}))
    assert rated.race_type.kind == HIT and rated.top == 1
    unrated = TypedForecast.of(_forecast(extras={1: {"unrated": True}}, top3={1: 0.76, 2: 0.56}))
    assert unrated.race_type.kind == VALUE and unrated.race_type.unrated_heads == (1,)
    assert 1 not in unrated.marks and 1 not in _numbers(unrated.stakes())
    assert "1・2番人気に評価できない馬（1）がいる" in unrated.type_line()


def test_見立ての順でも_評価できない馬は相手にもひもにもしない() -> None:
    own = {number: (0.30 - 0.02 * number, 0.5 - 0.02 * number) for number in WIN}
    forecast = _forecast(own=own, extras={2: {"unrated": True}}, top3={1: 0.58, 2: 0.50})
    typed = TypedForecast.of(forecast)
    assert 2 not in typed.marks and 2 not in _numbers(typed.stakes())
    # 型を判定できない予想（前日）の、見立ての順の印にも入らない
    eve = TypedForecast.of({**forecast, "timing": "前日", "public_rule": None})
    assert eve.marks and 2 not in eve.marks


def test_超荒れの買い目は_評価できない馬を穴にも3頭目にもしない() -> None:
    probability = {7: 0.40, 8: 0.35}
    marks = RaceMarks(top=1, mates=(2, 3, 4, 5))
    odds = {**ODDS, 6: 20.0, 7: 22.0}          # 3頭目にする単勝 20〜100倍の大穴は 6・7・8
    rated = HugeUpsetPick.of(huge_upset(typed_forecast(WIN, odds, top=1), probability=probability), marks)
    assert rated.longshots == (7, 8) and any(8 in combo for combo in rated.trios)
    forecast = huge_upset(typed_forecast(WIN, odds, top=1, extras={8: {"unrated": True}}), probability=probability)
    pick = HugeUpsetPick.of(forecast, marks)
    assert pick.longshots == (7,)
    assert all(8 not in combo for combo in pick.trios)
    # 頭数（単勝と複勝のオッズがそろう馬の数）には、評価できない馬も入る
    assert len(PLACE_ODDS) == 8 and pick.found


def test_重賞の買い目は_評価できない馬を含む組を選ばない() -> None:
    tickets = stakes_tickets({(1, 2, 8): 1.6, (1, 2, 3): 1.2}, {})
    forecast = _forecast(klass="G1", tickets=tickets, extras={8: {"unrated": True}})
    pick = StakesComboPick.of(forecast)
    assert [ticket["horses"] for ticket in pick.tickets] == [[1, 2, 3]] and pick.state == BOUGHT


def test_重賞の買い目の区分は_買い目あり_候補なし_消で除外_重賞でなければ空() -> None:
    tickets = stakes_tickets({(1, 2, 3): 1.2}, {})
    assert StakesComboPick.of(_forecast(klass="G2", tickets=tickets)).state == BOUGHT
    assert StakesComboPick.of(_forecast(klass="G2")).state == NO_CANDIDATE_STATE
    assert StakesComboPick.of(_forecast(klass="G2", tickets=tickets), dangers=(3,)).state == DANGER_STATE
    assert StakesComboPick.of(_forecast(tickets=tickets)).state == ""


def test_出す直前の確かめは_評価できない馬が印か買い目にあれば止める() -> None:
    forecast = _forecast(extras={8: {"unrated": True}})
    UnratedGuard().check(forecast, {1: "◎", 2: "○"}, [("単勝", "01", 1000), ("3連複", "010203", 300)])
    with pytest.raises(ValueError, match="評価できない馬"):
        UnratedGuard().check(forecast, {1: "◎", 8: "☆"}, [])
    with pytest.raises(ValueError, match="買い目（8）"):
        UnratedGuard().check(forecast, {1: "◎"}, [("3連複", "010208", 300)])


def _fair_top3() -> dict[int, float]:
    """複勝オッズから見た3着以内率と同じ、予想の3着以内の確率（独自ロジックが 消 の候補にしない値）。"""
    total = sum(1.0 / odds for odds in PLACE_ODDS.values())
    return {number: 3.0 / odds / total for number, odds in PLACE_ODDS.items()}


def _unjudged_stakes(extras: dict[int, dict[str, Any]] | None = None, tickets=None, klass: str = "G1", timing: str = "当日") -> dict[str, Any]:
    """直した1着の確率が無く、型を判定できない重賞（消 を決める材料は ``extras`` で足す）。"""
    tickets = stakes_tickets({(1, 2, 3): 1.5, (2, 3, 4): 1.3}, {(1, 2, 3): 1.4}) if tickets is None else tickets
    forecast = _forecast(klass=klass, tickets=tickets, extras=extras, timing=timing, top3=_fair_top3())
    return {**forecast, "public_rule": {"ready": False, "corrected": {}, "reason": "単勝・複勝・馬連のオッズがそろわない"}}


def _materials(danger: dict[int, float] | None = None) -> dict[int, dict[str, Any]]:
    """全頭の複勝の最低オッズと、人気馬（1〜5番人気）の危険度と線（``danger`` は 馬番 → 危険度。ほかは 0）。"""
    return {number: {"place_odds_low": PLACE_ODDS[number],
                     **({"danger_score": (danger or {}).get(number, 0.0), "danger_line": 0.12} if number <= 5 else {})}
            for number in WIN}


def test_消を決める材料は_危険度と複勝オッズの両方がそろっているかを見る() -> None:
    assert StakesMaterials().lack(_unjudged_stakes(_materials())) == ""
    assert StakesMaterials().lack(_unjudged_stakes()) == f"{NO_DANGER_MODEL}・{NO_PLACE_ODDS}"
    only_place = {number: {"place_odds_low": PLACE_ODDS[number]} for number in WIN}
    assert StakesMaterials().lack(_unjudged_stakes(only_place)) == NO_DANGER_MODEL


def test_型を判定できない重賞でも_消の材料がそろえば重賞の買い目だけを出す() -> None:
    typed = TypedForecast.of(_unjudged_stakes(_materials()))
    assert not typed.race_type.judged and typed.aim == "勝負"
    assert typed.type_line().startswith("型: 判定できない → 勝負（重賞。")
    assert [ticket for ticket in typed.stakes()] == [("3連複", "010203", 200), ("3連複", "020304", 200), ("3連単", "010203", 100)]
    assert typed.bets.stakes_tickets == typed.bets.tickets and typed.bets.stakes_state == BOUGHT
    assert "型を判定できない" in typed.bets.skipped and "重賞の買い目だけ" in typed.bets.skipped


def test_型を判定できない重賞で_消の馬を含む組は買わない() -> None:
    # 1番人気の 1番は危険度が線以上で、1着の予想も市場の見立てより低いので 消
    extras = _materials({1: 0.20})
    extras[1].update({"win_probability": 0.20, "market_win": 0.30})
    typed = TypedForecast.of(_unjudged_stakes(extras))
    assert typed.stakes() == [("3連複", "020304", 200)]
    only_danger = TypedForecast.of(_unjudged_stakes(extras, tickets=stakes_tickets({(1, 2, 3): 1.5}, {})))
    assert only_danger.stakes() == [] and only_danger.bets.stakes_state == DANGER_STATE


def test_型を判定できない重賞で_消の材料が足りなければ出さず_足りないものを書く() -> None:
    typed = TypedForecast.of(_unjudged_stakes())
    assert typed.aim == "勝負" and typed.stakes() == [] and typed.bets.stakes_state == LACK_STATE
    assert NO_DANGER_MODEL in typed.bets.reason and "単勝・複勝・馬連のオッズがそろわない" in typed.bets.reason


def test_型を判定できないレースは_重賞でないか当日でなければ買い目なしのまま() -> None:
    plain = TypedForecast.of(_unjudged_stakes(_materials(), klass="1勝クラス"))
    assert plain.stakes() == [] and plain.bets.stakes_state == ""
    eve = TypedForecast.of(_unjudged_stakes(_materials(), timing="前日"))
    assert eve.stakes() == [] and eve.bets.stakes_state == ""


def test_型を判定できた重賞の区分は_買い目の有無と理由にそろう() -> None:
    bought = TypedForecast.of(_forecast(klass="G3", tickets=stakes_tickets({(1, 2, 3): 1.5}, {}), top3={1: 0.58, 2: 0.50}))
    assert bought.bets.stakes_state == BOUGHT and bought.bets.stakes_tickets
    none = TypedForecast.of(_forecast(klass="G3", top3={1: 0.58, 2: 0.50}))
    assert none.bets.stakes_state == NO_CANDIDATE_STATE and not none.bets.stakes_tickets
    assert TypedForecast.of(_forecast(top3={1: 0.58, 2: 0.50})).bets.stakes_state == ""
