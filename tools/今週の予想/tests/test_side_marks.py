"""SideMarks（型ごとの印の付かなかった馬に ☆・注・消 を足す）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.side_marks import SideMarks
from 今週の予想.tests.typed_sample import high_ticket, typed_forecast
from 今週の予想.typed_forecast import TypedForecast

#: 抜けた馬がいない 8頭（1位 0.28・2位 0.24）。単勝オッズ。
FLAT = {3: 0.28, 7: 0.24, 1: 0.18, 5: 0.14, 9: 0.10, 2: 0.03, 11: 0.02, 13: 0.01}
ODDS = {3: 2.5, 7: 4.0, 1: 6.0, 5: 9.0, 9: 15.0, 2: 30.0, 11: 5.0, 13: 40.0}
#: 型の印（混戦で、期待値1位が 9 のとき）。
TYPE_MARKS = {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△"}
#: 馬ごとの人気。8頭立てなので、人気馬は 1〜3番人気、穴馬は 4番人気から。
POPULARITY = {3: 1.0, 7: 2.0, 11: 3.0, 1: 4.0, 5: 5.0, 9: 6.0, 2: 7.0, 13: 8.0}


def _forecast(extras: dict[int, dict]) -> dict:
    """人気を全頭に入れ、``extras`` の項目を足した予想。市場の見立てとの差は、指定の無い馬は負（注 にならない）。"""
    merged = {number: {"popularity": popularity, "updown": -0.1, "market_top3": 0.2, **extras.get(number, {})}
              for number, popularity in POPULARITY.items()}
    return typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.10, extras=merged)


def test_型の印の無い穴馬で複勝の期待値がいちばん高い馬に星_市場の見立てより来ると見る馬に注() -> None:
    forecast = _forecast({13: {"place_value": 1.30}, 2: {"place_value": 0.50, "updown": 0.4, "market_top3": 0.05}})
    found = SideMarks().of(forecast, TYPE_MARKS)
    assert list(found) == [13, 2]
    assert found[13] == ("☆", "穴馬（8番人気）の中で複勝の期待値がいちばん高い（1.30）")
    assert found[2][0] == "注" and found[2][1].startswith("印の無い馬の中で、市場の見立て（5.0%）より来ると見る度合いがいちばん大きい")


def test_星は期待値が線に届かなくても毎レース付け_そのときは注を先に選ぶ() -> None:
    # 複勝の期待値はどの馬も線（1.25）未満。2 は市場の見立てより来ると見る度合いが正で、複勝の期待値も残りの穴馬でいちばん高い
    forecast = _forecast({2: {"place_value": 1.10, "updown": 0.4}, 13: {"place_value": 0.80}})
    found = SideMarks().of(forecast, TYPE_MARKS)
    # 前からの印と同じ順: 線以上の ☆ がいないので 注 を先に選び（2）、残りの穴馬（13）に表示だけの ☆
    assert {number: mark for number, (mark, _) in found.items()} == {13: "☆", 2: "注"}


def test_危険な人気馬は消_型の印が付いていれば型の印を優先して消は出さない() -> None:
    danger = {"mark": "消", "is_danger": True, "mark_reason": "危険な人気馬（3番人気）"}
    found = SideMarks().of(_forecast({11: danger}), TYPE_MARKS)
    assert found[11] == ("消", "危険な人気馬（3番人気）") and list(found)[-1] == 11   # 並びは ☆・注・消 の順
    # 3 は型の印（○）が付いているので、予想の 消 でも出さない
    assert not any(mark == "消" for mark, _ in SideMarks().of(_forecast({3: danger}), TYPE_MARKS).values())
    # 危険な人気馬でない 消（前の版の予想の、印の無い馬）は 消 にしない
    assert not any(mark == "消" for mark, _ in SideMarks().of(_forecast({11: {"mark": "消"}}), TYPE_MARKS).values())


def test_危険な人気馬に型の印が付いていれば_隠さずに注意の1行を出す() -> None:
    danger = {"mark": "消", "is_danger": True, "mark_reason": "危険な人気馬（1番人気）"}
    assert SideMarks.caution(_forecast({3: danger}), TYPE_MARKS) == "注意: ○ 3 は、人気馬の予想では危険な人気馬（型の印を優先して、消 にしていない）"
    # 型の印の付いていない危険な人気馬は 消 で出るので、注意は要らない。危険な人気馬がいなければ空
    assert SideMarks.caution(_forecast({11: danger}), TYPE_MARKS) == "" and SideMarks.caution(_forecast({}), TYPE_MARKS) == ""
    assert TypedForecast.of(_forecast({3: danger})).caution.startswith("注意: ○ 3 は、")


def test_候補がいなければ何も足さない() -> None:
    # 人気の無い予想（材料が無い）: ☆ の候補も 注 の候補もいない
    plain = typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.10)
    assert SideMarks().of(plain, TYPE_MARKS) == {}
    # 型の印の付かなかった馬がみな人気馬で、市場の見立てとの差も負
    favorites = {number: {"popularity": 1.0} for number in POPULARITY}
    assert SideMarks().of(_forecast(favorites), TYPE_MARKS) == {}


def test_予想のまとめは_買い目に入らない星と注を出さず_消は出す() -> None:
    danger = {"mark": "消", "is_danger": True, "mark_reason": "危険な人気馬（3番人気）"}
    extras = {13: {"place_value": 1.30}, 2: {"updown": 0.4}, 11: danger}
    # 何も買わないレース: ☆（13）と 注（2）は買い目に入らないので出さない。消（11）は危険な人気馬の印なので出す
    skipped = TypedForecast.of(_forecast(extras))
    assert skipped.marks == {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△", 11: "消"} and skipped.aim == "見送り"
    assert set(skipped.reasons) == {9, 11} and skipped.reasons[11] == "危険な人気馬（3番人気）"
    # 単勝と馬単を買い、足した高配当の3連複に ☆ の 13 が入るレース: 買う組に入っている ☆ は出す。注 の 2 は買わないので出さない
    merged = {number: {"popularity": popularity, "updown": -0.1, "market_top3": 0.2, **extras.get(number, {})} for number, popularity in POPULARITY.items()}
    bought = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.50, extras=merged,
                                             tickets=(high_ticket("3連複", 3, 9, 13),)))
    assert bought.marks == {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△", 13: "☆", 11: "消"}
    assert bought.reasons[13] == "穴馬（8番人気）の中で複勝の期待値がいちばん高い（1.30）。買う組に入っている" and bought.bet_note() == ""
