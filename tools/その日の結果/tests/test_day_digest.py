"""TypeTables（型ごとの成績の表）と DayDigest（その日の成績を Discord の文にする）のテスト。値は架空。"""

from __future__ import annotations

from datetime import date

from 今週の予想.tests.typed_sample import typed_forecast

from その日の結果.day_digest import DayDigest
from その日の結果.race_result import RaceResult
from その日の結果.tests.test_race_result import FINISHES, _forecast, _Payouts
from その日の結果.type_tables import TYPE_TOTAL, WAITING, TypeTables

DAY = date(2026, 11, 28)
#: 抜けた馬がいる（1位 0.45）／いない（1位 0.28）。単勝オッズ。
CLEAR = {5: 0.45, 7: 0.20, 3: 0.15, 9: 0.10, 1: 0.06, 2: 0.04}
FLAT = {5: 0.28, 7: 0.24, 3: 0.18, 9: 0.14, 1: 0.10, 2: 0.06}
ODDS = {5: 2.5, 7: 4.0, 3: 6.0, 9: 9.0, 1: 15.0, 2: 30.0}


def _results() -> list[tuple[dict, RaceResult]]:
    """自信あり（馬単 5→7 が当たる）・混戦（買う線に届かず見送り）・荒れる（☆ 2 の単勝と3連複 3点が外れる）・結果待ち・型を判定できない予想 の5レース。
    払戻は 単勝 5 が 400円・馬単 5→7 が 1,800円（``_Payouts``）。着順は 1着 5・2着 7・3着 9。"""
    forecasts = [typed_forecast(CLEAR, ODDS, top=3, value=1.05),
                 typed_forecast(FLAT, ODDS, payout_rate=0.5, top=5, value=1.10),
                 typed_forecast(FLAT, ODDS, payout_rate=0.8)]   # 6番人気の 2 は期待値 0.06 × 30 = 1.80 なので ☆
    made = [(forecast, RaceResult(forecast, FINISHES, _Payouts(), {})) for forecast in forecasts]
    waiting = typed_forecast(CLEAR, ODDS)
    return [*made, (waiting, RaceResult(waiting, [], _Payouts(known=False), {})), (_forecast(), RaceResult(_forecast(), FINISHES, _Payouts(), {}))]


def test_通知の買い目の表は_レースごとの型と印と買った額と_買い目ごとと合計の成績() -> None:
    races, totals = TypeTables().build(DAY, _results())
    assert races.columns == ["レース", "型", "印", "1〜3着（馬番と前からの印）", "◎", "型の買い目"]
    assert [row[1] for row in races.rows] == ["自信あり", "混戦", "荒れる", "自信あり", "-"]
    assert races.rows[0][2:] == ["◎5 ○7 ▲3", "1着 5－・2着 7－・3着 9－", "1着", "100円 → 1,800円"]
    assert races.rows[1][-1] == "買わない"   # 見送りのレースは、何も買っていない（別の買い目を数えない）
    assert races.rows[2][2:] == ["◎5 ○7 ▲3", "1着 5－・2着 7－・3着 9－", "1着", "400円 → 0円"]   # ◎ は買わないが、着順は出す
    assert races.rows[3][3] == WAITING and races.rows[4][2] == "" and races.rows[4][4] == ""   # 型を判定できない予想は、印も ◎ の着順も空
    assert totals.rows == [["自信あり（的中狙い）", 1, 1, "100円", "1,800円", "1800.0%", "+1,700円"],
                           ["荒れる（高配当狙い）", 1, 0, "400円", "0円", "0.0%", "-400円"],
                           ["荒れるのうち 単勝", 1, 0, "100円", "0円", "0.0%", "-100円"],
                           ["荒れるのうち 3連複", 1, 0, "300円", "0円", "0.0%", "-300円"],
                           ["混戦（期待値狙い）", 0, 0, "0円", "0円", "-", "+0円"],
                           [TYPE_TOTAL, 2, 1, "500円", "1,800円", "360.0%", "+1,300円"]]
    assert "結果の届いたレース 4／予想のあるレース 5。型の内訳は 自信あり 1・荒れる 1・混戦 1" in totals.note


def test_混戦で買うレースは_本命の単勝と馬単を数える() -> None:
    # 型の買い目は 単勝 5 と 馬単 5→7・3・9・1（500円）。単勝 5 が 400円、馬単 5→7 が 1,800円
    forecast = typed_forecast(FLAT, ODDS, payout_rate=0.5, top=5, value=1.50)
    result = RaceResult(forecast, FINISHES, _Payouts(), {})
    assert result.typed().text() == "500円 → 2,200円"
    assert result.typed_of("単勝").text() == "100円 → 400円" and result.typed_of("馬単").text() == "400円 → 1,800円"


def test_成績の文は_通知に出した買い目の成績だけを書く() -> None:
    results = _results()
    lines = DayDigest().text(DAY, results, TypeTables().build(DAY, results)[1]).splitlines()
    assert lines == ["**2026-11-28 中央の成績**（結果の届いたレース 4／予想のあるレース 5・結果待ち 1）",
                     "◎: 1着 3・2着 0・3着 0・着外 0",
                     "自信あり（的中狙い）: 1レース中 1レース的中　100円 → 1,800円（回収率 1800.0%・収支 +1,700円）",
                     "荒れる（高配当狙い）: 1レース中 0レース的中　400円 → 0円（回収率 0.0%・収支 -400円）",
                     "荒れるのうち 単勝: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
                     "荒れるのうち 3連複: 1レース中 0レース的中　300円 → 0円（回収率 0.0%・収支 -300円）",
                     "型の買い目（合計）: 2レース中 1レース的中　500円 → 1,800円（回収率 360.0%・収支 +1,300円）",
                     "買ったレースなし: 混戦（期待値狙い）"]


class _WidePayouts(_Payouts):
    """``_Payouts`` に、3連複 5-7-9 の 700円を足したもの。"""

    def yen(self, race_id: str, ticket_type: str, combo: str) -> int | None:
        return 700 if (ticket_type, combo) == ("3連複", "050709") else super().yen(race_id, ticket_type, combo)


def test_型の買い目に2つ以上の券種があれば_型の行の下に券種ごとの内訳を出す() -> None:
    # 荒れる: ☆ 9（6番人気・期待値 0.14 × 40 = 5.60）の単勝（外れ）と、3連複 ☆−◎○▲ の3点（5-7-9 が当たり）を買うレース
    forecast = typed_forecast(FLAT, {**ODDS, 9: 40.0}, payout_rate=0.8)
    result = RaceResult(forecast, FINISHES, _WidePayouts(), {})
    assert result.typed().text() == "400円 → 700円"
    assert result.typed_of("単勝").text() == "100円 → 0円" and result.typed_of("3連複").text() == "300円 → 700円"
    assert result.typed_of("馬単").text() == "買わない"
    results = [(forecast, result)]
    totals = TypeTables().build(DAY, results)[1]
    assert totals.rows[:4] == [["自信あり（的中狙い）", 0, 0, "0円", "0円", "-", "+0円"],
                               ["荒れる（高配当狙い）", 1, 1, "400円", "700円", "175.0%", "+300円"],
                               ["荒れるのうち 単勝", 1, 0, "100円", "0円", "0.0%", "-100円"],
                               ["荒れるのうち 3連複", 1, 1, "300円", "700円", "233.3%", "+400円"]]
    assert [row[0] for row in totals.rows[4:]] == ["混戦（期待値狙い）", TYPE_TOTAL]
    lines = DayDigest().text(DAY, results, totals).splitlines()
    assert "荒れるのうち 3連複: 1レース中 1レース的中　300円 → 700円（回収率 233.3%・収支 +400円）" in lines


def test_全部の結果が届いていれば_結果待ちは書かない() -> None:
    results = _results()[:3]
    heading = DayDigest().text(DAY, results, TypeTables().build(DAY, results)[1]).splitlines()[0]
    assert heading == "**2026-11-28 中央の成績**（結果の届いたレース 3／予想のあるレース 3）"
