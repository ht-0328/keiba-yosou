"""TypeTables（型ごとの成績の表）と DayDigest（その日の成績を Discord の文にする）のテスト。値は架空。"""

from __future__ import annotations

from datetime import date

from 今週の予想.tests.test_race_type import EIGHT, EIGHT_ODDS, FLAGGED, HUGE_TOP3, VIEW
from 今週の予想.tests.typed_sample import big_upset, huge_upset, stakes_tickets, typed_forecast
from 今週の予想.typed_forecast import TypedForecast

from その日の結果.day_digest import ESTIMATE_LINE, DayDigest
from その日の結果.race_result import RaceResult
from その日の結果.tests.test_race_result import FINISHES, _forecast, _Payouts
from その日の結果.type_tables import ESTIMATE_LABEL, HUGE_TOTAL, NO_RECORD, STAKES_TOTAL, TYPE_TOTAL, UPSET_TOTAL, WAITING, TypeTables

DAY = date(2026, 11, 28)
#: 直した1着の確率。
FLAT = {5: 0.28, 7: 0.24, 3: 0.18, 9: 0.14, 1: 0.10, 2: 0.06}
#: 単勝オッズ（7 が1番人気・5 が2番人気）。期待値は 5 が 0.28 × 4.5 = 1.26 でいちばん高く、線（1.20）以上。6番人気の 2 は 0.90 で ☆ にならない。
ODDS = {7: 2.5, 5: 4.5, 3: 6.0, 9: 8.0, 1: 11.0, 2: 15.0}
#: ◎ の 5 は線に届かず（1.18）、6番人気の 2 が単勝 20倍（大穴）・期待値 0.057 × 20 = 1.14 で ☆ になる単勝オッズと、直した1着の確率。
STAR_ODDS = {**ODDS, 5: 4.2, 2: 20.0}
STAR_FLAT = {**FLAT, 2: 0.057}
#: 1・2番人気の 7・5 の3着以内の確率の合計が 1.32（1.30 以上。的中狙い）。
STRONG = {7: 0.70, 5: 0.62}


def _results() -> list[tuple[dict, RaceResult]]:
    """的中狙い（買い目なし）・期待値狙い（◎ 5 の単勝と馬単 5→7 が当たる）・高配当狙い（☆ 2 の単勝・複勝・3連複 3点が外れる）・結果待ち・
    型を判定できない予想 の5レース。払戻は 単勝 5 が 400円・馬単 5→7 が 1,800円（``_Payouts``）。着順は 1着 5・2着 7・3着 9。"""
    forecasts = [typed_forecast(FLAT, ODDS, top3=STRONG), typed_forecast(FLAT, ODDS), typed_forecast(STAR_FLAT, STAR_ODDS, level="大荒れ")]
    made = [(forecast, RaceResult.rejudged(forecast, FINISHES, _Payouts(), {})) for forecast in forecasts]
    waiting = typed_forecast(FLAT, ODDS)
    return [*made, (waiting, RaceResult.rejudged(waiting, [], _Payouts(known=False), {})), (_forecast(), RaceResult.rejudged(_forecast(), FINISHES, _Payouts(), {}))]


def test_通知の買い目の表は_レースごとの型と印と買った額と_買い目を出す型ごとと合計の成績() -> None:
    races, totals = TypeTables().build(DAY, _results())
    assert races.columns == ["レース", "型", "印", "1〜3着（馬番と印）", "◎", "型の買い目"]
    assert [row[1] for row in races.rows] == ["的中狙い", "期待値狙い", "高配当狙い", "期待値狙い", "-"]
    # 的中狙いのレースは、印は出すが何も買っていない。1〜3着には型ごとの印を添える
    assert races.rows[0][2:] == ["◎5 ○7 ▲3", "1着 5◎・2着 7○・3着 9△", "1着", "買わない"]
    # 期待値狙い: 単勝 1,000円 × 4倍 ＋ 馬単 5→7 500円 × 18倍。複勝と3連単は払戻の表に無いので 0
    assert races.rows[1][-1] == "5,600円 → 13,000円"
    assert races.rows[2][2:] == ["◎5 ○7 ▲3", "1着 5◎・2着 7○・3着 9△", "1着", "1,700円 → 0円"]   # ◎ は買わないが、着順は出す
    # 型を判定できない予想は、印も ◎ の着順も空で、1〜3着には前からの印
    assert races.rows[3][3] == WAITING and races.rows[4][2:5] == ["", "1着 5◎・2着 7○・3着 9－", ""]
    # 的中狙いのレースで何も買っていない日は、的中狙いの行が無い
    assert totals.rows == [["高配当狙い", 1, 0, "1,700円", "0円", "0.0%", "-1,700円"],
                           ["高配当狙いのうち 単勝", 1, 0, "300円", "0円", "0.0%", "-300円"],
                           ["高配当狙いのうち 複勝", 1, 0, "500円", "0円", "0.0%", "-500円"],
                           ["高配当狙いのうち 3連複", 1, 0, "900円", "0円", "0.0%", "-900円"],
                           ["期待値狙い", 1, 1, "5,600円", "13,000円", "232.1%", "+7,400円"],
                           ["期待値狙いのうち 単勝", 1, 1, "1,000円", "4,000円", "400.0%", "+3,000円"],
                           ["期待値狙いのうち 複勝", 1, 0, "1,000円", "0円", "0.0%", "-1,000円"],
                           ["期待値狙いのうち 馬単", 1, 1, "2,000円", "9,000円", "450.0%", "+7,000円"],
                           ["期待値狙いのうち 3連単", 1, 0, "1,600円", "0円", "0.0%", "-1,600円"],
                           [TYPE_TOTAL, 2, 1, "7,300円", "13,000円", "178.1%", "+5,700円"]]
    assert "結果の届いたレース 4／予想のあるレース 5。型の内訳は 的中狙い 1・高配当狙い 1・期待値狙い 1" in totals.note
    # 高配当狙いのレースは、1〜3着（5◎・7○・9△）が全部印の馬なのに ☆ の買い目が外れた
    assert "買って外れたレースのうち、1〜3着が全部印の馬だったレースは 1。" in totals.note


def test_消の馬の頭数と_3着以内に来た頭数を_合計の表の注に出す() -> None:
    # 1番人気の 7 を危険な人気馬の予想が消す（2着に来る）。消 の馬は印にも買い目にも入らない
    forecast = typed_forecast(FLAT, ODDS, extras={7: FLAGGED})
    result = RaceResult.rejudged(forecast, FINISHES, _Payouts(), {})
    assert result.typed_danger_counts() == (1, 1) and result.typed_top3() == "1着 5◎・2着 7消・3着 9▲"
    # 馬単 5→7 は買っていないので、当たるのは単勝 5 だけ。1〜3着に 消 がいるので「印は当たったのに取れなかった」には数えない
    assert result.typed_of("馬単").back == 0 and result.typed_of("単勝").text() == "1,000円 → 4,000円" and not result.typed_marks_missed()
    assert "消 の馬は 1頭で、うち3着以内に来たのは 1頭。" in TypeTables().build(DAY, [(forecast, result)])[1].note


def test_成績の文は_通知に出した買い目の成績だけを書く() -> None:
    results = _results()
    lines = DayDigest().text(DAY, results, TypeTables().build(DAY, results)[1]).splitlines()
    assert lines == ["**2026-11-28 中央の成績**（結果の届いたレース 4／予想のあるレース 5・結果待ち 1）",
                     "◎: 1着 3・2着 0・3着 0・着外 0",
                     "高配当狙い: 1レース中 0レース的中　1,700円 → 0円（回収率 0.0%・収支 -1,700円）",
                     "高配当狙いのうち 単勝: 1レース中 0レース的中　300円 → 0円（回収率 0.0%・収支 -300円）",
                     "高配当狙いのうち 複勝: 1レース中 0レース的中　500円 → 0円（回収率 0.0%・収支 -500円）",
                     "高配当狙いのうち 3連複: 1レース中 0レース的中　900円 → 0円（回収率 0.0%・収支 -900円）",
                     "期待値狙い: 1レース中 1レース的中　5,600円 → 13,000円（回収率 232.1%・収支 +7,400円）",
                     "期待値狙いのうち 単勝: 1レース中 1レース的中　1,000円 → 4,000円（回収率 400.0%・収支 +3,000円）",
                     "期待値狙いのうち 複勝: 1レース中 0レース的中　1,000円 → 0円（回収率 0.0%・収支 -1,000円）",
                     "期待値狙いのうち 馬単: 1レース中 1レース的中　2,000円 → 9,000円（回収率 450.0%・収支 +7,000円）",
                     "期待値狙いのうち 3連単: 1レース中 0レース的中　1,600円 → 0円（回収率 0.0%・収支 -1,600円）",
                     "型の買い目（合計）: 2レース中 1レース的中　7,300円 → 13,000円（回収率 178.1%・収支 +5,700円）"]
    # 買ったレースの無い型は、まとめて1行にする
    only_hit = _results()[:1]
    assert DayDigest().text(DAY, only_hit, TypeTables().build(DAY, only_hit)[1]).splitlines()[-1] == f"買ったレースなし: 高配当狙い・期待値狙い・{TYPE_TOTAL}"


class _StarPayouts(_Payouts):
    """``_Payouts`` に、複勝 9 の 250円と、3連複 5-7-9 の 700円を足したもの。"""

    def yen(self, race_id: str, ticket_type: str, combo: str) -> int | None:
        added = {("複勝", "09"): 250, ("3連複", "050709"): 700}
        return added[(ticket_type, combo)] if (ticket_type, combo) in added else super().yen(race_id, ticket_type, combo)


def test_星の買い目は_単勝と複勝と3連複を券種ごとに数える() -> None:
    # ☆ 9（6番人気・期待値 0.14 × 40 = 5.60。3着）の単勝（外れ）・複勝（当たり）と、3連複 ☆−◎○▲ の3点（5-7-9 が当たり）を買うレース。
    # ◎ の 5 は期待値 1.18 で線に届かないので、◎ の買い目は買わない
    forecast = typed_forecast(FLAT, {**ODDS, 5: 4.2, 9: 40.0})
    result = RaceResult.rejudged(forecast, FINISHES, _StarPayouts(), {})
    assert result.typed().text() == "1,700円 → 3,350円"
    assert result.typed_of("単勝").text() == "300円 → 0円" and result.typed_of("複勝").text() == "500円 → 1,250円"
    assert result.typed_of("3連複").text() == "900円 → 2,100円" and result.typed_of("馬単").text() == "買わない"
    results = [(forecast, result)]
    totals = TypeTables().build(DAY, results)[1]
    assert totals.rows == [["高配当狙い", 0, 0, "0円", "0円", "-", "+0円"],
                           ["期待値狙い", 1, 1, "1,700円", "3,350円", "197.1%", "+1,650円"],
                           ["期待値狙いのうち 単勝", 1, 0, "300円", "0円", "0.0%", "-300円"],
                           ["期待値狙いのうち 複勝", 1, 1, "500円", "1,250円", "250.0%", "+750円"],
                           ["期待値狙いのうち 3連複", 1, 1, "900円", "2,100円", "233.3%", "+1,200円"],
                           [TYPE_TOTAL, 1, 1, "1,700円", "3,350円", "197.1%", "+1,650円"]]
    lines = DayDigest().text(DAY, results, totals).splitlines()
    assert "期待値狙いのうち 3連複: 1レース中 1レース的中　900円 → 2,100円（回収率 233.3%・収支 +1,200円）" in lines
    assert lines[-1] == "買ったレースなし: 高配当狙い"


class _TrioPayouts(_Payouts):
    """``_Payouts`` に、3連複の1つの組（``combo``）の 5,000円を足したもの。"""

    def __init__(self, combo: str) -> None:
        super().__init__()
        self._combo = combo

    def yen(self, race_id: str, ticket_type: str, combo: str) -> int | None:
        return 5000 if (ticket_type, combo) == ("3連複", self._combo) else super().yen(race_id, ticket_type, combo)


def test_大荒れの買い目を買った日は_合計の下にそれだけを抜き出した行を出す() -> None:
    # 3連複が大荒れの見込みで、◎か○を含む印の3連複を買うレース（G1 なので ◎ と ☆ の買い目は見送り）。そのうち1つの組が 5,000円
    forecast = big_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G1"))
    stakes = TypedForecast.of(forecast).bets.upset_stakes()
    result = RaceResult.rejudged(forecast, FINISHES, _TrioPayouts(stakes[0][1]), {})
    spent = len(stakes) * 100
    assert result.typed_upset().text() == f"{spent:,}円 → 5,000円" and result.typed().text() == result.typed_upset().text()
    totals = TypeTables().build(DAY, [(forecast, result)])[1]
    assert [row[0] for row in totals.rows] == ["高配当狙い", "期待値狙い", TYPE_TOTAL, UPSET_TOTAL]
    assert totals.rows[-1] == [UPSET_TOTAL, 1, 1, f"{spent:,}円", "5,000円", f"{5000 / spent:.1%}", f"{5000 - spent:+,}円"]
    assert f"「{UPSET_TOTAL}」の行は" in totals.note
    # ◎ と ☆ の買い目も買うレース（G1 でない）は、型の行にその分も入り、大荒れの行は大荒れの買い目だけ
    open_race = big_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW))
    both = RaceResult.rejudged(open_race, FINISHES, _TrioPayouts(stakes[0][1]), {})
    assert both.typed_upset().stake == spent and both.typed().stake > spent
    # 大荒れの買い目を買わなかった日は、その行を出さない
    plain = typed_forecast(FLAT, ODDS)
    assert UPSET_TOTAL not in [row[0] for row in TypeTables().build(DAY, [(plain, RaceResult.rejudged(plain, FINISHES, _Payouts(), {}))])[1].rows]


def test_超荒れの買い目を買った日は_合計の下にそれだけを抜き出した行を出す() -> None:
    # 3連複が超荒れの見込みで、3連複 穴−◎○▲−大穴（単勝 20〜100倍）を買うレース（G1 なので ◎ と ☆ の買い目は見送り）。3連複の1つの組が 5,000円
    forecast = huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G1"), probability=HUGE_TOP3)
    stakes = TypedForecast.of(forecast).bets.huge_stakes()
    result = RaceResult.rejudged(forecast, FINISHES, _TrioPayouts(next(combo for ticket, combo, _ in stakes if ticket == "3連複")), {})
    spent = len(stakes) * 100
    assert result.typed_huge().text() == f"{spent:,}円 → 5,000円" and result.typed().text() == result.typed_huge().text()
    totals = TypeTables().build(DAY, [(forecast, result)])[1]
    assert [row[0] for row in totals.rows][-2:] == [TYPE_TOTAL, HUGE_TOTAL] and UPSET_TOTAL not in [row[0] for row in totals.rows]
    assert totals.rows[-1] == [HUGE_TOTAL, 1, 1, f"{spent:,}円", "5,000円", f"{5000 / spent:.1%}", f"{5000 - spent:+,}円"]
    assert f"「{HUGE_TOTAL}」の行は" in totals.note


def test_重賞の買い目を買った日は_的中狙いの行と_それだけを抜き出した行を出す() -> None:
    # 的中狙いの重賞: 印の買い目は出さず、重賞の買い目（3連複 2点 各 200円・3連単 1点 100円）だけを買う。3連複 5-7-9 が 700円
    forecast = typed_forecast(FLAT, ODDS, top3=STRONG, klass="G3", tickets=stakes_tickets({(5, 7, 9): 1.30, (1, 2, 3): 1.10}, {(5, 7, 9): 1.40}))
    result = RaceResult.rejudged(forecast, FINISHES, _StarPayouts(), {})
    assert result.race_type() == "的中狙い" and result.typed_stakes().text() == "500円 → 1,400円" and result.typed().text() == "500円 → 1,400円"
    results = [(forecast, result)]
    totals = TypeTables().build(DAY, results)[1]
    assert totals.rows == [["的中狙い", 1, 1, "500円", "1,400円", "280.0%", "+900円"],
                           ["的中狙いのうち 3連複", 1, 1, "400円", "1,400円", "350.0%", "+1,000円"],
                           ["的中狙いのうち 3連単", 1, 0, "100円", "0円", "0.0%", "-100円"],
                           ["高配当狙い", 0, 0, "0円", "0円", "-", "+0円"],
                           ["期待値狙い", 0, 0, "0円", "0円", "-", "+0円"],
                           [TYPE_TOTAL, 1, 1, "500円", "1,400円", "280.0%", "+900円"],
                           [STAKES_TOTAL, 1, 1, "500円", "1,400円", "280.0%", "+900円"]]
    assert f"「{STAKES_TOTAL}」の行は" in totals.note and totals.note.endswith("重賞の買い目を出すか決めたレースの内訳は 買い目あり 1")
    lines = DayDigest().text(DAY, results, totals).splitlines()
    assert lines[2] == "的中狙い: 1レース中 1レース的中　500円 → 1,400円（回収率 280.0%・収支 +900円）"
    assert lines[-2] == f"{STAKES_TOTAL}: 1レース中 1レース的中　500円 → 1,400円（回収率 280.0%・収支 +900円）" and lines[-1] == "買ったレースなし: 高配当狙い・期待値狙い"
    # 期待値狙いの重賞は、◎ と ☆ の買い目は見送り（オープン以上のレース）で、重賞の買い目だけを期待値狙いの行に数える
    value = typed_forecast(FLAT, ODDS, klass="G3", tickets=stakes_tickets({(5, 7, 9): 1.30}, {}))
    graded = RaceResult.rejudged(value, FINISHES, _StarPayouts(), {})
    assert graded.race_type() == "期待値狙い" and graded.typed_stakes().text() == "200円 → 1,400円" and graded.typed().text() == "200円 → 1,400円"
    assert [row[0] for row in TypeTables().build(DAY, [(value, graded)])[1].rows] == ["高配当狙い", "期待値狙い", TYPE_TOTAL, STAKES_TOTAL]
    # 重賞の買い目を買わなかった日は、どちらの行も出さない
    plain = typed_forecast(FLAT, ODDS, top3=STRONG)
    names = [row[0] for row in TypeTables().build(DAY, [(plain, RaceResult.rejudged(plain, FINISHES, _Payouts(), {}))])[1].rows]
    assert names == ["高配当狙い", "期待値狙い", TYPE_TOTAL]


def test_全部の結果が届いていれば_結果待ちは書かない() -> None:
    results = _results()[:3]
    heading = DayDigest().text(DAY, results, TypeTables().build(DAY, results)[1]).splitlines()[0]
    assert heading == "**2026-11-28 中央の成績**（結果の届いたレース 3／予想のあるレース 3）"


def test_通知の記録の無いレースは_通知の記録なしと出して_合計に入れない() -> None:
    forecast = typed_forecast(FLAT, ODDS)                    # 今の決まりで判定し直せば期待値狙いで買うレースだが、通知の記録が無い
    results = [*_results(), (forecast, RaceResult(forecast, FINISHES, _Payouts(), {}, None))]
    races, totals = TypeTables().build(DAY, results)
    assert races.rows[-1] == ["阪神 1R", NO_RECORD, "", "1着 5－・2着 7－・3着 9－", "", "買わない"]
    assert totals.rows == TypeTables().build(DAY, _results())[1].rows
    assert ("結果の届いたレース 5／予想のあるレース 6。うち通知の記録の無いレースは 1（何を通知したか分からないので、合計に入れない）。"
            "型の内訳は 的中狙い 1・高配当狙い 1・期待値狙い 1。") in totals.note
    lines = DayDigest().text(DAY, results, totals).splitlines()
    assert lines[0] == "**2026-11-28 中央の成績**（結果の届いたレース 5／予想のあるレース 6・結果待ち 1・通知の記録なし 1）"
    assert lines[1] == "◎: 1着 3・2着 0・3着 0・着外 0"
    # 重賞の買い目を出すか決めたレースが無い日は、その内訳を注に出さない
    assert "重賞の買い目を出すか決めたレースの内訳" not in totals.note


def test_判定し直した試算の表と文は_試算だと分かる() -> None:
    results = _results()
    races, totals = TypeTables(ESTIMATE_LABEL).build(DAY, results)
    assert races.title == "2026-11-28 の今の決まりで判定し直した買い目（試算。通知した内容とは限らない）（レースごと。買った額 → 戻った額）"
    assert totals.title == "2026-11-28 の今の決まりで判定し直した買い目（試算。通知した内容とは限らない）の合計"
    assert TypeTables().build(DAY, results)[1].title == "2026-11-28 の通知の買い目の合計"
    lines = DayDigest().text(DAY, results, totals, estimate=True).splitlines()
    assert lines[1] == ESTIMATE_LINE and lines[2].startswith("◎: 1着 ")
