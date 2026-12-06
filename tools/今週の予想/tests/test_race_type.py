"""レースの型（``RaceType``）と、型ごとの印（``TypeMarks``）・買い目（``TypeBets``）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.race_type import CONFIDENT, OPEN, UPSET, RaceType
from 今週の予想.tests.typed_sample import high_ticket, typed_forecast, upset_ticket
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks
from 今週の予想.typed_forecast import TypedForecast

#: 抜けた馬がいる（1位 0.45・2位 0.20）。
CLEAR = {3: 0.45, 7: 0.20, 1: 0.15, 5: 0.10, 9: 0.06, 2: 0.04}
#: 抜けた馬がいない（1位 0.28・2位 0.24）。
FLAT = {3: 0.28, 7: 0.24, 1: 0.18, 5: 0.14, 9: 0.10, 2: 0.06}
ODDS = {3: 2.5, 7: 4.0, 1: 6.0, 5: 9.0, 9: 15.0, 2: 30.0}


def test_型は_自信あり_荒れる_混戦_の順に先に当てはまったものに決める() -> None:
    assert RaceType.of(typed_forecast(CLEAR, ODDS, payout_rate=0.90)).kind == CONFIDENT   # 荒れる見込みが高くても、抜けた馬がいれば自信あり
    assert RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=0.77)).kind == UPSET
    assert RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=0.76)).kind == OPEN
    assert RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=None)).kind == OPEN        # 配当率の無いレースは混戦
    # 1位が線以上でも、2番手との差が線に届かなければ自信ありにしない
    close = {3: 0.38, 7: 0.33, 1: 0.29}
    assert RaceType.of(typed_forecast(close, ODDS, payout_rate=0.5)).kind == OPEN
    found = RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=0.55))
    assert found.text() == "型: 混戦 → 期待値狙い（勝つ確率1位 28%・2番手との差 4ポイント・荒れる見込み 55%）"


def test_確率はレースの中で合計1にそろえてから線と比べる() -> None:
    doubled = {number: probability * 0.5 for number, probability in CLEAR.items()}   # 合計 0.5 でも、そろえれば 1位は 0.45
    assert RaceType.of(typed_forecast(doubled, ODDS)).kind == CONFIDENT


def test_直した確率の無い予想は_型を判定できない() -> None:
    before = typed_forecast({}, ODDS)
    found = RaceType.of(before)
    assert not found.judged and found.text() == "型: 判定できない（単勝・複勝・馬連のオッズがそろわない）"
    assert RaceType.of(typed_forecast({}, ODDS, timing="前日")).reason == "当日の予想で判定する"
    typed = TypedForecast.of(before)
    assert typed.marks == {} and typed.top is None and typed.bets.line() == "買い目: なし（単勝・複勝・馬連のオッズがそろわない）"


def test_自信ありは_確率の順の印で_本命の期待値が線以上なら馬単の1点() -> None:
    forecast = typed_forecast(CLEAR, ODDS)   # ◎ 3 の期待値は 0.45 × 2.5 = 1.125
    typed = TypedForecast.of(forecast)
    assert typed.marks == {3: "◎", 7: "○", 1: "▲", 5: "△", 9: "△"} and typed.top == 3
    assert typed.top_reason == "勝つ確率がいちばん高い"
    assert typed.bets.stakes() == [("馬単", "0307", 100)]
    assert typed.bets.line() == "買い目（合計 100円）: 馬単 3→7 100円（◎ の期待値 1.12）"
    low = TypedForecast.of(typed_forecast(CLEAR, {**ODDS, 3: 2.0}))   # 0.45 × 2.0 = 0.90
    assert low.bets.stakes() == [] and low.bets.line() == "買い目: なし（◎ の期待値 0.90。1.05 以上で買う）"


def test_混戦は_期待値1位が本命で_期待値が線以上なら単勝と馬単4点() -> None:
    forecast = typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.50)
    typed = TypedForecast.of(forecast)
    # ◎ は期待値1位の 9、○▲△ は 9 を除いた勝つ確率の高い順
    assert typed.marks == {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△"}
    assert typed.top_reason == "単勝 30倍以下の馬の中で期待値がいちばん高い"
    assert typed.bets.stakes() == [("単勝", "09", 100), ("馬単", "0903", 100), ("馬単", "0907", 100), ("馬単", "0901", 100), ("馬単", "0905", 100)]
    assert typed.bets.line() == "買い目（合計 500円）: 単勝 9 100円 ／ 馬単 1着流し 9 → 1・3・5・7 各 100円（5点 500円。◎ の期待値 1.50）"
    low = TypeBets.of(typed_forecast(FLAT, ODDS, top=9, value=1.19), RaceType.of(forecast))
    assert low.line() == "買い目: なし（◎ の期待値 1.19。1.20 以上で買う。高配当のワイド・3連複も無い）"


def test_型の行は_買い目の出るレースだけ狙いを言い_出ないレースは見送りと言う() -> None:
    # 自信あり: ◎ 3 の期待値 0.45 × 2.5 = 1.125 で買う → 的中狙い。荒れる見込みは型を決めるのに使っていないので出さない
    bought = TypedForecast.of(typed_forecast(CLEAR, ODDS, payout_rate=0.80))
    assert bought.aim == "的中狙い" and bought.type_line() == "型: 自信あり → 的中狙い（勝つ確率1位 45%・2番手との差 25ポイント）"
    # 同じ自信ありでも、◎ の期待値が線に届かず買わないレースは「的中狙い」と言わない
    skipped = TypedForecast.of(typed_forecast(CLEAR, {**ODDS, 3: 2.0}, payout_rate=0.80))
    assert skipped.bets.stakes() == [] and skipped.aim == "見送り"
    assert skipped.type_line() == "型: 自信あり → 見送り（勝つ確率1位 45%・2番手との差 25ポイント）"
    # 混戦・荒れるも同じ。かっこの中には、型を決めるのに使った荒れる見込みも出す
    flat = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.55, top=9, value=1.10))
    assert flat.type_line() == "型: 混戦 → 見送り（勝つ確率1位 28%・2番手との差 4ポイント・荒れる見込み 55%）"
    assert TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.10)).type_line().startswith("型: 荒れる → 見送り（")
    # 型を判定できないレースは、狙いも見送りも言わない
    unknown = TypedForecast.of(typed_forecast({}, ODDS))
    assert unknown.aim == "" and unknown.type_line() == "型: 判定できない（単勝・複勝・馬連のオッズがそろわない）"


def test_買い目は型ごとの買い目だけで_本命と別の馬の単勝は出さない() -> None:
    # 自信あり: 通知の ◎ は勝つ確率1位の 3。期待値1位の馬（9）の単勝は、型の判断と食い違うので出さない
    other = TypedForecast.of(typed_forecast(CLEAR, ODDS, top=9, value=1.30))
    assert other.stakes() == [("馬単", "0307", 100)] and other.top == 3
    # 混戦で買う線に届かないレースは、何も買わない（「買い目: なし」の下に別の買い目を並べない）
    assert TypedForecast.of(typed_forecast(FLAT, ODDS, top=9, value=1.10)).stakes() == []
    # 混戦で買うレースの単勝は ◎ の単勝
    bought = TypedForecast.of(typed_forecast(FLAT, ODDS, top=9, value=1.50))
    assert bought.top == 9 and bought.stakes()[0] == ("単勝", "09", 100)


def test_印は買うものに合わせて付ける_単勝で勝負しないレースは買う組の馬に付ける() -> None:
    # 混戦で ◎ の期待値 1.09: 単勝と馬単は買わず、買うのは高配当の3連複 3-5-7 の1点だけ。単勝で勝負しないので、期待値1位の 9 ではなく、
    # 買う組の馬に、勝つ確率の高い順（3・7・5）で印を付ける
    only_trio = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.09, tickets=(high_ticket("3連複", 3, 5, 7),)))
    assert only_trio.marks == {3: "◎", 7: "○", 5: "▲"} and only_trio.top == 3
    assert only_trio.top_reason == "買う組にいちばん多く入る（同じ数なら勝つ確率の高い馬）" and only_trio.bet_note() == ""
    # 組に入る回数の多い馬が先（9 は2組、ほかは1組ずつ）
    two = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.10,
                                          tickets=(high_ticket("ワイド", 5, 9), high_ticket("3連複", 2, 7, 9))))
    assert two.marks == {9: "◎", 7: "○", 5: "▲", 2: "△"}
    # 単勝で勝負するレース（◎ の期待値が線以上）は、単勝を買う馬が ◎。足した組に印の無い馬が入るときは、隠さずに1行添える
    full = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.50,
                                           tickets=(high_ticket("ワイド", 5, 9), high_ticket("3連複", 2, 3, 7))))
    assert full.top == 9 and full.stakes()[0] == ("単勝", "09", 100) and full.marks == {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△"}
    assert full.bet_note() == "※ 高配当の買い目は、組ごとの確率とオッズで選ぶので、印の無い 2 も入る"
    # 何も買わないレースは、期待値1位の馬が ◎（買うならこの馬）。注は無い
    skipped = TypedForecast.of(typed_forecast(FLAT, ODDS, top=9, value=1.10))
    assert skipped.top == 9 and skipped.bet_note() == ""


def test_荒れるは_高配当の馬単の1着に多く入る馬が本命で_その組を全部買う() -> None:
    tickets = (upset_ticket(9, 3), upset_ticket(9, 7), upset_ticket(5, 9), {**upset_ticket(2, 3), "dropped": "オッズ無し"})
    forecast = typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.10, tickets=tickets)
    typed = TypedForecast.of(forecast)
    assert typed.race_type.kind == UPSET
    # 1着に 9 が2回・5 が1回。残りは組に入る回数、その次に勝つ確率の順。外した点は数えない
    assert typed.marks == {9: "◎", 5: "○", 3: "▲", 7: "△"}
    assert typed.top_reason == "高配当の馬単で1着にいちばん多く入る"
    assert typed.bets.stakes() == [("馬単", "0903", 100), ("馬単", "0907", 100), ("馬単", "0509", 100)]
    assert typed.bets.line().startswith("買い目（合計 300円）: 馬単 ") and typed.bets.line().endswith("各 100円（3点 300円）")
    # 組が1つも無く、◎ の期待値も線に届かない荒れるのレースは、混戦と同じ並びの印（◎ は期待値1位の馬）で、買い目はなし
    none = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.10))
    assert none.marks == {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△"} and none.aim == "見送り"
    assert none.bets.line() == "買い目: なし（◎ の期待値 1.10。1.20 以上で単勝と馬単を買う。60倍以上で期待値 1.15 以上の馬単も無い）"
    assert TypeMarks().top_reason(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.5), none.race_type) == "単勝 30倍以下の馬の中で期待値がいちばん高い"


def test_混戦は_期待値が線以上なら高配当のワイドを足し_高配当の3連複は線なしで足す() -> None:
    tickets = (high_ticket("ワイド", 5, 9), high_ticket("ワイド", 2, 9), high_ticket("3連複", 3, 7, 9),
               {**high_ticket("3連複", 1, 2, 9), "dropped": "オッズ無し"})
    # ◎ の期待値 1.10: 単勝と馬単の線（1.20）には届かないが、ワイドを足す線（1.10）には届く。外した点は買わない
    typed = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.10, tickets=tickets))
    assert typed.bets.stakes() == [("ワイド", "0509", 100), ("ワイド", "0209", 100), ("3連複", "030709", 100)]
    wide, trio = typed.bets.parts
    assert wide.startswith("ワイド（高配当） ") and wide.endswith(" 各 100円（2点 200円）")
    assert trio.startswith("3連複（高配当） ") and trio.endswith(" 100円（1点 100円）")
    assert typed.bets.line() == f"買い目（合計 300円）: {wide} ／ {trio}"
    assert typed.aim == "期待値狙い" and typed.stakes() == typed.bets.stakes()
    # ◎ の期待値がワイドを足す線に届かなければ、3連複だけ
    low = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.09, tickets=tickets))
    assert [stake[0] for stake in low.bets.stakes()] == ["3連複"]
    # 単勝と馬単の線も超えたレースは、主な買い目のあとに足す
    full = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.50, tickets=tickets))
    assert [stake[0] for stake in full.bets.stakes()] == ["単勝", "馬単", "馬単", "馬単", "馬単", "ワイド", "ワイド", "3連複"]
    assert full.bets.yen == 800 and len(full.bets.parts) == 3
    # 高配当の買い目が無いレースは、理由に添える（ワイドは線に届いたときだけ）
    none = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.5, top=9, value=1.09))
    assert none.bets.line() == "買い目: なし（◎ の期待値 1.09。1.20 以上で買う。高配当の3連複も無い）"


def test_荒れるは_期待値1位の馬が線以上なら高配当のワイドを_1番人気が線以上なら高配当の3連複を足す() -> None:
    tickets = (upset_ticket(9, 3), high_ticket("ワイド", 5, 9), high_ticket("3連複", 3, 7, 9))
    long_odds = {**ODDS, 3: 3.5}   # 1番人気の単勝が 3.5倍
    both = TypedForecast.of(typed_forecast(FLAT, long_odds, payout_rate=0.80, top=9, value=1.20, tickets=tickets))
    # 期待値1位の 9 が 1.20 以上なので、単勝 9 と馬単 9→相手4頭も買う。荒れる型の馬単 9→3 は同じ馬券なので、1回だけ買う
    assert both.bets.stakes() == [("単勝", "09", 100), ("馬単", "0903", 100), ("馬単", "0907", 100), ("馬単", "0901", 100), ("馬単", "0905", 100),
                                  ("ワイド", "0509", 100), ("3連複", "030709", 100)]
    # 単勝で勝負するので、単勝を買う馬が ◎
    assert both.top == 9 and both.top_reason == "単勝 30倍以下の馬の中で期待値がいちばん高い" and both.aim == "高配当狙い"
    # 期待値1位の馬が線に届かなければ単勝・馬単もワイドも足さず、1番人気が線に届かなければ3連複は足さない
    no_wide = TypedForecast.of(typed_forecast(FLAT, long_odds, payout_rate=0.80, top=9, value=1.19, tickets=tickets))
    assert [stake[0] for stake in no_wide.bets.stakes()] == ["馬単", "3連複"] and no_wide.top_reason == "高配当の馬単で1着にいちばん多く入る"
    no_trio = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.20, tickets=tickets))
    assert [stake[0] for stake in no_trio.bets.stakes()] == ["単勝", "馬単", "馬単", "馬単", "馬単", "ワイド"]
    # 荒れる型の馬単が無くても、ほかの買い目があれば買う
    only = TypedForecast.of(typed_forecast(FLAT, long_odds, payout_rate=0.80, top=9, value=1.19, tickets=tickets[1:]))
    assert [stake[0] for stake in only.bets.stakes()] == ["3連複"] and only.marks == {3: "◎", 7: "○", 9: "▲"}
    # どれも無ければ、買わない理由を全部並べる（足す買い目は、線を超えていたものだけ）
    none = TypedForecast.of(typed_forecast(FLAT, long_odds, payout_rate=0.80, top=9, value=1.19))
    assert none.bets.line() == "買い目: なし（◎ の期待値 1.19。1.20 以上で単勝と馬単を買う。60倍以上で期待値 1.15 以上の馬単も無い。高配当の3連複も無い）"
    # 期待値1位の馬を決められないレース（材料のオッズがそろわない）は、馬単の理由だけ
    unknown = TypeBets.of(typed_forecast(FLAT, ODDS, payout_rate=0.80), none.race_type)
    assert unknown.line() == "買い目: なし（60倍以上で期待値 1.15 以上の馬単が無い）"


def test_荒れるでも_本命の期待値が線以上なら_単勝と馬単を買う() -> None:
    # 荒れるの型で、買う組が無くても、期待値1位の 9 が 1.20 以上なら、混戦と同じ 単勝 9 と 馬単 9→相手4頭
    typed = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.30))
    assert typed.race_type.kind == UPSET and typed.aim == "高配当狙い" and typed.top == 9
    assert typed.bets.stakes() == [("単勝", "09", 100), ("馬単", "0903", 100), ("馬単", "0907", 100), ("馬単", "0901", 100), ("馬単", "0905", 100)]
    assert typed.bets.line() == "買い目（合計 500円）: 単勝 9 100円 ／ 馬単 1着流し 9 → 1・3・5・7 各 100円（5点 500円。◎ の期待値 1.30）"
    # 荒れる型の馬単が別の組なら、両方買う（買い方ごとに分かれる）
    with_exacta = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.30, tickets=(upset_ticket(5, 2),)))
    assert with_exacta.bets.stakes()[-1] == ("馬単", "0502", 100) and len(with_exacta.bets.parts) == 2 and with_exacta.bets.yen == 600
    assert with_exacta.bet_note() == "※ 高配当の買い目は、組ごとの確率とオッズで選ぶので、印の無い 2 も入る"


def test_自信ありには_高配当のワイドと3連複を足さない() -> None:
    tickets = (high_ticket("ワイド", 3, 7), high_ticket("3連複", 1, 3, 7))
    typed = TypedForecast.of(typed_forecast(CLEAR, ODDS, tickets=tickets))
    assert typed.bets.stakes() == [("馬単", "0307", 100)] and len(typed.bets.parts) == 1
