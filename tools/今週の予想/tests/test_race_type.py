"""レースの型（``RaceType``）と、型ごとの印（``TypeMarks``）・買い目（``TypeBets``）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.race_type import CONFIDENT, OPEN, UPSET, RaceType
from 今週の予想.tests.typed_sample import typed_forecast, upset_ticket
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
    assert low.line() == "買い目: なし（◎ の期待値 1.19。1.20 以上で買う）"


def test_公開ルールの単勝は_通知の本命と違う馬ならその旨を添え_型の買い目と同じ単勝なら重ねて買わない() -> None:
    # 自信あり: 通知の ◎ は勝つ確率1位の 3。公開ルールの直した ◎（期待値1位）は 9
    other = TypedForecast.of(typed_forecast(CLEAR, ODDS, top=9, value=1.30))
    assert other.public_win.line() == "公開ルールの単勝: 9 100円（期待値 1.30。◎ 3 とは別の馬）"
    assert other.stakes() == [("馬単", "0307", 100), ("単勝", "09", 100)]
    # 混戦で買わないレース: 通知の ◎ と同じ馬。単勝だけを買う
    same = TypedForecast.of(typed_forecast(FLAT, ODDS, top=9, value=1.10))
    assert same.public_win.line() == "公開ルールの単勝: 9 100円（期待値 1.10）" and same.stakes() == [("単勝", "09", 100)]
    # 混戦で買うレース: 型の買い目に同じ単勝があるので、足して買う点は無い
    bought = TypedForecast.of(typed_forecast(FLAT, ODDS, top=9, value=1.50))
    assert bought.public_win.line() == "公開ルールの単勝: 9（買い目の単勝と同じ馬券。重ねて買わない）"
    assert bought.public_win.yen == 0 and bought.stakes() == bought.bets.stakes()
    # 判定できないレースは「なし」と理由
    none = TypedForecast.of(typed_forecast(FLAT, ODDS))
    assert none.public_win.line() == "公開ルールの単勝: なし（単勝・複勝・馬連のオッズがそろわない）" and none.public_win.yen == 0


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
    # 組が1つも無い荒れるのレースは、混戦と同じ並びの印で、買い目はなし
    none = TypedForecast.of(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.50))
    assert none.marks == {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△"}
    assert none.bets.line() == "買い目: なし（60倍以上で期待値 1.15 以上の馬単が無い）"
    assert TypeMarks().top_reason(typed_forecast(FLAT, ODDS, payout_rate=0.80, top=9, value=1.5), none.race_type) == "単勝 30倍以下の馬の中で期待値がいちばん高い"
