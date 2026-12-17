"""TypedDecision（1レースの判断を保存して読み直せる形にしたもの）のテスト。値は架空。"""

from __future__ import annotations

import json

from 今週の予想.tests.typed_sample import typed_forecast
from 今週の予想.typed_decision import MARK_GROUP, TypedDecision
from 今週の予想.typed_forecast import TypedForecast

#: 直した1着の確率と単勝オッズ。期待値は 5 が 0.28 × 4.5 = 1.26 でいちばん高く、線（1.20）以上（期待値狙いで ◎ 5 を買う）。
FLAT = {5: 0.28, 7: 0.24, 3: 0.18, 9: 0.14, 1: 0.10, 2: 0.06}
ODDS = {7: 2.5, 5: 4.5, 3: 6.0, 9: 8.0, 1: 11.0, 2: 15.0}


def _decision(forecast: dict) -> tuple[TypedDecision, TypedForecast]:
    typed = TypedForecast.of(forecast, {})
    return TypedDecision.of(forecast, typed), typed


def test_判断は_型と全頭の印と買い目の点と金額を_判定した結果のまま持つ() -> None:
    forecast = typed_forecast(FLAT, ODDS)
    decision, typed = _decision(forecast)
    assert decision.kind == typed.race_type.kind and decision.aim == typed.aim
    # 印は全頭（印の無い馬は －）。印の付いた馬だけ取り出すと、判定した印と同じ
    assert set(decision.marks) == set(FLAT) and decision.marked == typed.marks and decision.top == typed.top == 5
    # 買う点は、判定した買い目と同じ券種・組番・金額（区分が付く）
    assert decision.stakes() == typed.bets.stakes() and decision.stakes()
    assert {group for *_, group in decision.tickets} == {MARK_GROUP}
    assert decision.stakes(MARK_GROUP) == decision.stakes() and decision.stakes("重賞") == []


def test_判断は_書いて読み直しても同じ() -> None:
    decision, _ = _decision(typed_forecast(FLAT, ODDS))
    body = json.loads(json.dumps(decision.to_dict(), ensure_ascii=False))
    assert TypedDecision.from_dict(body) == decision


def test_買わないレースと型を判定できないレースは_理由を持つ() -> None:
    # 直した1着の確率の入っていない予想は、型を判定できない（買い目なし。理由を持つ）
    decision, typed = _decision({**typed_forecast(FLAT, ODDS), "public_rule": {}})
    assert decision.kind is None and decision.tickets == () and decision.type_reason == typed.race_type.reason != ""
    assert decision.reason == typed.bets.reason != ""
    assert TypedDecision.from_dict(decision.to_dict()) == decision
