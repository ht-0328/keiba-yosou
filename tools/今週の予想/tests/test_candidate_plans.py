"""候補案（通知には出さずに並べて記録する案）のテスト。値は架空。"""

from __future__ import annotations

import json

from 今週の予想 import full_field_type_candidate, place_only_candidate
from 今週の予想.candidate_plans import CANDIDATE_VERSION, FAILURE_KEY, VERSION_KEY, CandidatePlans
from 今週の予想.decision_inputs import DecisionInputs
from 今週の予想.full_field_type_candidate import FullFieldTypeCandidate
from 今週の予想.place_only_candidate import BELOW_LINE, NO_MATERIAL, TWO_PLACES, PlaceOnlyCandidate
from 今週の予想.race_type import HIT, VALUE, RaceType
from 今週の予想.tests.typed_sample import typed_forecast
from 今週の予想.typed_decision import TypedDecision
from 今週の予想.typed_forecast import TypedForecast

#: 8頭。直した1着の確率と単勝オッズ（1番が1番人気 … 8番が8番人気）。期待値は 5番が 0.12 × 12 = 1.44 でいちばん高い（◎ 5 を買う）。
FLAT = {1: 0.30, 2: 0.22, 3: 0.14, 4: 0.10, 5: 0.12, 6: 0.06, 7: 0.04, 8: 0.02}
ODDS = {1: 2.0, 2: 3.5, 3: 6.0, 4: 9.0, 5: 12.0, 6: 20.0, 7: 30.0, 8: 60.0}
#: 予想の3着以内の確率（合計 3.0）。1・2番人気の合計は 1.13 で、的中狙いの線（1.30）に届かない。
TOP3 = {1: 0.58, 2: 0.55, 3: 0.60, 4: 0.40, 5: 0.35, 6: 0.25, 7: 0.17, 8: 0.10}
#: 3番人気の 3 を、危険な人気馬の予想が消す項目（1着の予想は市場の見立てより低いので、取り消されない）。
DANGER = {"danger_score": 0.08, "danger_line": 0.05, "out_probability": 0.50, "market_out": 0.42, "win_probability": 0.10, "market_win": 0.20}


def _forecast(extras: dict | None = None, **parts) -> dict:
    return typed_forecast(FLAT, ODDS, top3=TOP3, extras=extras, **parts)


def test_消の確率を配らないと_型の線と比べる数が下がり_型が変わる() -> None:
    forecast = _forecast({3: DANGER})
    current = TypedForecast.of(forecast, {})
    # 今の決まり: 0.60 の 3 を消すと、残りは 3.0 ÷ 2.4 = 1.25 倍。1・2番人気の合計は 1.13 → 1.41 で的中狙い
    assert current.race_type.kind == HIT and round(current.race_type.heads_rate, 4) == 1.4125
    made = FullFieldTypeCandidate().of(forecast, current, {})
    # 候補: 消 の判定は同じで、線と比べる数だけ全頭の確率（1.13。的中狙いにならない）
    assert made["消"] == [3] and made["今の型"] == HIT and made["候補の型"] == VALUE and made["型が変わる"] is True
    assert round(made["候補の1・2番人気の合計"], 4) == 1.13 and round(made["今の1・2番人気の合計"], 4) == 1.4125
    assert made["全頭の3着以内の確率"]["1"] == 0.58 and round(made["配り直した3着以内の確率"]["1"], 4) == 0.725
    assert "3" in made["全頭の3着以内の確率"] and "3" not in made["配り直した3着以内の確率"]
    # 型が変わるレースは、候補の型で組み直した判断も残す（消 の 3 は、候補でも印にも買い目にも入らない）
    decision = TypedDecision.from_dict(made["候補の判断"])
    assert decision.kind == VALUE and decision.marks[3] == "消" and decision.top == 5 and decision.stakes()
    assert all("03" not in [combo[index:index + 2] for index in range(0, len(combo), 2)] for _, combo, _ in decision.stakes())
    assert current.bets.tickets == ()                       # 今の決まりは的中狙いで買わない


def test_消がいなければ_候補の型は今の型と同じで_候補の判断は残さない() -> None:
    forecast = _forecast()
    current = TypedForecast.of(forecast, {})
    made = FullFieldTypeCandidate().of(forecast, current, {})
    assert made["消"] == [] and made["今の型"] == made["候補の型"] == VALUE and made["型が変わる"] is False and made["候補の判断"] is None
    assert made["全頭の3着以内の確率"] == made["配り直した3着以内の確率"]
    # 配らない切り替えは、消 のいないレースの型を変えない
    assert RaceType.of(forecast, redistribute=False) == RaceType.of(forecast)


def _place(low: dict[int, float], high: dict[int, float] | None = None) -> dict:
    return {number: {"place_odds_low": value, **({"place_odds_high": high[number]} if high else {})} for number, value in low.items()}


def test_複勝は_3着以内の確率と複勝の最低オッズの積で_単勝と別に決める() -> None:
    # ◎ 5 は単勝の期待値 1.44 で、今の決まりは単勝と一緒に複勝 1,000円を買う。複勝の期待値は 0.35 × 2.4 = 0.84 で、候補は買わない
    forecast = _forecast(_place({5: 2.4}, {5: 3.2}))
    current = TypedForecast.of(forecast, {})
    assert ("複勝", "05", 1000) in current.bets.tickets
    made = PlaceOnlyCandidate().of(forecast, current)
    assert (made["頭数"], made["払戻の対象の着順"], made["線"], made["型"]) == (8, 3, 1.0, VALUE)
    # ☆ の 6（6番人気・単勝の期待値 1.20）も複勝を買う馬。複勝オッズが無いので、候補は買わない
    assert [(horse["印"], horse["馬番"], horse["今の複勝の金額"], horse["候補の複勝の金額"], horse["候補が買わない理由"]) for horse in made["馬"][1:]] == [
        ("☆", 6, 500, 0, NO_MATERIAL)]
    horse = made["馬"][0]
    assert (horse["印"], horse["馬番"], horse["今の複勝の金額"], horse["候補の複勝の金額"], horse["候補が買わない理由"]) == ("◎", 5, 1000, 0, BELOW_LINE)
    assert round(horse["期待値（最低オッズ）"], 4) == 0.84 and round(horse["期待値（最低と最高の中央）"], 4) == 0.98
    # 複勝の最低オッズが 3.0 なら 1.05 で、候補も買う（金額は今の決まりと同じ）
    bought = PlaceOnlyCandidate().of(_forecast(_place({5: 3.0})), current)["馬"][0]
    assert bought["候補の複勝の金額"] == 1000 and bought["候補が買わない理由"] == "" and bought["期待値（最低と最高の中央）"] is None


def test_複勝の材料が無い馬と_払戻が2着までのレースは_候補は買わない() -> None:
    current = TypedForecast.of(_forecast(), {})
    assert PlaceOnlyCandidate().of(_forecast(), current)["馬"][0]["候補が買わない理由"] == NO_MATERIAL
    # 7頭のレースは複勝が2着までしか払い戻されない（3着以内の確率では決めない）
    seven = {number: value for number, value in FLAT.items() if number != 8}
    forecast = typed_forecast(seven, {number: ODDS[number] for number in seven}, top3=TOP3, extras=_place({5: 9.0}))
    made = PlaceOnlyCandidate().of(forecast, TypedForecast.of(forecast, {}))
    assert made["払戻の対象の着順"] == 2 and made["馬"][0]["候補が買わない理由"] == TWO_PLACES and made["馬"][0]["候補の複勝の金額"] == 0


def test_複勝だけを変えても_ほかの券種の判断は変わらない() -> None:
    forecast = _forecast(_place({5: 2.4}))
    before = TypedForecast.of(forecast, {})
    PlaceOnlyCandidate().of(forecast, before)
    after = TypedForecast.of(forecast, {})
    assert before == after and TypedDecision.of(forecast, before) == TypedDecision.of(forecast, after)


def test_候補案は名前ごとにまとめ_書いて読める形で_型を判定できないレースは版だけ() -> None:
    forecast = _forecast({3: DANGER, **_place({5: 2.4})})
    made = CandidatePlans().of(forecast, TypedForecast.of(forecast, {}), {})
    assert set(made) == {VERSION_KEY, full_field_type_candidate.NAME, place_only_candidate.NAME} and made[VERSION_KEY] == CANDIDATE_VERSION
    assert json.loads(json.dumps(made, ensure_ascii=False)) == made
    unjudged = {**forecast, "public_rule": {}}
    assert CandidatePlans().of(unjudged, TypedForecast.of(unjudged, {}), {}) == {VERSION_KEY: CANDIDATE_VERSION}


def test_候補案を1つ作れなくても_ほかの候補案は残し_理由を書く(monkeypatch) -> None:
    def broken(self, forecast, current):
        raise ValueError("壊れた")

    monkeypatch.setattr(PlaceOnlyCandidate, "of", broken)
    forecast = _forecast()
    made = CandidatePlans().of(forecast, TypedForecast.of(forecast, {}), {})
    assert made[place_only_candidate.NAME] == {FAILURE_KEY: "ValueError: 壊れた"} and "型が変わる" in made[full_field_type_candidate.NAME]


def test_判断の入力は_そのときの全頭の値と出走できる馬番を残す() -> None:
    forecast = {**_forecast({3: DANGER, **_place({5: 2.4}, {5: 3.2})}), "made_at": "2026-12-19T15:19:40", "inputs": {"単勝オッズの発表": "15:18"}}
    made = DecisionInputs().of(forecast)
    assert made["出走できる馬番"] == [1, 2, 3, 4, 5, 6, 7, 8] and made["時点"] == "当日" and made["予想を作った時刻"] == "2026-12-19T15:19:40"
    assert made["クラス"] == "1勝クラス" and made["入力の時刻"] == {"単勝オッズの発表": "15:18"}
    five = made["馬"][4]
    assert (five["horse_no"], five["win_odds"], five["popularity"], five["probability"], five["corrected"]) == (5, 12.0, 5, 0.35, 0.12)
    assert (five["place_odds_low"], five["place_odds_high"]) == (2.4, 3.2) and made["馬"][2]["danger_score"] == 0.08
    assert json.loads(json.dumps(made, ensure_ascii=False)) == made
