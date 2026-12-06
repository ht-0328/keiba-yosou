"""RaceDescriber（1レースの予想を、発走前の通知と同じ型・印・買い目の文にする）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.race_describer import LATER, RaceDescriber
from 今週の予想.tests.test_forecast_store import sample_forecast
from 今週の予想.tests.typed_sample import typed_forecast

#: 8頭のレース。人気は馬番の順（1番が1番人気）。
EIGHT = {1: 0.22, 2: 0.20, 3: 0.16, 4: 0.12, 5: 0.10, 6: 0.08, 7: 0.07, 8: 0.05}
EIGHT_ODDS = {1: 3.0, 2: 3.5, 3: 5.0, 4: 7.0, 5: 9.0, 6: 12.0, 7: 20.0, 8: 25.0}
#: 見立て（1着の確率, 3着以内の確率）: 順は 5・4・1・7・3・8・6・2。2番人気の 2 は見立てで最下位（消）。
VIEW = {5: (0.25, 0.60), 4: (0.20, 0.50), 1: (0.15, 0.45), 7: (0.12, 0.40), 3: (0.10, 0.35), 8: (0.08, 0.25), 6: (0.06, 0.20), 2: (0.04, 0.15)}


def _forecast(**parts) -> dict:
    made = typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, **parts)
    return {**made, "title": "2025-04-19（土） 東京 1R", "timing_reason": "当日のモデル"}


def test_当日の予想は_通知と同じ型と印と買い目だけを書く() -> None:
    lines = RaceDescriber().lines(_forecast(payout_rate=0.5, top=7, value=1.40))
    assert lines == [
        "### 2025-04-19（土） 東京 1R",
        "時点: 当日（当日のモデル）。",
        "型: 混戦 → 期待値狙い（勝つ確率1位 22%・2番手との差 2ポイント・荒れる見込み 50%）",
        # 印は通知と同じ（◎ は単勝を買う馬、○▲△ は見立ての順、消 は見立ての低い人気馬）。人気・オッズ・見立ての順位・期待値を添える
        "◎  7 馬7  7番人気 20.0倍  見立て 4位  期待値 1.40：単勝 30倍以下の馬の中で期待値がいちばん高い（1.40。単勝を買う馬）",
        "○  5 馬5  5番人気 9.0倍  見立て 1位  期待値 0.90",
        "▲  4 馬4  4番人気 7.0倍  見立て 2位  期待値 0.84",
        "△  1 馬1  1番人気 3.0倍  見立て 3位  期待値 0.66",
        "△  3 馬3  3番人気 5.0倍  見立て 5位  期待値 0.80",
        "注  8 馬8  8番人気 25.0倍  見立て 6位  期待値 1.25：ひもの候補（見立て 6位。買い目には入れない）",
        "注  6 馬6  6番人気 12.0倍  見立て 7位  期待値 0.96：ひもの候補（見立て 7位。買い目には入れない）",
        "消  2 馬2  2番人気 3.5倍  見立て 8位  期待値 0.70：2番人気だが、見立てでは3着以内が 8位",
        "買い目（合計 500円）: 単勝 7 100円 ／ 馬単 1着流し 7 → 1・3・4・5 各 100円（5点 500円。◎ の期待値 1.40）",
    ]


def test_型を判定できない予想は_見立ての印を出し_型と買い目は当日に決めると書く() -> None:
    forecast = {**_forecast(timing="前日"), "public_rule": None}   # 前日の予想には、直した1着の確率が無い
    lines = RaceDescriber().lines(forecast)
    assert lines[2] == LATER
    expected = ["◎  5 馬5  5番人気", "○  4 馬4  4番人気", "▲  1 馬1  1番人気", "△  7 馬7  7番人気", "△  3 馬3  3番人気",
                "注  8 馬8  8番人気", "注  6 馬6  6番人気", "消  2 馬2  2番人気"]
    assert len(lines) == 3 + len(expected) and all(line.startswith(head) for line, head in zip(lines[3:], expected))
    assert lines[3].endswith("：見立て（オッズを見ない予想）の1位") and not any(line.startswith("買い目") for line in lines)


def test_見立ての無い前の版の予想は_前からの印の本命と危険な消だけを書く() -> None:
    forecast = sample_forecast()
    top = forecast["horses"][0]
    forecast["horses"] += [{**top, "mark": "○", "horse_no": 1, "horse_name": "馬B", "popularity": 2.0, "is_danger": False},
                           {**top, "mark": "消", "horse_no": 8, "horse_name": "馬C", "popularity": 1.0, "is_danger": True, "mark_reason": "危険な人気馬"},
                           {**top, "mark": "－", "horse_no": 5, "horse_name": "馬D", "popularity": 9.0},
                           {**top, "mark": "消", "horse_no": 6, "horse_name": "馬E", "popularity": 10.0, "is_danger": False}]
    lines = RaceDescriber().lines(forecast)
    assert lines[2] == LATER
    assert lines[3:] == ["◎  3 馬A  1番人気 3.1倍：単勝の期待値がレース内1位", "○  1 馬B  2番人気 3.1倍", "消  8 馬C  1番人気 3.1倍：危険な人気馬"]


def test_本命の近走の文を最後に書き_近走が無ければ省く() -> None:
    forecast = _forecast(payout_rate=0.5, top=7, value=1.40)
    assert not any("近走" in line for line in RaceDescriber().lines(forecast))
    for horse in forecast["horses"]:
        if horse["horse_no"] == 7:
            horse["story"] = {"lines": ["- 2025-03-01 1勝クラス 1着"]}
    assert RaceDescriber().lines(forecast)[-2:] == ["◎ の近走（古い順）:", "- 2025-03-01 1勝クラス 1着"]
