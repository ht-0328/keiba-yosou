"""RaceDescriber（1レースの予想を、発走前の通知と同じ型・印・買い目の文にする）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.race_describer import LATER, RaceDescriber
from 今週の予想.tests.test_forecast_store import sample_forecast
from 今週の予想.tests.typed_sample import typed_forecast

#: 8頭のレース。人気は馬番の順（1番が1番人気）。
EIGHT = {1: 0.22, 2: 0.20, 3: 0.16, 4: 0.12, 5: 0.10, 6: 0.08, 7: 0.07, 8: 0.05}
EIGHT_ODDS = {1: 3.0, 2: 3.5, 3: 5.0, 4: 7.0, 5: 9.0, 6: 12.0, 7: 20.0, 8: 25.0}
#: 見立て（1着の確率, 3着以内の確率）: 順は 5・4・1・7・3・8・6・2。2番人気の 2 は見立てで最下位（重い印にしない）。
VIEW = {5: (0.25, 0.60), 4: (0.20, 0.50), 1: (0.15, 0.45), 7: (0.12, 0.40), 3: (0.10, 0.35), 8: (0.08, 0.25), 6: (0.06, 0.20), 2: (0.04, 0.15)}


def _forecast(**parts) -> dict:
    made = typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, **parts)
    return {**made, "title": "2025-04-19（土） 東京 1R", "timing_reason": "当日のモデル"}


def test_当日の予想は_通知と同じ型と印と買い目だけを書く() -> None:
    lines = RaceDescriber().lines(_forecast())
    assert lines == [
        "### 2025-04-19（土） 東京 1R",
        "時点: 当日（当日のモデル）。",
        "型: 期待値狙い（1・2番人気に 消 か 注 の馬がいる・3連複の荒れ具合の予測が無い）",
        # 印は通知と同じ（◎ は期待値1位の馬、○▲△ は見立ての順、☆ は大穴、注 はひも）。人気・オッズ・見立ての順位・期待値を添える
        "◎  7 馬7  7番人気 20.0倍  見立て 4位  期待値 1.40：単勝 30倍以下の馬の中で期待値がいちばん高い（1.40。◎ の買い目を買う）",
        "○  5 馬5  5番人気 9.0倍  見立て 1位  期待値 0.90",
        "▲  4 馬4  4番人気 7.0倍  見立て 2位  期待値 0.84",
        "△  1 馬1  1番人気 3.0倍  見立て 3位  期待値 0.66",
        "△  3 馬3  3番人気 5.0倍  見立て 5位  期待値 0.80",
        "☆  8 馬8  8番人気 25.0倍  見立て 6位  期待値 1.25：単勝 25.0倍（8番人気）で期待値 1.25（単勝 20倍以上で期待値 1.10 以上の馬の中でいちばん高い）",
        "注  2 馬2  2番人気 3.5倍  見立て 8位  期待値 0.70：2番人気だが、見立てでは3着以内が 8位なので、相手の重い印にしない（ひもに残す）",
        "注  6 馬6  6番人気 12.0倍  見立て 7位  期待値 0.96：ひもの候補（見立て 7位。◎ の3連単の3着に入れる）",
        "買い目（合計 7,700円）: 単勝 7 1,000円 ／ 複勝 7 1,000円 ／ 馬単 1着流し 7 → 1・3・4・5 各 500円 ／ "
        "3連単 フォーメーション 1着 7 → 2着 1・3・4・5 → 3着 1・2・3・4・5・6 各 100円（26点 6,000円。◎ の期待値 1.40） ／ "
        "単勝 8 300円 ／ 複勝 8 500円 ／ 3連複 軸1頭流し 軸 8 − 相手 4・5・7 各 300円（5点 1,700円。☆ の期待値 1.25）",
    ]


def test_消の馬は理由を添えて出し_見送った買い目は買い目のあとに知らせる() -> None:
    flagged = {1: {"danger_score": 0.15, "danger_line": 0.12, "out_probability": 0.45, "market_out": 0.30, "win_probability": 0.20, "market_win": 0.30}}
    lines = RaceDescriber().lines(_forecast(extras=flagged, styles={7: "差し", 1: "逃げ", 2: "差し", 3: "追込"}))
    assert ("消  1 馬1  1番人気 3.0倍  見立て 3位  期待値 0.66：危険な人気馬（1番人気）。人気馬の予想で4着以下になる確率が 45.0% と、"
            "市場の見立て 30.0% より 15.0ポイント高く、人気帯の線（12.0ポイント）以上") in lines
    assert lines[-2].startswith("買い目（合計 1,700円）: 単勝 8 300円")
    assert lines[-1] == "※ ◎ の買い目は見送り（逃げ・先行が 1頭（頭数の 12%）と少なく、ペースが遅くなりそうで、◎ が差し）"


def test_型を判定できない予想は_見立ての印を出し_型と買い目は当日に決めると書く() -> None:
    forecast = {**_forecast(timing="前日"), "public_rule": None}   # 前日の予想には、直した1着の確率が無い
    lines = RaceDescriber().lines(forecast)
    assert lines[2] == LATER
    expected = ["◎  5 馬5  5番人気", "○  4 馬4  4番人気", "▲  1 馬1  1番人気", "△  7 馬7  7番人気", "△  3 馬3  3番人気",
                "注  2 馬2  2番人気", "注  8 馬8  8番人気"]
    assert len(lines) == 3 + len(expected) and all(line.startswith(head) for line, head in zip(lines[3:], expected))
    assert lines[3].endswith("：見立て（オッズを見ない予想）の1位") and not any(line.startswith("買い目") for line in lines)
    assert lines[8].endswith("：2番人気だが、見立てでは3着以内が 8位なので、相手の重い印にしない（ひもに残す）")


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
    forecast = _forecast()
    assert not any("近走" in line for line in RaceDescriber().lines(forecast))
    for horse in forecast["horses"]:
        if horse["horse_no"] == 7:
            horse["story"] = {"lines": ["- 2025-03-01 1勝クラス 1着"]}
    assert RaceDescriber().lines(forecast)[-2:] == ["◎ の近走（古い順）:", "- 2025-03-01 1勝クラス 1着"]
