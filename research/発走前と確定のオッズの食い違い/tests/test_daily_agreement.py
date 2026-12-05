"""DailyAgreement（開催日ごとの、◎ が同じレースの数）のテスト。値は架空。"""

from __future__ import annotations

from 発走前と確定のオッズの食い違い.analysis.daily_agreement import DailyAgreement
from 発走前と確定のオッズの食い違い.analysis.forecast_view import ForecastView
from 発走前と確定のオッズの食い違い.analysis.race_gap import RaceGap

from .samples import MARKS, forecast, notified

#: ◎ が替わった印。
OTHER_TOP = {**MARKS, 1: "○", 2: "◎"}


def test_開催日ごとに_本命が同じレースの数を並べる() -> None:
    races = [notified("2024040605010101"), notified("2024040605010102"),
             notified("2024040705010101", made_at="2024-04-07T09:51:00", post="2024-04-07T10:00:00")]
    same = RaceGap.of(ForecastView(forecast()), ForecastView(forecast()))
    changed = RaceGap.of(ForecastView(forecast()), ForecastView(forecast(marks=OTHER_TOP)))
    rows = DailyAgreement().rows(races, {"再現": [same, same, same], "確定": [same, changed, changed]})
    assert rows == [{"開催日": "2024-04-06", "レース": 2, "再現": "2/2", "確定": "1/2"},
                    {"開催日": "2024-04-07", "レース": 1, "再現": "1/1", "確定": "0/1"}]


def test_レースが無ければ行も無い() -> None:
    assert DailyAgreement().rows([], {"再現": []}) == []
