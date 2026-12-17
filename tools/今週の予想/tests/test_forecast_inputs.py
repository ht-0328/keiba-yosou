"""ForecastInputs（予想の結果に残す入力の時刻）と ReplayTime（予想の再現の基準時刻）のテスト。合成DB。値は架空。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from 共通 import db, keys
from 共通.as_of_view import BASIS, AsOfView
from 合成DB import synth

from 今週の予想.forecast_inputs import LIVE_BASIS, ForecastInputs
from 今週の予想.replay_time import ReplayTime

_WIN = "o1__単勝オッズ"
_ODDS_NAME, _WEIGHT_NAME, _GOING_NAME, _SCRATCH_NAME = "単勝・複勝・枠連のオッズ", "馬体重", "天候・馬場状態", "出走取消・競走除外"


def _sample() -> synth.Sample:
    """2024-04-06 の 15:00 発走の1レース。12:00 と 14:55 の締め切り前の単勝、15:05 の確定の単勝、14:00 の馬体重、
    9:00 と 14:40 の馬場、14:50 の 5番の出走取消。"""
    sample = synth.simple_race("20240406", "02", 発走時刻="1500")
    race_row = sample.ra[0]
    weight, weights = synth.weight_report(race_row, {1: ("480", "+", "002")}, announced="04061400")
    sample.weight.append(weight)
    sample.weights += weights
    sample.going += [synth.going_report(race_row, announced="04060900", turf="1", dirt="1"),
                     synth.going_report(race_row, announced="04061440", turf="3", dirt="3", change="3")]
    sample.scratches.append(synth.scratch_report(race_row, 5, announced="04061450"))
    sample.odds += [
        ("o1", synth.odds_header(race_row, "o1", stage="1", announced="04061200")),
        ("o1", synth.odds_header(race_row, "o1", stage="1", announced="04061455")),
        ("o1", synth.odds_header(race_row, "o1", stage="4", announced="04061505")),
        (_WIN, synth.odds_row(race_row, _WIN, "01", 25, announced="04061200")),
        (_WIN, synth.odds_row(race_row, _WIN, "01", 31, announced="04061455")),
        (_WIN, synth.odds_row(race_row, _WIN, "01", 21, announced="04061505")),
    ]
    return sample


@pytest.fixture(scope="module")
def timed_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    sample = _sample()
    path = synth.build_db(tmp_path_factory.mktemp("inputs") / "base.duckdb", sample)
    return path, "".join(sample.ra[0][name] for name in keys.RACE_KEY)


def test_ふだんの予想は_締め切り前のいちばん新しい発表時刻を残す(timed_db) -> None:
    path, race_id = timed_db
    with db.open_db(path) as con:
        inputs = ForecastInputs().of(con, race_id)
    assert inputs["基準時刻"] is None
    assert inputs["時刻の決め方"] == LIVE_BASIS
    times = inputs["発表時刻"]
    # 確定の断面（15:05）は締め切り前の断面でないので数えない。
    assert times[_ODDS_NAME] == "04-06 14:55"
    assert times[_WEIGHT_NAME] == "04-06 14:00"
    assert times[_GOING_NAME] == "04-06 14:40"
    assert times[_SCRATCH_NAME] == "04-06 14:50"
    # 断面の無い券種は None（欠けを隠さない）。
    assert times["3連単のオッズ"] is None


def test_基準時刻を入れた接続では_その時刻までの発表時刻だけを残す(timed_db) -> None:
    path, race_id = timed_db
    with db.open_db(path) as con:
        AsOfView(con, datetime(2024, 4, 6, 14, 30)).install()
        inputs = ForecastInputs().of(con, race_id)
    assert inputs["基準時刻"] == "2024-04-06T14:30"
    assert inputs["時刻の決め方"] == BASIS
    times = inputs["発表時刻"]
    assert times[_ODDS_NAME] == "04-06 12:00"
    assert times[_WEIGHT_NAME] == "04-06 14:00"
    assert times[_GOING_NAME] == "04-06 09:00"
    assert times[_SCRATCH_NAME] is None


def test_基準時刻は_発走の何分前かから決まる(timed_db) -> None:
    path, race_id = timed_db
    assert ReplayTime(path).of(race_id, None, timedelta(minutes=10)) == datetime(2024, 4, 6, 14, 50)
    assert ReplayTime(path).of(race_id, datetime(2024, 4, 6, 13, 0), None) == datetime(2024, 4, 6, 13, 0)


@pytest.mark.parametrize(("as_of", "before"), [
    (None, None),                                              # どちらも無い
    (datetime(2024, 4, 6, 13, 0), timedelta(minutes=10)),      # 両方ある
    (datetime(2024, 4, 6, 15, 0), None),                       # 発走と同じ時刻
    (datetime(2024, 4, 6, 16, 0), None),                       # 発走より後
    (None, timedelta(minutes=0)),                              # 発走の0分前
])
def test_基準時刻が決まらない_発走より前でない_ときは止める(timed_db, as_of, before) -> None:
    path, race_id = timed_db
    with pytest.raises(ValueError):
        ReplayTime(path).of(race_id, as_of, before)


def test_発走時刻の分からないレースは止める(timed_db) -> None:
    path, _ = timed_db
    with pytest.raises(ValueError, match="発走時刻が分かりません"):
        ReplayTime(path).of("2024040605010109", None, timedelta(minutes=10))
