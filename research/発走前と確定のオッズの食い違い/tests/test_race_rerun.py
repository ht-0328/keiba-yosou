"""RaceRerun（1つのオッズの状態で、対象のレースを予想し直す）と RaceParts のテスト。予想の部品は架空のもの、写しは合成DB。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from 合成DB import synth
from yosou.shared.feature import PredictionTiming
from 今週の予想.tests.test_forecast_store import sample_forecast

from 発走前と確定のオッズの食い違い.analysis.odds_state import OddsState
from 発走前と確定のオッズの食い違い.analysis.race_parts import RaceParts
from 発走前と確定のオッズの食い違い.analysis.race_rerun import RaceRerun

from .samples import notified

RACES = [notified("2024040605010101"), notified("2024040605010102"),
         notified("2024040705010101", "2024-04-07T09:51:00", "2024-04-07T10:00:00")]
#: 架空の予想の部品が「予想できない」と答えるレース。
JUMP = "2024040605010102"


class FakeForecaster:
    """呼ばれた rid と時点を覚えて、架空の予想を返す。``JUMP`` は予想できない。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, PredictionTiming | None]] = []

    def forecast(self, con: Any, race_id: str, timing: PredictionTiming | None = None) -> dict[str, Any]:
        assert con.execute("SELECT 1").fetchone() == (1,), "写しの DB を開いて渡す"
        self.calls.append((race_id, timing))
        if race_id == JUMP:
            raise ValueError("障害レースは予想の対象外です")
        return sample_forecast(race_id)


@pytest.fixture()
def copy(tmp_path: Path) -> Path:
    return synth.build_db(tmp_path / "copy.duckdb", synth.simple_race())


def test_対象のレースを当日の時点で予想して_状態の名前のフォルダに書く(tmp_path: Path, copy: Path) -> None:
    forecaster = FakeForecaster()
    rerun = RaceRerun(OddsState.FINAL, copy, forecaster, tmp_path / "予想")
    assert rerun.run(RACES) == [RACES[0].rid, RACES[2].rid], "予想できないレースは入らない"
    assert forecaster.calls == [(race.rid, PredictionTiming.RACE_DAY) for race in RACES]
    saved = tmp_path / "予想" / "確定" / "2024-04-06" / f"{RACES[0].rid}.json"
    assert rerun.out == tmp_path / "予想" / "確定" and json.loads(saved.read_text(encoding="utf-8"))["rid"] == RACES[0].rid


def test_もう結果のあるレースは飛ばす(tmp_path: Path, copy: Path) -> None:
    RaceRerun(OddsState.NOTIFIED, copy, FakeForecaster(), tmp_path).run(RACES[:1])
    forecaster = FakeForecaster()
    assert RaceRerun(OddsState.NOTIFIED, copy, forecaster, tmp_path).run(RACES) == [RACES[2].rid]
    assert [rid for rid, _ in forecaster.calls] == [JUMP, RACES[2].rid]


def test_レースを順番に配って_重ならないように分ける() -> None:
    first, second = RaceParts.parse("1/2").of(RACES), RaceParts.parse("2/2").of(RACES)
    assert first == [RACES[0], RACES[2]] and second == [RACES[1]]
    assert RaceParts.parse("1/1").of(RACES) == RACES and RaceParts.parse("2/3").label == "2of3"


@pytest.mark.parametrize("text", ["0/2", "3/2", "2", "a/b"])
def test_分け方の書き方が違えば止まる(text: str) -> None:
    with pytest.raises(ValueError, match="分け方"):
        RaceParts.parse(text)
