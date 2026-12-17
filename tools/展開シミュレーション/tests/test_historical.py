"""同じ年・時点の学習外予測だけを使い、当該レースの結果を入力にしない。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from 合成DB import synth
from 展開シミュレーション import historical
from yosou.race_development.feature import GroupForecast
from yosou.race_development.repository import OutOfSampleRepository
from yosou.shared.dataset import HORSE_ID, RACE_ID
from yosou.shared.feature import PredictionTiming


RACE_ID_VALUE = "2025120106010111"


@pytest.fixture
def historical_case(tmp_path, monkeypatch):
    race = synth.race("20251201", "11", venue="06", track="17", distance="2500", name="架空記念", field_size="02")
    runners = [synth.runner(race, number, number, number, name=f"架空{number}") for number in (1, 2)]
    runners.append(synth.runner(race, 3, 3, 0, abnormal="1"))  # 取消馬は保存した予測に入っていない。
    sample = synth.Sample(ra=[race], se=runners)
    db_path = synth.build_db(tmp_path / "races.duckdb", sample)
    monkeypatch.setenv("YOSOU_DB", str(db_path))
    root = tmp_path / "out_of_sample"
    monkeypatch.setattr(historical, "DEFAULT_OOS_ROOT", root)
    ids = {RACE_ID: [RACE_ID_VALUE] * 2, HORSE_ID: [row["血統登録番号"] for row in runners[:2]]}
    groups = {
        "early": GroupForecast(pd.DataFrame({
            **ids, "p_leader": [0.3, 0.7], "p_front": [0.5, 0.8], "p_middle": [0.3, 0.1], "p_back": [0.2, 0.1],
        }), pd.DataFrame({RACE_ID: [RACE_ID_VALUE], "p_slow": [0.2], "p_even": [0.5], "p_high": [0.3]})),
        "late": GroupForecast(pd.DataFrame({**ids, "corner4_pred": [0.8, 0.2], "closing_pred": [0.1, 0.5]}),
                              pd.DataFrame(columns=[RACE_ID])),
        "finish": GroupForecast(pd.DataFrame({**ids, "p_win": [0.2, 0.8]}), pd.DataFrame(columns=[RACE_ID])),
    }
    repository = OutOfSampleRepository(root)
    for name, group in groups.items():
        repository.save(name, PredictionTiming.DAY_BEFORE, 2025, "synthetic", group)
    return sample, groups, repository


def test_同じ時点の年別予測を馬IDで結び_JSONにする(historical_case):
    payload = historical.load_historical_race(RACE_ID_VALUE)
    assert payload["historical"] is True and payload["provisional"] is False
    assert payload["timing"] == "day_before" and payload["date"] == "2025-12-01"
    assert payload["venue"] == "中山" and payload["race_no"] == 11 and payload["title"] == "架空記念"
    assert payload["surface"] == "芝" and payload["course"] == "芝・右" and payload["distance"] == 2500
    assert payload["pace"] == pytest.approx([0.2, 0.5, 0.3])
    assert [(horse["no"], horse["name"], horse["win"]) for horse in payload["horses"]] == [(1, "架空1", 0.2), (2, "架空2", 0.8)]
    assert "確定オッズ" in payload["historical_note"]
    assert not {"going", "first3f_seconds", "last3f_seconds"} & payload.keys()
    json.dumps(payload, ensure_ascii=False, allow_nan=False)


def test_当該レースの着順とタイムを書き換えても同じ予測になる(historical_case, tmp_path, monkeypatch):
    sample, _, _ = historical_case
    before = historical.load_historical_race(RACE_ID_VALUE)
    for runner in sample.se:
        runner.update({"確定着順": "09", "走破タイム": "2599", "後3ハロンタイム": "999", "4コーナーでの順位": "09"})
    sample.ra[0].update({"前3ハロン": "999", "後3ハロン": "999", "芝馬場状態コード": "4"})
    changed = synth.build_db(tmp_path / "changed.duckdb", sample)
    monkeypatch.setenv("YOSOU_DB", str(changed))
    assert historical.load_historical_race(RACE_ID_VALUE) == before


def test_木曜の組が欠けても前日の予測では代用しない(historical_case):
    _, groups, repository = historical_case
    for name in ("early", "late"):
        repository.save(name, PredictionTiming.THURSDAY, 2025, "synthetic", groups[name])
    with pytest.raises(FileNotFoundError, match="木曜.*finish"):
        historical.load_historical_race(RACE_ID_VALUE, "thursday")


def test_組ごとに出走馬が違う予測を混ぜない(historical_case):
    _, groups, repository = historical_case
    late = groups["late"]
    repository.save("late", PredictionTiming.DAY_BEFORE, 2025, "synthetic", GroupForecast(late.horses.iloc[:1], late.races))
    with pytest.raises(ValueError, match="出走馬が一致"):
        historical.load_historical_race(RACE_ID_VALUE)
