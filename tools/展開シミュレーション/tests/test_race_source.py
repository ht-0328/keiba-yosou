"""既存予測からの変換と、発走前に限った読み出し。値は全て架空。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from 共通 import keys
from 合成DB import synth
from 展開シミュレーション import race_source
from yosou.race_development.workflow import DevelopmentForecast
from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow.timing_choice import TimingChoice


def forecast(timing: PredictionTiming = PredictionTiming.THURSDAY, race_id: str = "2099010105010101") -> DevelopmentForecast:
    horses = pd.DataFrame({
        "馬番": [3, None, 1], "馬名": ["架空C", "架空B", "架空A"],
        "先頭の確率": [0.2, 0.5, 0.3], "先団の確率": [0.4, 0.7, 0.4],
        "中団の確率": [0.4, 0.2, 0.4], "後方の確率": [0.2, 0.1, 0.2],
        "4コーナーの位置の予測": [0.8, 0.1, 0.4], "上がりの速さの予測": [0.3, 0.7, 0.1],
        "1着の確率": [0.2, 0.5, 0.3],
        "確定着順": [1, 3, 2],  # 入っていても変換では読まない。
    })
    race = pd.DataFrame({"スローの確率": [0.2], "平均の確率": [0.5], "ハイの確率": [0.3],
                         "前半タイム（秒）": [35.2], "後半タイム（秒）": [34.8]})
    return DevelopmentForecast(race_id, timing, horses, race, pd.DataFrame())


def header(**overrides) -> dict:
    return {"日付": "2099-01-01", "競馬場": "東京", "R": 1, "レース名": "架空競走", "クラス": "未勝利",
            "コース": "芝・左", "距離": 1600, "状態": "出馬表", "発走": "12:00", **overrides}


def test_予測をJSONへ直し_既知番号を避けて仮番号を付ける():
    payload = race_source.forecast_to_race(header(), forecast())
    assert [(horse["no"], horse["name"]) for horse in payload["horses"]] == [(1, "架空A"), (2, "架空B"), (3, "架空C")]
    assert payload["provisional"] is True
    assert payload["pace"] == pytest.approx([0.2, 0.5, 0.3])
    assert payload["first3f_seconds"] == 35.2
    assert payload["surface"] == "芝" and payload["distance"] == 1600
    assert sum(horse["win"] for horse in payload["horses"]) == pytest.approx(1)
    assert "確定着順" not in json.dumps(payload, ensure_ascii=False, allow_nan=False)


def test_全馬未定の仮番号は勝率順ではなく名前順にする():
    prediction = forecast()
    prediction.horses["馬番"] = "00"
    payload = race_source.forecast_to_race(header(), prediction)
    assert [(horse["no"], horse["name"]) for horse in payload["horses"]] == [(1, "架空A"), (2, "架空B"), (3, "架空C")]


def test_番号決定後は仮番号の印を付けず_回帰の表示範囲をそろえる():
    prediction = forecast()
    prediction.horses["馬番"] = [3, 2, 1]
    prediction.horses.loc[0, "4コーナーの位置の予測"] = 1.02
    prediction.horses.loc[0, "上がりの速さの予測"] = -0.01
    payload = race_source.forecast_to_race(header(**{"コース": "ダート・左"}), prediction)
    assert payload["provisional"] is False and payload["surface"] == "ダート"
    assert payload["horses"][2]["corner4"] == 1 and payload["horses"][2]["closing"] == 0


@pytest.mark.parametrize("column,value", [("先頭の確率", float("nan")), ("後方の確率", -0.1), ("上がりの速さの予測", None)])
def test_欠けた予測を架空の値で埋めない(column, value):
    prediction = forecast()
    prediction.horses.loc[0, column] = value
    with pytest.raises(ValueError):
        race_source.forecast_to_race(header(), prediction)


def test_重複した馬番を受け付けない():
    prediction = forecast()
    prediction.horses["馬番"] = [1, 1, 3]
    with pytest.raises(ValueError, match="重複"):
        race_source.forecast_to_race(header(), prediction)


@pytest.mark.parametrize("overrides", [{"状態": "成績（確定）"}, {"日付": "2000-01-01"}])
def test_結果が入ったレースと過去日を受け付けない(overrides):
    with pytest.raises(ValueError, match="過去・発走済み"):
        race_source._require_before_start(header(**overrides))


def make_card(tmp_path: Path) -> tuple[Path, str]:
    sample = synth.card_race("20990101", "01", stage="2", name="架空競走")
    race_id = "".join(sample.ra[0][column] for column in keys.RACE_KEY)
    return synth.build_db(tmp_path / "source.duckdb", sample), race_id


def test_発走前の合成DBから選んだ時点を使い_予測記録は一時保存(monkeypatch, tmp_path: Path):
    source_db, race_id = make_card(tmp_path)
    calls = []

    class Workflow:
        def __init__(self, models, archive, db_path):
            self.archive = archive
            assert db_path == source_db and models == tmp_path / "models"

        def run(self, rid, timing):
            assert self.archive.exists()
            (self.archive / "prediction.txt").write_text("架空", encoding="utf-8")
            calls.append((rid, timing, self.archive))
            return forecast(timing, rid)

    monkeypatch.setattr(race_source, "DevelopmentPredictionWorkflow", Workflow)
    payload = race_source.load_race(race_id, db_path=source_db, models_root=tmp_path / "models")
    assert payload["race_id"] == race_id and payload["timing"] == "thursday"
    assert calls[0][1] is PredictionTiming.THURSDAY
    assert not calls[0][2].exists()


def test_自動選択だけはモデルのある古い時点に戻れる(monkeypatch, tmp_path: Path):
    source_db, race_id = make_card(tmp_path)
    calls = []

    class Workflow:
        def __init__(self, *args):
            pass

        def run(self, rid, timing):
            calls.append(timing)
            if timing is PredictionTiming.RACE_DAY:
                raise FileNotFoundError("合成モデルなし")
            return forecast(timing, rid)

    monkeypatch.setattr(race_source, "DevelopmentPredictionWorkflow", Workflow)
    monkeypatch.setattr(race_source.TimingChooser, "choose", lambda *args: TimingChoice(PredictionTiming.RACE_DAY, "架空の材料は発表済み"))
    payload = race_source.load_race(race_id, db_path=source_db)
    assert calls == [PredictionTiming.RACE_DAY, PredictionTiming.DAY_BEFORE]
    assert payload["timing"] == "day_before" and "前日を使用" in payload["timing_note"]
    calls.clear()
    with pytest.raises(FileNotFoundError):
        race_source.load_race(race_id, "当日", db_path=source_db)
    assert calls == [PredictionTiming.RACE_DAY]


def test_未発表の材料を使う時点は明示されても受け付けない(tmp_path: Path):
    source_db, race_id = make_card(tmp_path)
    with pytest.raises(ValueError, match="当日の材料がまだ"):
        race_source.load_race(race_id, "当日", db_path=source_db)
