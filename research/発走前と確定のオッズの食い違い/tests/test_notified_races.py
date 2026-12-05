"""NotifiedRaces（通知の記録から、発走の直前に作られた当日の予想を集める）のテスト。値は架空。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from 発走前と確定のオッズの食い違い.analysis.notified_races import NotifiedRaces

from .samples import forecast


def _save(folder: Path, saved: dict) -> None:
    path = folder / saved["header"]["日付"] / f"{saved['rid']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")


def test_発走の直前に作られた当日の予想だけを集める(tmp_path: Path) -> None:
    _save(tmp_path, forecast("2024040605010101", made_at="2024-04-06T09:51:00", post="10:00"))     # 9分前 → 入る
    _save(tmp_path, forecast("2024040605010102", made_at="2024-04-06T08:40:00", post="10:30"))     # 朝に作ったまま → 入らない
    _save(tmp_path, forecast("2024040605010103", made_at="2024-04-06T11:20:00", post="11:00"))     # 発走のあとに作り直した → 入らない
    _save(tmp_path, forecast("2024040605010104", made_at="2024-04-06T11:21:00", post="11:30", timing="前日"))   # 当日の時点でない → 入らない
    (tmp_path / "2024-04-06" / "plan.json").write_text("{}", encoding="utf-8")                      # 予想でないファイルは読まない
    races = NotifiedRaces(tmp_path).read()
    assert [race.rid for race in races] == ["2024040605010101"]
    assert races[0].day == date(2024, 4, 6) and races[0].cutoff == "04060951"
    assert NotifiedRaces(tmp_path).forecast(races[0])["rid"] == "2024040605010101"


def test_記録の無い置き場所は空(tmp_path: Path) -> None:
    assert NotifiedRaces(tmp_path / "無い").read() == []
