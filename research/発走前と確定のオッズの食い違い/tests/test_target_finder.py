"""TargetFinder（比べる対象のレースを決める）と TargetRaces（一覧を書く・読む）のテスト。記録は一時フォルダ、元DB は合成DB。値は架空。"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from 合成DB import synth

from 発走前と確定のオッズの食い違い.analysis.notified_races import NotifiedRaces
from 発走前と確定のオッズの食い違い.analysis.odds_state_editor import ODDS_PARENTS
from 発走前と確定のオッズの食い違い.analysis.target_finder import TargetFinder
from 発走前と確定のオッズの食い違い.analysis.target_races import TargetRaces

from .samples import forecast, notified

WIN_ODDS = "o1__単勝オッズ"
#: 締め切り前の断面の発表月日時分 → 単勝オッズに掛ける倍率（記録の単勝オッズは倍率 1.0。通知が予想を作ったのは 04060951）。
SNAPSHOTS: dict[str, float] = {"04060930": 1.5, "04060940": 1.0, "04060948": 1.0, "04060950": 2.0, "04060955": 1.0}


def _folders(tmp_path: Path, *, final_for_second: bool = False) -> tuple[Path, NotifiedRaces, str, str]:
    """2レースの合成DB（1つめは確定のオッズが全部の券種にある。2つめは渡したときだけ）と、どちらも通知の記録のある置き場所。"""
    sample = synth.simple_race("20240406", "01").extend(synth.simple_race("20240406", "02"))
    rids = ["".join(race_row[name] for name in synth.KEY_COLUMNS) for race_row in sample.ra]
    for race_row, has_final in zip(sample.ra, (True, final_for_second)):
        stages = [("1", announced) for announced in SNAPSHOTS] + ([("5", "00000000")] if has_final else [])
        sample.odds += [(parent, synth.odds_header(race_row, parent, stage=stage, announced=announced)) for parent in ODDS_PARENTS for stage, announced in stages]
        sample.odds += [(WIN_ODDS, synth.odds_row(race_row, WIN_ODDS, f"{number:02d}", round(20 * number * scale), seq=number, announced=announced))
                        for announced, scale in SNAPSHOTS.items() for number in range(1, 7)]
    recorded = tmp_path / "記録"
    for rid in rids:
        saved = forecast(rid)
        path = recorded / saved["header"]["日付"] / f"{rid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    return synth.build_db(tmp_path / "db.duckdb", sample), NotifiedRaces(recorded), rids[0], rids[1]


def test_確定のオッズが全部の券種にあるレースだけを対象にする(tmp_path: Path) -> None:
    path, recorded, first, _ = _folders(tmp_path)
    with duckdb.connect(str(path), read_only=True) as con:
        assert [race.rid for race in TargetFinder(con, recorded).find()] == [first]


def test_通知が見た断面は_記録と同じ単勝オッズの断面のうち_作った時刻までのいちばん新しいもの(tmp_path: Path) -> None:
    path, recorded, _, _ = _folders(tmp_path, final_for_second=True)
    with duckdb.connect(str(path), read_only=True) as con:
        races = TargetFinder(con, recorded).find()
    assert [race.seen for race in races] == ["04060948", "04060948"]      # 04060950 は値が違う・04060955 は作った時刻より後


def test_同じ単勝オッズの断面が無ければ_通知が見た断面は分からないまま(tmp_path: Path) -> None:
    path, recorded, first, _ = _folders(tmp_path)
    saved = forecast(first, scale=3.0)
    (tmp_path / "記録" / saved["header"]["日付"] / f"{first}.json").write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    with duckdb.connect(str(path), read_only=True) as con:
        assert [race.seen for race in TargetFinder(con, recorded).find()] == [None]


def test_対象のレースの一覧は_書いたとおりに読める(tmp_path: Path) -> None:
    races = [notified("2024040605010101"), notified("2024040605010102", "2024-04-06T10:21:00", "2024-04-06T10:30:00")]
    store = TargetRaces(tmp_path / "対象のレース.json")
    with pytest.raises(FileNotFoundError, match="targets.py"):
        store.load()
    store.save(races)
    assert store.load() == races
