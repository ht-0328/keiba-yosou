"""StateForecasts・PeriodOutcome・TopMarkRecord・BetsRecord・ComparisonReport のテスト。予想は一時フォルダ、着順と払戻は合成DB。値は架空。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from 合成DB import synth

from 発走前と確定のオッズの食い違い.analysis.bets_record import BetsRecord
from 発走前と確定のオッズの食い違い.analysis.comparison_report import ComparisonReport
from 発走前と確定のオッズの食い違い.analysis.notified_races import NotifiedRaces
from 発走前と確定のオッズの食い違い.analysis.period_outcome import PeriodOutcome
from 発走前と確定のオッズの食い違い.analysis.state_forecasts import RECORDED, StateForecasts
from 発走前と確定のオッズの食い違い.analysis.top_mark_record import TopMarkRecord

from .samples import FINISHED, MARKS, forecast

#: 合成DB の 2024-04-06 東京 2R（馬番1 が1着）と、予想し直せなかったことにするレース（3R。合成DB には無い）。
SECOND, THIRD = "2024040605010102", "2024040605010103"
#: 馬番4（合成DB の 1R の1着。単勝 1,500円・複勝 400円）を ◎ にした印。
WINNER_TOP = {**MARKS, 1: "△", 4: "◎"}


@pytest.fixture
def synth_db(tmp_path: Path) -> Path:
    """東京 芝1600 良 の4レースなどが入った合成DB のパス（``tools/conftest.py`` の同じ名前のものと同じ中身）。"""
    return synth.sample_db(tmp_path / "synth.duckdb")


def _save(folder: Path, saved: dict) -> None:
    path = folder / saved["header"]["日付"] / f"{saved['rid']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")


def _folders(tmp_path: Path) -> tuple[NotifiedRaces, Path]:
    """通知の記録（3レース）と、状態ごとの予想（通知のときは3レース、確定は2レース。1R は確定で ◎ が替わる）。"""
    recorded, root = tmp_path / "記録", tmp_path / "予想"
    for rid in (FINISHED, SECOND, THIRD):
        _save(recorded, forecast(rid))
        _save(root / "通知のとき", forecast(rid))
    _save(root / "確定", forecast(FINISHED, marks=WINNER_TOP, scale=1.1))
    _save(root / "確定", forecast(SECOND, scale=1.1))
    return NotifiedRaces(recorded), root


def test_どの状態の予想もそろったレースだけを比べる(tmp_path: Path) -> None:
    notified, root = _folders(tmp_path)
    forecasts = StateForecasts.read(notified, root)
    assert [race.rid for race in forecasts.races] == [FINISHED, SECOND]
    assert list(forecasts.by_state) == [RECORDED, "通知のとき", "確定"], "予想し直していない状態（券種なし）は入れない"
    assert forecasts.missing == {"通知のとき": 0, "確定": 1}
    assert forecasts.of("通知のとき・券種なし") == []


def test_本命の着順と_単勝と複勝の回収率を数える(tmp_path: Path, synth_db: Path) -> None:
    notified, root = _folders(tmp_path)
    forecasts = StateForecasts.read(notified, root)
    record = TopMarkRecord(PeriodOutcome.read({race.day for race in forecasts.races}, synth_db))
    at_notice, final = record.row("通知のとき", forecasts.of("通知のとき")), record.row("確定", forecasts.of("確定"))
    # 1R は馬番1 が 4着・馬番4 が 1着、2R は馬番1 が 1着（単勝 200円・複勝 110円）
    assert (at_notice["レース"], at_notice["1着"], at_notice["着外"]) == (2, 1, 1)
    assert at_notice["◎ の単勝の回収率"] == "100.0%" and at_notice["◎ の複勝の回収率"] == "55.0%"
    assert at_notice["単勝の 90% の幅"] == "100.0%〜100.0%" and at_notice["複勝の 90% の幅"] == "55.0%〜55.0%", "開催日が1日なら、幅は回収率と同じ"
    assert record.row("空", [])["単勝の 90% の幅"] == "-"
    # 確定は 1R の ◎ が1着の馬に替わる: 単勝は 100% → 850%、複勝は 55% → 255%
    gap = record.difference_row("通知のとき → 確定", forecasts.of("通知のとき"), forecasts.of("確定"))
    assert (gap["レース"], gap["単勝の回収率の差（ポイント）"], gap["単勝の差の 90% の幅"]) == (2, "+750.0", "+750.0〜+750.0")
    assert gap["複勝の回収率の差（ポイント）"] == "+200.0"
    assert record.difference_row("空", [], [])["単勝の回収率の差（ポイント）"] == "-"
    assert (final["1着"], final["着外"]) == (2, 0) and final["◎ の単勝の回収率"] == "850.0%"


def test_買い方ごとの行は_その日の結果と同じ買い方で作る(tmp_path: Path, synth_db: Path) -> None:
    notified, root = _folders(tmp_path)
    forecasts = StateForecasts.read(notified, root)
    record = BetsRecord(PeriodOutcome.read({race.day for race in forecasts.races}, synth_db))
    rows = record.rows("確定", forecasts.of("確定"))
    assert rows[0]["状態"] == "確定" and "印の買い目（AI だけ）" in [row["買い方"] for row in rows]
    assert record.rows("確定", []) == []


def test_文書は_対象と違いと成績を順に並べる(tmp_path: Path, synth_db: Path) -> None:
    notified, root = _folders(tmp_path)
    forecasts = StateForecasts.read(notified, root)
    text = ComparisonReport(PeriodOutcome.read({race.day for race in forecasts.races}, synth_db)).markdown(forecasts)
    titles = [line for line in text.splitlines() if line.startswith("#")]
    assert titles == ["# 発走前と確定のオッズの食い違い: 比べた結果", "## 予想の違い（同じレースの2つの状態）",
                      "## ◎ と期待度の替わり方（同じレースの2つの状態）", "## 開催日ごとの、◎ が同じレースの数", "## 予想の様子（状態ごと）",
                      "## ◎ の成績（状態ごと）", "## ◎ の回収率の差（同じレースの2つの状態）",
                      "## ◎ が替わったレースだけの ◎ の成績（通知のとき と 確定）", "## 買い方ごとの成績（状態ごと）"]
    day_row = next(line for line in text.splitlines() if line.startswith("| 2024-04-06"))
    assert [cell.strip() for cell in day_row.strip("|").split("|")] == ["2024-04-06", "2", "2/2", "1/2"], "再現は 2/2、確定では 1R の ◎ が替わる"
    assert "2 レース。開催日 2024-04-06〜2024-04-06（1 日）" in text and "確定 1" in text
    assert "通知の記録 → 通知のとき" in text and "通知のとき → 確定" in text and "券種なし →" not in text
