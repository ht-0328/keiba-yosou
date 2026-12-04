"""JraDayResults（中央のその日の成績）のテスト。予想は一時フォルダ、元DB は合成DB。値は架空。"""

from __future__ import annotations

from pathlib import Path

import pytest

from 今週の予想.forecast_store import ForecastStore
from 今週の予想.tests.test_forecast_store import sample_forecast

from 発走前の通知.jra_day_results import JraDayResults

#: 合成DB で結果と払戻のあるレース（2024-04-06 東京 1R）と、確定前のレース（2025-04-19 東京 1R）。
FINISHED, WAITING = "2024040605010101", "2025041905010101"


def _results(tmp_path: Path, card_db: Path) -> JraDayResults:
    store = ForecastStore(tmp_path / "予想")
    store.save(sample_forecast(FINISHED))
    store.save(sample_forecast(WAITING))
    (tmp_path / "予想" / "2025-04-12").mkdir()                    # 予想の無い開催日のフォルダ
    return JraDayResults(store, card_db, tmp_path / "結果")


def test_予想のある開催日を_期間で早い順に(tmp_path: Path, card_db: Path) -> None:
    results = _results(tmp_path, card_db)
    assert results.days("2024-01-01", "2025-04-19") == ["2024-04-06"]          # 終わりの日は入れない・予想の無い日は入れない
    assert results.days("2024-04-06", "2025-04-20") == ["2024-04-06", "2025-04-19"]


def test_結果の届いた日は表をファイルに書き_合計の文に添付する(tmp_path: Path, card_db: Path) -> None:
    results = _results(tmp_path, card_db)
    assert results.waiting("2024-04-06") == 0
    notice = results.build("2024-04-06")
    path = tmp_path / "結果" / "2024-04-06.md"
    assert notice.attachments == (path,) and "2024-04-06 の合計" in path.read_text(encoding="utf-8")
    lines = notice.text.splitlines()
    assert lines[0] == "**2024-04-06 中央の成績**（結果の届いたレース 1／予想のあるレース 1）"
    assert lines[1].startswith("◎: 1着 ")


def test_結果の届いていないレースは結果待ちに数える(tmp_path: Path, card_db: Path) -> None:
    results = _results(tmp_path, card_db)
    assert results.waiting("2025-04-19") == 1
    assert results.build("2025-04-19").text.splitlines()[0] == "**2025-04-19 中央の成績**（結果の届いたレース 0／予想のあるレース 1・結果待ち 1）"


def test_予想の無い日は_元DBを開かずに知らせる(tmp_path: Path) -> None:
    results = JraDayResults(ForecastStore(tmp_path), tmp_path / "無い.duckdb", tmp_path / "結果")
    assert results.waiting("2025-04-19") == 0
    with pytest.raises(LookupError, match="予想の結果がありません"):
        results.build("2025-04-19")
