"""LocalDayResults（地方のその日の成績）のテスト。買い目は一時フォルダ、払戻は一時の DuckDB。値は架空。"""

from __future__ import annotations

from pathlib import Path

import pytest

from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_bets import LateBets
from 地方の直前の買い目.testing.late_record_samples import SINGLE, local_db, saved_bets

from 発走前の通知.local_day_results import LocalDayResults

#: 今の決まりで買い目を出した最初の開催日より前の日のレース。
OLD = "2026113044120101"


def _results(tmp_path: Path) -> LocalDayResults:
    folder = saved_bets(tmp_path / "買い目")
    LateBetFile().write(folder / "2026-11-30" / f"{OLD}.直前.json", LateBets((SINGLE,)))
    (folder / "2026-12-04").mkdir()                              # 直前の買い目のファイルの無い開催日
    return LocalDayResults(folder, local_db(tmp_path / "nv.duckdb"), tmp_path / "結果" / "results.md", first_day="2026-12-01")


def test_買い目のファイルのある開催日を_最初の開催日から(tmp_path: Path) -> None:
    results = _results(tmp_path)
    assert results.days("2026-11-25", "2026-12-05") == ["2026-12-02", "2026-12-03"]   # 11/30 は選び方が違うので出さない
    assert results.days("2026-11-25", "2026-12-03") == ["2026-12-02"]                 # 終わりの日は入れない


def test_その日と通算の成績を文にし_通算の表を書いて添付する(tmp_path: Path) -> None:
    results = _results(tmp_path)
    assert results.waiting("2026-12-02") == 0 and results.waiting("2026-12-03") == 1
    notice = results.build("2026-12-03")
    out = tmp_path / "結果" / "results.md"
    assert notice.attachments == (out,) and "実際の通知の成績（20261202〜20261203）" in out.read_text(encoding="utf-8")
    assert notice.text.splitlines() == [
        "**2026-12-03 地方の直前の買い目の成績**（1点 100円）",
        "その日（買った馬 1頭）",
        "・単勝: 1頭中 0頭的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "2026-12-01 からの通算（買った馬 2頭）",
        "・単勝: 2頭中 1頭的中　200円 → 1,200円（回収率 600.0%・収支 +1,000円）",
        "・馬単（1着固定）: 1頭中 1頭的中　100円 → 4,000円（回収率 4000.0%・収支 +3,900円）",
        "・3連単（1着固定）: 1頭中 1頭的中　300円 → 50,000円（回収率 16666.7%・収支 +49,700円）",
        "その日の結果待ち: 1 レース（まだ数えていない）",
    ]


def test_その日までの買い目だけを数える(tmp_path: Path) -> None:
    text = _results(tmp_path).build("2026-12-02").text
    assert "その日（買った馬 1頭）" in text and "2026-12-01 からの通算（買った馬 1頭）" in text and "結果待ち" not in text


def test_買い目のファイルが無ければ知らせる(tmp_path: Path) -> None:
    results = LocalDayResults(tmp_path, tmp_path / "無い.duckdb", tmp_path / "results.md", first_day="2026-12-01")
    with pytest.raises(LookupError, match="直前の買い目のファイルがありません"):
        results.build("2026-12-03")
