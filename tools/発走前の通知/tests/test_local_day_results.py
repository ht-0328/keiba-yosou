"""LocalDayResults（地方のその日の成績）のテスト。買い目は一時フォルダ、払戻は一時の DuckDB。値は架空。"""

from __future__ import annotations

from pathlib import Path

import pytest

from 地方の直前の買い目.testing.late_record_samples import local_db, saved_bets

from 発走前の通知.local_day_results import LocalDayResults


def _results(tmp_path: Path) -> LocalDayResults:
    folder = saved_bets(tmp_path / "買い目")                      # 12/01 は前の決まりで書いたファイルだけ
    (folder / "2026-12-04").mkdir()                              # 直前の買い目のファイルの無い開催日
    return LocalDayResults(folder, local_db(tmp_path / "nv.duckdb"), tmp_path / "結果" / "results.md")


def test_今の決まりで書いた買い目のある開催日だけ(tmp_path: Path) -> None:
    results = _results(tmp_path)
    assert results.days("2026-11-25", "2026-12-05") == ["2026-12-02", "2026-12-03"]   # 12/01 は選び方が違うので出さない
    assert results.days("2026-11-25", "2026-12-03") == ["2026-12-02"]                 # 終わりの日は入れない


def test_その日と通算の成績を文にし_通算の表を書いて添付する(tmp_path: Path) -> None:
    results = _results(tmp_path)
    assert results.waiting("2026-12-02") == 0 and results.waiting("2026-12-03") == 1
    notice = results.build("2026-12-03")
    out = tmp_path / "結果" / "results.md"
    assert notice.attachments == (out,) and "実際の通知の成績（20261202〜20261203）" in out.read_text(encoding="utf-8")
    assert notice.text.splitlines() == [
        "**2026-12-03 地方の勝負の買い目の成績**（1点 100円）",
        "その日（勝負のレース 1）",
        "・単勝: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・馬単（1着固定）: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・3連単（1着固定）: 1レース中 0レース的中　300円 → 0円（回収率 0.0%・収支 -300円）",
        "・ワイド: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・馬連: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・3連複（軸1頭）: 1レース中 0レース的中　300円 → 0円（回収率 0.0%・収支 -300円）",
        "・合計: 1レース中 0レース的中　1,000円 → 0円（回収率 0.0%・収支 -1,000円）",
        "2026-12-02 からの通算（勝負のレース 2）",
        "・単勝: 2レース中 1レース的中　200円 → 1,200円（回収率 600.0%・収支 +1,000円）",
        "・馬単（1着固定）: 2レース中 1レース的中　200円 → 4,000円（回収率 2000.0%・収支 +3,800円）",
        "・3連単（1着固定）: 2レース中 1レース的中　600円 → 50,000円（回収率 8333.3%・収支 +49,400円）",
        "・ワイド: 2レース中 1レース的中　200円 → 500円（回収率 250.0%・収支 +300円）",
        "・馬連: 2レース中 1レース的中　200円 → 1,500円（回収率 750.0%・収支 +1,300円）",
        "・3連複（軸1頭）: 2レース中 1レース的中　600円 → 8,000円（回収率 1333.3%・収支 +7,400円）",
        "・合計: 2レース中 1レース的中　2,000円 → 65,200円（回収率 3260.0%・収支 +63,200円）",
        "その日の結果待ち: 1 レース（まだ数えていない）",
    ]


def test_その日までの買い目だけを数える(tmp_path: Path) -> None:
    text = _results(tmp_path).build("2026-12-02").text
    assert "その日（勝負のレース 1）" in text and "2026-12-02 からの通算（勝負のレース 1）" in text and "結果待ち" not in text


def test_買い目のファイルが無ければ知らせる(tmp_path: Path) -> None:
    results = LocalDayResults(tmp_path, tmp_path / "無い.duckdb", tmp_path / "results.md")
    with pytest.raises(LookupError, match="直前の買い目のファイルがありません"):
        results.build("2026-12-03")
