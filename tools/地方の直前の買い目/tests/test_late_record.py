"""LateRecord（期間の直前の買い目と精算）と LateDigest（Discord の文の行）のテスト。払戻は一時の DuckDB に架空の行を入れる。"""

from __future__ import annotations

from pathlib import Path

from 地方の直前の買い目.late_digest import LateDigest
from 地方の直前の買い目.late_record import LateRecord
from 地方の直前の買い目.testing.late_record_samples import A, B, C, local_db, saved_bets


def test_期間の買い目を払戻で数え_結果待ちのレースは数えない(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=saved_bets(tmp_path / "買い目"), db_path=local_db(tmp_path / "nv.duckdb"))
    assert record.days == ["20261202", "20261203"] and len(record.picks) == 3    # 前の決まりで書いた 12/01 のファイルは入らない
    assert record.settled["race_id"].tolist() == [A, C]
    assert record.settled[["win_back", "exacta_back", "trifecta_back"]].iloc[0].tolist() == [1200.0, 4000.0, 50000.0]
    assert record.settled[["wide_back", "quinella_back", "trio_back"]].iloc[0].tolist() == [500.0, 1500.0, 8000.0]
    assert record.waiting() == 1                                            # D は払戻がまだ無い
    assert record.note().startswith("通知が型を決めようとした 4 レースのうち、勝負のレースは 3 レース、材料がそろわず決められなかったのは 0 レース。結果のあるのは 2 レース。")


def test_その開催日だけを取り出せる(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=saved_bets(tmp_path / "買い目"), db_path=local_db(tmp_path / "nv.duckdb"))
    first, second = record.of_day("2026-12-02"), record.of_day("2026-12-03")
    assert [rid for rid, _ in first.saved] == [A, B] and first.settled["race_id"].tolist() == [A] and first.waiting() == 0
    assert second.settled["race_id"].tolist() == [C] and second.waiting() == 1


def test_買い目のファイルが無ければ_元DBを開かずに空(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=tmp_path, db_path=tmp_path / "無い.duckdb")
    assert record.saved == [] and record.settled.empty and record.waiting() == 0 and record.days == []


def test_文の行は_買った券種ごとに1行(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=saved_bets(tmp_path / "買い目"), db_path=local_db(tmp_path / "nv.duckdb"))
    assert LateDigest().lines("通算", record.settled) == [
        "通算（勝負のレース 2）",
        "・単勝: 2レース中 1レース的中　200円 → 1,200円（回収率 600.0%・収支 +1,000円）",
        "・馬単（1着固定）: 2レース中 1レース的中　200円 → 4,000円（回収率 2000.0%・収支 +3,800円）",
        "・3連単（1着固定）: 2レース中 1レース的中　600円 → 50,000円（回収率 8333.3%・収支 +49,400円）",
        "・ワイド: 2レース中 1レース的中　200円 → 500円（回収率 250.0%・収支 +300円）",
        "・馬連: 2レース中 1レース的中　200円 → 1,500円（回収率 750.0%・収支 +1,300円）",
        "・3連複（軸1頭）: 2レース中 1レース的中　600円 → 8,000円（回収率 1333.3%・収支 +7,400円）",
        "・合計: 2レース中 1レース的中　2,000円 → 65,200円（回収率 3260.0%・収支 +63,200円）",
    ]
    assert LateDigest().lines("その日", record.of_day("2026-12-03").settled) == [
        "その日（勝負のレース 1）", "・単勝: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・馬単（1着固定）: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・3連単（1着固定）: 1レース中 0レース的中　300円 → 0円（回収率 0.0%・収支 -300円）",
        "・ワイド: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・馬連: 1レース中 0レース的中　100円 → 0円（回収率 0.0%・収支 -100円）",
        "・3連複（軸1頭）: 1レース中 0レース的中　300円 → 0円（回収率 0.0%・収支 -300円）",
        "・合計: 1レース中 0レース的中　1,000円 → 0円（回収率 0.0%・収支 -1,000円）"]
    assert LateDigest().lines("その日", record.of_day("2026-12-05").settled) == ["その日: 勝負のレースなし"]
