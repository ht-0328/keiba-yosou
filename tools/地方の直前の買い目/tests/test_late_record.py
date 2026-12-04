"""LateRecord（期間の直前の買い目と精算）と LateDigest（Discord の文の行）のテスト。払戻は一時の DuckDB に架空の行を入れる。"""

from __future__ import annotations

from pathlib import Path

from 地方の直前の買い目.late_digest import LateDigest
from 地方の直前の買い目.late_record import LateRecord
from 地方の直前の買い目.testing.late_record_samples import A, B, C, local_db, saved_bets


def test_期間の買い目を払戻で数え_結果待ちのレースは数えない(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=saved_bets(tmp_path / "買い目"), db_path=local_db(tmp_path / "nv.duckdb"))
    assert record.days == ["20261202", "20261203"] and len(record.picks) == 3
    assert record.settled["race_id"].tolist() == [A, C]
    assert record.settled[["win_back", "exacta_back", "trifecta_back"]].iloc[0].tolist() == [1200.0, 4000.0, 50000.0]
    assert record.waiting() == 1                                            # D は払戻がまだ無い
    assert record.note().startswith("通知が買い目を決めた 4 レースのうち、買う馬がいたのは 3 レース（3 頭）、材料がそろわず出せなかったのは 0 レース。結果のあるのは 2 頭。")


def test_その開催日だけを取り出せる(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=saved_bets(tmp_path / "買い目"), db_path=local_db(tmp_path / "nv.duckdb"))
    first, second = record.of_day("2026-12-02"), record.of_day("2026-12-03")
    assert [rid for rid, _ in first.saved] == [A, B] and first.settled["race_id"].tolist() == [A] and first.waiting() == 0
    assert second.settled["race_id"].tolist() == [C] and second.waiting() == 1


def test_買い目のファイルが無ければ_元DBを開かずに空(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=tmp_path, db_path=tmp_path / "無い.duckdb")
    assert record.saved == [] and record.settled.empty and record.waiting() == 0 and record.days == []


def test_文の行は_買った馬のいる券種だけを出す(tmp_path: Path) -> None:
    record = LateRecord.read("2026-12-01", "2026-12-31", folder=saved_bets(tmp_path / "買い目"), db_path=local_db(tmp_path / "nv.duckdb"))
    assert LateDigest().lines("通算", record.settled) == [
        "通算（買った馬 2頭）",
        "・単勝: 2頭中 1頭的中　200円 → 1,200円（回収率 600.0%・収支 +1,000円）",
        "・馬単（1着固定）: 1頭中 1頭的中　100円 → 4,000円（回収率 4000.0%・収支 +3,900円）",
        "・3連単（1着固定）: 1頭中 1頭的中　300円 → 50,000円（回収率 16666.7%・収支 +49,700円）",
    ]
    assert LateDigest().lines("その日", record.of_day("2026-12-03").settled) == [
        "その日（買った馬 1頭）", "・単勝: 1頭中 0頭的中　100円 → 0円（回収率 0.0%・収支 -100円）"]
    assert LateDigest().lines("その日", record.of_day("2026-12-05").settled) == ["その日: 買う馬なし"]
