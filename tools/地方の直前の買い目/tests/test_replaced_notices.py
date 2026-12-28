"""ReplacedNotices（通知の文を 4対象の決めた方式に差し替えたレース）と、実際の通知の成績から外す段のテスト。払戻は架空。"""

from __future__ import annotations

import json
from pathlib import Path

from 地方の直前の買い目.late_record import LateRecord
from 地方の直前の買い目.replaced_notices import ReplacedNotices
from 地方の直前の買い目.saved_late_bets import SavedLateBets
from 地方の直前の買い目.testing.late_record_samples import A, B, C, local_db, saved_bets


def _write(folder: Path, rid: str, record: dict) -> None:
    path = ReplacedNotices(folder).path(rid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def test_差し替えたのは_4対象のレースで文までできた記録だけ(tmp_path: Path) -> None:
    _write(tmp_path, A, {"対象": "南関東", "文": "決めた方式の文"})
    _write(tmp_path, B, {"対象": "対象外"})
    _write(tmp_path, C, {"対象": "南関東", "失敗": "オッズを読めなかった"})
    replaced = ReplacedNotices(tmp_path)
    assert replaced.has(A) and not replaced.has(B) and not replaced.has(C)
    assert not replaced.has("2026120244120199")                                    # 記録の無いレース
    _write(tmp_path, A, {"対象": "南関東", "文": "決めた方式の文", "確かめ（過去のレース）": True})
    assert not replaced.has(A)                                                     # 過去のレースの確かめは、通知していない
    replaced.path(A).write_text("{ 書きかけ", encoding="utf-8")
    assert replaced.load(A) is None and not replaced.has(A)


def test_実際の通知の成績は_差し替えたレースの買い目を数えない(tmp_path: Path) -> None:
    folder, db_path = saved_bets(tmp_path / "地方"), local_db(tmp_path / "nv.duckdb")
    before = LateRecord.read("2026-12-01", "2026-12-31", folder=folder, db_path=db_path)
    assert before.settled["race_id"].tolist() == [A, C]
    _write(tmp_path / "地方4対象", A, {"対象": "南関東", "文": "決めた方式の文"})          # 置き場所は、買い目のフォルダの隣
    after = LateRecord.read("2026-12-01", "2026-12-31", folder=folder, db_path=db_path)
    assert after.settled["race_id"].tolist() == [C] and A not in [rid for rid, _ in after.saved]
    saved = SavedLateBets(folder)
    assert A in [rid for rid, _ in saved.read("2026-12-01", "2026-12-31")]          # 判断の記録を数える道具は、全部のファイルを読む
    assert [rid for rid, _ in saved.notified("2026-12-01", "2026-12-31")] == [rid for rid, _ in after.saved]
    assert B in [rid for rid, _ in after.saved]
