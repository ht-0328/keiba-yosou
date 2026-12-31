"""その日の成績の、狙い馬の買い目の分（live/aimed_results.py）のテスト。馬と数字は架空。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "live"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import aimed_results  # noqa: E402

RECORDS = [{"race_id": "a", "対象": "南関東", "単勝の狙い馬": {"馬番": 6, "文": [], "買い目": [["単勝", 6, 0, 0, 100], ["複勝", 6, 0, 0, 100]]}},
           {"race_id": "b", "対象": "南関東", "単勝の狙い馬": None},
           {"race_id": "c", "対象": "高知ファイナル", "単勝の狙い馬": {"馬番": 2, "文": []}},          # 前の形の記録・狙い馬を印にだけ使う対象には、買い目が無い
           {"race_id": "d", "対象": "南関東", "単勝の狙い馬": {"馬番": 3, "文": [], "買い目": [["単勝", 3, 0, 0, 100], ["複勝", 3, 0, 0, 100]]}}]


def settled() -> pd.DataFrame:
    """精算の部品（money.settle）の結果の形。a の 6番は複勝だけ当たり、d の 3番は取消で返還。"""
    bets = aimed_results.bets_of(RECORDS)
    return bets.assign(stake=[100.0, 100.0, 0.0, 0.0], refunded_stake=[0.0, 0.0, 100.0, 100.0], paid=[0.0, 250.0, 0.0, 0.0])


def test_記録から_狙い馬の買い目だけを取り出す() -> None:
    bets = aimed_results.bets_of(RECORDS)
    assert bets.columns.tolist() == aimed_results.BET_COLUMNS and bets[["race_id", "ticket", "a", "stake"]].values.tolist() == [["a", "単勝", 6, 100], ["a", "複勝", 6, 100], ["d", "単勝", 3, 100], ["d", "複勝", 3, 100]]
    assert aimed_results.bets_of(RECORDS[1:3]).empty


def test_1点1行の精算と_1行の文() -> None:
    rows = aimed_results.table("2026-12-31", RECORDS, settled())
    assert rows.columns.tolist() == aimed_results.COLUMNS and rows["対象"].tolist() == ["南関東"] * 4 and rows["的中"].tolist() == [0, 1, 0, 0]
    assert aimed_results.line("その日", rows) == "その日: 2頭・4点 200円 → 払戻 250円・回収率 125%（単勝 2点 的中 0・0%／複勝 2点 的中 1・250%）・返還 200円"
    assert aimed_results.percent(0.0, 0.0) == "－"


def test_日ごとの精算を書いて_通算を出す(tmp_path: Path) -> None:
    folder = tmp_path / aimed_results.FOLDER
    first = aimed_results.saved(folder, "2026-12-30", aimed_results.table("2026-12-30", RECORDS, settled()))
    assert len(first) == 4 and aimed_results.texts(first, first) == [f"狙い馬の買い目（{aimed_results.NOTE}）その日: 2頭・4点 200円 → 払戻 250円・回収率 125%（単勝 2点 的中 0・0%／複勝 2点 的中 1・250%）・返還 200円"]
    rows = aimed_results.table("2026-12-31", RECORDS, settled())
    every = aimed_results.saved(folder, "2026-12-31", rows)
    assert len(every) == 8 and len(aimed_results.saved(folder, "2026-12-30", first)) == 4          # その日より後の日は、数えない
    texts = aimed_results.texts(rows, every)
    assert len(texts) == 2 and texts[1].startswith("狙い馬の買い目 2026-12-30 からの通算: 4頭・8点 400円 → 払戻 500円・回収率 125%")
    report = aimed_results.report(every)
    assert report[0] == "## 狙い馬の買い目" and report[4].startswith("- 2026-12-30: 2頭") and report[-2].startswith("通算: 4頭")
    empty = aimed_results.saved(tmp_path / "無い日", "2026-12-31", rows.head(0))
    assert aimed_results.texts(rows.head(0), empty) == [] and aimed_results.report(empty) == []          # 狙い馬の買い目が1点も無ければ、何も足さない
