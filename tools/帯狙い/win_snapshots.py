"""発走の 120・60・30・10 分前の単勝オッズの断面を、開催日の範囲で取り出してとっておく（研究「帯狙いの検証2027」の H07・H15・H17 が読む）。

    uv run python tools/帯狙い/win_snapshots.py --from 2026-09-01 --to 2026-12-31

元DB を読むだけ（時系列オッズ。JV-Data の提供は約1年ぶん）。通知の動いていない時間に動かす。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/単勝の断面/pre<分>_win.parquet``（列 race_id・announced・combo・odds）。
同じ開催日の範囲をもう一度取り出すと、その範囲の行だけを入れ替える。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 共通 import db  # noqa: E402

from 帯狙い.win_snapshot_repository import WinSnapshotRepository  # noqa: E402

#: 取り出す断面（発走の何分前か）と、とっておく場所。
MINUTES = (120, 60, 30, 10)
OUT = Path(__file__).resolve().parents[2] / "reports" / "帯狙い" / "2027検証" / "cache" / "単勝の断面"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="発走前の単勝オッズの断面を取り出す")
    parser.add_argument("--from", dest="first", required=True, help="最初の開催日（YYYY-MM-DD）")
    parser.add_argument("--to", dest="last", required=True, help="最後の開催日（YYYY-MM-DD）")
    parser.add_argument("--db", default=None, help="元DB の場所（省くと隣の jvdata-store）")
    parser.add_argument("--out-dir", type=Path, default=OUT, help="とっておく場所")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with db.open_db(args.db) as con:
        for minutes in MINUTES:
            fresh = WinSnapshotRepository().read(con, args.first, args.last, minutes)
            merged = merge(args.out_dir / f"pre{minutes}_win.parquet", fresh, args.first, args.last)
            print(f"{minutes}分前: 取り出したレース {fresh['race_id'].nunique()}、とっておいた合計 {merged['race_id'].nunique()}", flush=True)


def merge(path: Path, fresh: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    """とっておいた表の、開催日が ``first``〜``last`` の行を ``fresh`` に入れ替えて書く。レースID の先頭8桁が開催日。"""
    kept = fresh
    if path.exists():
        old = pd.read_parquet(path)
        day = old["race_id"].str[:4] + "-" + old["race_id"].str[4:6] + "-" + old["race_id"].str[6:8]
        kept = pd.concat([old[(day < first) | (day > last)], fresh], ignore_index=True)
    kept = kept.sort_values(["race_id", "combo"], kind="stable").reset_index(drop=True)
    kept.to_parquet(path, index=False)
    return kept


if __name__ == "__main__":
    main()
