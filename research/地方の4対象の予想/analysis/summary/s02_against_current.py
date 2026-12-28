"""新しい方式と、今の方式が実際に出した通知を、同じレースで比べる（最後の評価の門を4対象とも開けたあとに流す）。

- 比べるのは、今の方式の通知の記録があるレースだけ（2026-11 月中旬〜12-27）。どちらかが見送ったレースも母数に残す。
- 今の方式の買い目は、当時の記録のまま（audit/a07_current_method.py の読み方）。新しい方式は data/bets-<対象>-最後-K<分>.parquet。
- 1〜2か月の少ないレースなので、この表だけで良し悪しは言えない。
出力: 今の方式との比べ.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "audit", Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import a07_current_method as current  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import odds  # noqa: E402
import report  # noqa: E402
import s01_combined as combined  # noqa: E402

KINDS = {base.GRADED: "地方", base.KOCHI_FINAL: "高知ファイナル", base.BANEI: "ばんえい", base.SOUTH: "地方"}


def row(title: str, races: pd.DataFrame, bets: pd.DataFrame, book: money.Book) -> list[object]:
    if bets.empty:
        return [title, len(races), 0, "－", "－", 0, 0, "－"]
    v = report.evaluate(title, races, bets, book).values
    return [title, len(races), int(v["購入レース"]), f"{v['平均点数']:.1f}", common.pct(v["レースの的中率"]), f"{v['購入額']:,.0f}", f"{v['払戻額']:,.0f}", common.pct(v["回収率"])]


def main() -> None:
    combined.opened("最後")
    book, rows = money.Book.read(), []
    seen, old = current.collect()
    for target in base.TARGETS:
        races = odds.races(target, "最後")
        races = races[races["race_id"].isin(set(seen.loc[seen["kind"] == KINDS[target], "race_id"])) & races["race_id"].isin(set(book.payouts["race_id"]))]
        ids = set(races["race_id"])
        was = old[(old["kind"] == KINDS[target]) & old["race_id"].isin(ids)].drop(columns="kind")
        rows.append([target, *row("今の方式（実際の通知）", races, was, book)])
        for minutes in (base.MAIN_MINUTES, base.LATE_MINUTES):
            made = combined.bets_of(target, "最後", minutes)
            rows.append([target, *row(f"新しい方式（{minutes}分前）", races, made[made["race_id"].isin(ids)], book)])
    body = common.table(["対象", "方式", "レース", "購入", "平均点数", "的中率", "購入額", "払戻額", "回収率"], rows)
    (base.REPORTS / "今の方式との比べ.md").write_text(f"# 今の方式との比べ（同じレース）\n\n{__doc__.split('出力')[0].strip()}\n\n{body}\n", encoding="utf-8", newline="\n")
    print(body)


if __name__ == "__main__":
    main()
