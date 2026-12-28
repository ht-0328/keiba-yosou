"""元DB の写しから、組の券種（馬連・ワイド・馬単・3連複・3連単）の「全部の組の確定オッズ」を取り出す（作る期間と選ぶ期間だけ）。

    uv run python "research/地方の予想の作り直し/analysis/a26_final_odds.py" <地方の元DB の写し>

- 確定オッズは、買う時刻には分からない。だから予想の入力には使わない。使い道は2つだけ:
  「確定オッズを知っていたら、組の券種でどこまで取れるか（上限）」と「確定の単勝オッズから、組の確定オッズを当てる式を作る」。
- 最後の評価の期間（common.TEST_FROM 以降）は取り出さない。
- ワイドは最低オッズ（払戻の少ないほう）を使う。
出力は reports/地方の予想の作り直し/data/final-odds-<券種>.parquet（race_id・a・b・c・odds）。発走前の通知が動いている時間には流さない。
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

import common  # noqa: E402
import frame  # noqa: E402
from 共通 import keys  # noqa: E402

VENUES = "BETWEEN '30' AND '61'"
#: 券種 → (オッズの表, オッズの列, 組番の頭数)。オッズは「10 倍して整数にした文字」。
TABLES = {"馬連": ("o2__馬連オッズ", "オッズ", 2), "ワイド": ("o3__ワイドオッズ", "最低オッズ", 2), "馬単": ("o4__馬単オッズ", "オッズ", 2),
          "3連複": ("o5__3連複オッズ", "オッズ", 3), "3連単": ("o6__3連単オッズ", "オッズ", 3)}


def day(text: str) -> str:
    return text.replace("-", "")


def query(table: str, column: str, horses: int) -> str:
    first, end = frame.PERIODS["作る＋選ぶ"]
    third = 'CAST(TRY_CAST(substr("組番", 5, 2) AS INTEGER) AS TINYINT)' if horses == 3 else "CAST(0 AS TINYINT)"
    return f"""
        SELECT race_id, a, b, c, min(odds) AS odds FROM (
            SELECT {keys.rid_expr()} AS race_id, CAST(TRY_CAST(substr("組番", 1, 2) AS INTEGER) AS TINYINT) AS a,
                   CAST(TRY_CAST(substr("組番", 3, 2) AS INTEGER) AS TINYINT) AS b, {third} AS c, TRY_CAST({keys.q(column)} AS DOUBLE) / 10.0 AS odds
            FROM {keys.q(table)}
            WHERE "競馬場コード" {VENUES} AND "開催年" || "開催月日" >= '{day(first)}' AND "開催年" || "開催月日" < '{day(end)}')
        WHERE odds > 0 AND a > 0 GROUP BY ALL"""


def main() -> None:
    common.lower_priority()
    con = duckdb.connect(sys.argv[1], read_only=True)
    con.execute("SET threads = 4")
    for ticket, (table, column, horses) in TABLES.items():
        path = common.DATA / f"final-odds-{ticket}.parquet"
        con.execute(f"COPY ({query(table, column, horses)}) TO '{path.as_posix()}' (FORMAT PARQUET)")
        races, rows = con.execute(f"SELECT count(DISTINCT race_id), count(*) FROM '{path.as_posix()}'").fetchone()
        print(f"{ticket}: {rows:,} 組（{races:,} レース）", flush=True)


if __name__ == "__main__":
    main()
