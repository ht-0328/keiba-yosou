"""元DB の写しから、精算と時刻合わせに要る表を取り出す（元DB そのものは開かない。写しを渡す）。

    uv run python "research/地方の予想の作り直し/analysis/a04_extract.py" <地方の元DB の写し>

取り出すもの（reports/地方の予想の作り直し/data/）:
- races.parquet … レースの発走時刻（race_id・race_date・venue_code・race_no・post_time「hhmm」）
- payouts.parquet … 全券種の確定の払戻（race_id・ticket・a・b・c・payout。100円あたり。同着は行が増える）
- refunds.parquet … 返還になった馬（race_id・horse_no）
発走前の通知が動いている時間には流さない（写しを作るのも読むのも、最後のレースのあと）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

import common  # noqa: E402
from 共通 import keys  # noqa: E402

VENUES = "BETWEEN '30' AND '61'"
FROM_YEAR = "2016"
#: 券種 → (払戻の表, 組の列の作り方)。
PAYOUT_TABLES = {"単勝": ("hr__単勝払戻", "馬番"), "複勝": ("hr__複勝払戻", "馬番"), "枠連": ("hr__枠連払戻", "枠"), "馬連": ("hr__馬連払戻", "組番2"),
                 "ワイド": ("hr__ワイド払戻", "組番2"), "馬単": ("hr__馬単払戻", "組番2"), "3連複": ("hr__3連複払戻", "組番3"), "3連単": ("hr__3連単払戻", "組番3")}


def combo_sql(kind: str, column: str) -> str:
    """組の列（a・b・c）の SQL。"""
    if kind == "馬番":
        return 'TRY_CAST(p."馬番" AS INTEGER) AS a, 0 AS b, 0 AS c'
    if kind == "枠":
        return f'TRY_CAST(substr(p."{column}", 1, 1) AS INTEGER) AS a, TRY_CAST(substr(p."{column}", 2, 1) AS INTEGER) AS b, 0 AS c'
    third = f'TRY_CAST(substr(p."{column}", 5, 2) AS INTEGER)' if kind == "組番3" else "0"
    return f'TRY_CAST(substr(p."{column}", 1, 2) AS INTEGER) AS a, TRY_CAST(substr(p."{column}", 3, 2) AS INTEGER) AS b, {third} AS c'


def columns_of(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    return [row[0] for row in con.execute(f"SELECT column_name FROM duckdb_columns() WHERE table_name = '{table}' ORDER BY column_index").fetchall()]


def races(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(f"""
        SELECT {keys.rid_expr()} AS race_id, {keys.race_date_expr()} AS race_date, "競馬場コード" AS venue_code, CAST("レース番号" AS INTEGER) AS race_no,
               "発走時刻" AS post_time, "データ区分" AS stage
        FROM ra WHERE "競馬場コード" {VENUES} AND "開催年" >= '{FROM_YEAR}' AND "データ区分" NOT IN ('0', '9')
        {keys.latest_qualify(keys.RACE_KEY)}""").df()


def payouts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    parts = []
    for ticket, (table, kind) in PAYOUT_TABLES.items():
        names = columns_of(con, table)
        if not names:
            print(f"{ticket}: 表 {table} が無い", flush=True)
            continue
        column = "組番" if "組番" in names else next((name for name in names if "組番" in name or name == "馬番"), "馬番")
        frame = con.execute(f"""
            SELECT race_id, a, b, c, max(payout) AS payout FROM (
                SELECT {keys.rid_expr('p')} AS race_id, {combo_sql(kind, column)}, TRY_CAST(p."払戻金" AS BIGINT) AS payout
                FROM {keys.q(table)} p WHERE p."競馬場コード" {VENUES} AND p."開催年" >= '{FROM_YEAR}')
            WHERE payout > 0 AND a > 0 GROUP BY ALL""").df()
        frame.insert(1, "ticket", ticket)
        parts.append(frame)
        print(f"{ticket}: {len(frame):,} 組（{frame['race_id'].nunique():,} レース）", flush=True)
    return pd.concat(parts, ignore_index=True)


def refunds(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    # 列名の末尾の数字を馬番として読む（「返還馬番情報」で始まる、馬番ごとの列）
    names = {name: int(found.group(1)) for name in columns_of(con, "hr") if name.startswith("返還馬番情報") and (found := re.search(r"(\d+)\D*$", name))}
    if not names:
        print("返還馬番情報の列が無い:", [name for name in columns_of(con, "hr") if "返還" in name], flush=True)
        return pd.DataFrame(columns=["race_id", "horse_no"])
    union = " UNION ALL ".join(
        f"""SELECT {keys.rid_expr()} AS race_id, {horse_no} AS horse_no FROM hr
            WHERE "競馬場コード" {VENUES} AND "開催年" >= '{FROM_YEAR}' AND {keys.q(name)} = '1'""" for name, horse_no in names.items())
    return con.execute(f"SELECT DISTINCT race_id, horse_no FROM ({union})").df()


def main() -> None:
    common.lower_priority()
    con = duckdb.connect(sys.argv[1], read_only=True)
    for name, build in (("races", races), ("payouts", payouts), ("refunds", refunds)):
        frame = build(con)
        frame.to_parquet(common.DATA / f"{name}.parquet", index=False)
        print(f"{name}: {len(frame):,} 行", flush=True)
    print("表の一覧:", [row[0] for row in con.execute("SELECT table_name FROM duckdb_tables() ORDER BY 1").fetchall()], flush=True)


if __name__ == "__main__":
    main()
