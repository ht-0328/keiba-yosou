"""並行記録が毎晩作る、元DB の写しから確定オッズを引く部品（読むだけ。元DB そのものは開かない）。予想と買い目の入力に使わない。

写しには、確定（発表月日時分が 00000000）のほかに、通知が取り込んだ発売中の断面も入っている。確定の行だけを返すので、確定がまだ取り込まれていないレースは入らない。
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import duckdb
import pandas as pd

import pool_paths  # noqa: F401
import b01_extract
import base
import common
from 共通 import keys

COPY = common.PARALLEL_WORK / "前の研究" / "data" / base.NV_COPY.name
COLUMNS = ["race_id", "a", "b", "c", "odds"]


class CopyOdds:
    def __init__(self, path: Path = COPY) -> None:
        self._path = path

    def table(self, ticket: str, race_ids: Collection[str]) -> pd.DataFrame:
        """race_id・a・b・c・odds（複勝とワイドは下限）。"""
        if not race_ids:
            return pd.DataFrame(columns=COLUMNS)
        with self._open() as con:
            con.execute("SET threads = 4")
            con.register("wanted", pd.DataFrame({"race_id": sorted(race_ids)}))
            return con.execute(self._query(ticket), [min(race_ids)[:4], max(race_ids)[:4]]).df()

    def _open(self) -> duckdb.DuckDBPyConnection:
        if not self._path.exists():
            raise SystemExit(f"元DB の写しがありません。並行記録（parallel/run.py）を先に流してください: {self._path}")
        try:
            return duckdb.connect(str(self._path), read_only=True)
        except duckdb.IOException as error:
            raise SystemExit(f"元DB の写しを開けません（並行記録が作り直しているときは、終わってから流してください）: {error}") from error

    @staticmethod
    def _query(ticket: str) -> str:
        table, column = b01_extract.ODDS_TABLES[ticket][:2]
        width, size = b01_extract.PAYOUT_TABLES[ticket][1], base.SIZE[ticket]
        source = "組番" if size > 1 else "馬番"
        legs = ", ".join(f'TRY_CAST(substr("{source}", {at * width + 1}, {width}) AS INTEGER) AS {name}' if at < size else f"0 AS {name}" for at, name in enumerate("abc"))
        return f"""SELECT race_id, a, b, c, min(odds) AS odds FROM (
                       SELECT {keys.rid_expr()} AS race_id, {legs}, TRY_CAST({keys.q(column)} AS DOUBLE) / 10.0 AS odds
                       FROM {keys.q(table)} WHERE "開催年" BETWEEN ? AND ? AND "発表月日時分" = '{b01_extract.CONFIRMED}')
                   WHERE odds > 0 AND a > 0 AND race_id IN (SELECT race_id FROM wanted) GROUP BY ALL"""
