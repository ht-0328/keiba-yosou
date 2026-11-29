"""作ってある事実表（一時表）から、ある日より前の行を読み出す（写しに書くため）。"""

from __future__ import annotations

import duckdb
import pyarrow as pa

from 共通 import facts


class PastFactsRepository:
    """事実表の ``day`` より前の行を、Arrow の表で返す。"""

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def read(self, day: str) -> pa.Table:
        return self._con.execute(f"SELECT * FROM {facts.FACTS_TABLE} WHERE race_date < ?", [day]).to_arrow_table()
