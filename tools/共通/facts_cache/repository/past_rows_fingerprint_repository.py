"""元DB の、ある日より前の確定成績の行の数と中身の指紋を読む。"""

from __future__ import annotations

import duckdb

from 共通 import facts, keys


class PastRowsFingerprintRepository:
    """``table``（``ra`` か ``se``）の、事実表が読む競馬場の確定成績で、``day`` より前の行の「数:指紋」。
    指紋は行ごとのハッシュの排他的論理和なので、行の並びには左右されず、1行でも足されたり直されたりすると変わる（地方の出走の行で 0.2 秒ほど）。"""

    def __init__(self, con: duckdb.DuckDBPyConnection, table: str) -> None:
        self._con = con
        self._table = table

    def read(self, day: str, source: facts.FactsSource) -> str:
        where = f"{source.venue_filter()} AND {keys.final_only()} AND {keys.race_date_expr()} < ?"
        count, digest = self._con.execute(
            f"SELECT count(*), coalesce(bit_xor(hash(t)), 0) FROM {keys.q(self._table)} AS t WHERE {where}", [day]).fetchone()
        return f"{count}:{digest}"
