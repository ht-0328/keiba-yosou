"""写しの行（前の日まで）と、その場で作るその日から後の行をつないで、事実表（一時表）を作る。"""

from __future__ import annotations

import duckdb
import pyarrow as pa

from 共通 import facts

#: 写しの行を SQL から読むために、接続に一時に登録する名前。
_PAST_VIEW = "facts_cache_past_rows"


class CachedFactsTableRepository:
    """一時表 ``facts`` を、``past``（写しの ``day`` より前の行）と ``facts.recent_facts_sql``（``day`` から後の行）で作る。
    作ったあとは ``facts.ensure_facts`` が「もうある」と見て作り直さないので、同じ接続のほかの予想もこの表を使う。"""

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def create(self, past: pa.Table, day: str, source: facts.FactsSource) -> None:
        self._con.register(_PAST_VIEW, past)
        try:
            self._con.execute(f"CREATE TEMP TABLE {facts.FACTS_TABLE} AS "
                              f"SELECT * FROM {_PAST_VIEW} UNION ALL BY NAME {facts.recent_facts_sql(self._con, day, source)}")
        finally:
            self._con.unregister(_PAST_VIEW)
