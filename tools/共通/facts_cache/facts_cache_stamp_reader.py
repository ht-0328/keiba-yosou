"""今の元DB の中身と事実表の作り方から、写しの見出し（``FactsCacheStamp``）を作る。"""

from __future__ import annotations

import hashlib

import duckdb

from 共通 import facts
from 共通.facts_cache.facts_cache_stamp import FactsCacheStamp
from 共通.facts_cache.repository import PastRowsFingerprintRepository


class FactsCacheStampReader:
    """``day`` より前のレースの行・出走の行の指紋と、事実表を作る SQL の指紋を集める（両方で 0.3 秒ほど）。"""

    def read(self, con: duckdb.DuckDBPyConnection, day: str, source: facts.FactsSource) -> FactsCacheStamp:
        rows = facts.EntryRows()
        sql = hashlib.sha256(facts.facts_sql(con, source=source).encode("utf-8")).hexdigest()
        return FactsCacheStamp(day=day, races=PastRowsFingerprintRepository(con, rows.race).read(day, source),
                               runners=PastRowsFingerprintRepository(con, rows.runner).read(day, source), sql=sql)
