"""事実表を、前の日までの写し（Parquet）とその日の行から用意する。"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import duckdb

from 共通 import facts
from 共通.facts_cache.facts_cache_stamp_reader import FactsCacheStampReader
from 共通.facts_cache.repository import CachedFactsTableRepository, FactsCacheFile, PastFactsRepository


class FactsCache:
    """接続の事実表（一時表 ``facts``）を用意する。部品を順に呼ぶだけ。

    1. 接続に事実表がもうあれば、何もしない。
    2. ``day`` の写しの見出しが今の元DB と同じなら（前の日までの成績と事実表の作り方が変わっていなければ）、
       写しの行（前の日まで）＋その場で作る ``day`` から後の行で事実表を作る（地方で 4 秒ほど。全部を作ると 70 秒ほど）。
    3. 写しが無いか古ければ、事実表を全部作り（``facts.ensure_facts``）、``day`` より前の行を写しに書く（次のプロセスから 2. になる）。

    モデルの材料は予想するレースの日より前の成績だけを使い（``race_date < その日``）、高知ファイナルの材料（その日の馬場傾向）は
    その日の前のレースの結果を使う。前の日までの行はその日の途中で変わらず、その日の行は毎回作るので、どちらも全部を作ったときと同じ値になる。
    """

    def __init__(self, folder: Path) -> None:
        self._file = FactsCacheFile(folder)
        self._stamps = FactsCacheStampReader()

    def prepare(self, con: duckdb.DuckDBPyConnection, db_path: Path, day: str, source: facts.FactsSource | None = None) -> str:
        """事実表を用意して、何をしたかの一文を返す（記録に書く）。``day`` は ``YYYY-MM-DD``。"""
        if facts.facts_ready(con):
            return "事実表: この接続にもうあるので、そのまま使います"
        started = time.monotonic()
        day = date.fromisoformat(day).isoformat()
        source = source or facts.detect_source(con)
        stamp = self._stamps.read(con, day, source)
        path = self._file.path(Path(db_path), day)
        past = self._file.read(path, stamp)
        if past is not None:
            CachedFactsTableRepository(con).create(past, day, source)
            return f"事実表: 写し（{path.name}。{day} より前の行）とその日から後の行で作りました（{time.monotonic() - started:.1f} 秒）"
        facts.ensure_facts(con, source=source)
        written = self._file.write(path, PastFactsRepository(con).read(day), stamp)
        result = f"写しを書きました（{path}）" if written else "写しは書けませんでした（次に作り直したときに書きます）"
        return f"事実表: 写しが無いか古いので全部作りました。{result}（{time.monotonic() - started:.1f} 秒）"
