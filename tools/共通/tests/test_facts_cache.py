"""事実表の写しの契約: 写しの行＋その日から後の行が、全部作った事実表と同じになる。写しが無いか古ければ作り直して書く。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from 共通 import db, facts
from 共通.facts_cache import FactsCache
from 共通.facts_cache.facts_cache_stamp_reader import FactsCacheStampReader
from 共通.facts_cache.repository import FactsCacheFile, PastFactsRepository

#: 合成DB（``synth_db``）のレースは 2024-04-06・2024-04-07・2025-04-12。この日より前が写し、この日から後がその場で作る行。
DAY = "2024-04-07"


def _rows(con, where: str = "TRUE") -> list[dict]:
    cursor = con.execute(f"SELECT * FROM facts WHERE {where} ORDER BY race_id, horse_no")
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _full_rows(path: Path) -> list[dict]:
    with db.open_db(path) as con:
        facts.ensure_facts(con)
        return _rows(con)


def test_recent_facts_equal_the_full_facts_from_that_day(synth_db: Path):
    """その日から後に走った馬だけで作っても、その日から後の行は全部作った事実表と同じ（前走・累積・レース単位の列も）。"""
    expected = [row for row in _full_rows(synth_db) if row["race_date"] >= DAY]
    with db.open_db(synth_db) as con:
        cursor = con.execute(f"SELECT * FROM ({facts.recent_facts_sql(con, DAY)}) ORDER BY race_id, horse_no")
        names = [d[0] for d in cursor.description]
        actual = [dict(zip(names, row)) for row in cursor.fetchall()]
    assert actual == expected and len(actual) == 18


def test_first_prepare_writes_the_cache_and_the_next_one_uses_it(synth_db: Path, tmp_path: Path):
    cache = FactsCache(tmp_path / "写し")
    with db.open_db(synth_db) as con:
        first = cache.prepare(con, synth_db, DAY)
        built = _rows(con)
    with db.open_db(synth_db) as con:
        second = cache.prepare(con, synth_db, DAY)
        loaded = _rows(con)
    assert "全部作りました" in first and (tmp_path / "写し" / f"synth-{DAY}.parquet").is_file()
    assert "写し" in second and "全部" not in second
    assert built == loaded == _full_rows(synth_db)


def test_a_stale_cache_is_rebuilt(synth_db: Path, tmp_path: Path):
    """前の日までの成績が変わった（見出しの指紋が違う）写しは使わず、全部作って書き直す。"""
    folder = tmp_path / "写し"
    file = FactsCacheFile(folder)
    with db.open_db(synth_db) as con:
        facts.ensure_facts(con)
        stamp = FactsCacheStampReader().read(con, DAY, facts.detect_source(con))
        file.write(file.path(synth_db, DAY), PastFactsRepository(con).read(DAY), replace(stamp, runners="0:0"))
    with db.open_db(synth_db) as con:
        message = FactsCache(folder).prepare(con, synth_db, DAY)
        rows = _rows(con)
    with db.open_db(synth_db) as con:
        again = FactsCache(folder).prepare(con, synth_db, DAY)
    assert "全部作りました" in message and rows == _full_rows(synth_db)
    assert "全部" not in again


def test_prepare_keeps_facts_that_already_exist(synth_db: Path, tmp_path: Path):
    with db.open_db(synth_db) as con:
        facts.ensure_facts(con)
        message = FactsCache(tmp_path).prepare(con, synth_db, DAY)
    assert "もうある" in message and not list(tmp_path.glob("*.parquet"))


def test_writing_a_day_removes_the_other_days_of_the_same_db(synth_db: Path, tmp_path: Path):
    cache = FactsCache(tmp_path)
    for day in ("2024-04-07", "2025-04-12"):
        with db.open_db(synth_db) as con:
            cache.prepare(con, synth_db, day)
    other = tmp_path / "other-2024-04-07.parquet"
    other.write_bytes(b"")
    assert sorted(path.name for path in tmp_path.glob("*.parquet")) == ["other-2024-04-07.parquet", "synth-2025-04-12.parquet"]
