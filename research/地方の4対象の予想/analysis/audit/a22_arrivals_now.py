"""発表が5分おきになってからの通知が、発走の何分前の発表を使ったかを、1件ずつ数える（帯広も入れる）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a22_arrivals_now.py"

- a10 は、直前.json に残った発表の時刻を読む。帯広の通知には 直前.json が無いので、ここでは、通知がその日に取った時系列（時系列オッズ.duckdb）の、取り込んだ時刻までの最後の発表を使う。
- 直前.json がある通知では、2つの数え方が同じ時刻になるかも確かめる。
- オッズの値と結果は見ない。
出力は audit/古いオッズ/data/今の届き方.csv（a19 が、見込みの割合に使う）。
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path

import duckdb

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import a10_odds_cadence as cadence  # noqa: E402
import notify_log  # noqa: E402
import old_odds  # noqa: E402
import pandas as pd  # noqa: E402
import report  # noqa: E402
import write_guard  # noqa: E402

SINCE = "2026-12-26"          # 発表が5分おきになった日
FILE = old_odds.DATA / "今の届き方.csv"
QUERY = 'SELECT DISTINCT "競馬場コード" v, "レース番号" r, "発表月日時分" a FROM o1 WHERE "データ区分" = \'1\''


@cache
def announced(day: str) -> Mapping[tuple[str, int], list[int]]:
    """その日の通知が取った時系列の、（場, レース番号）ごとの発表の時刻（その日の 0 時からの分）。"""
    path = cadence.NOTIFY / day / "時系列オッズ.duckdb"
    if not path.exists():
        return {}
    with duckdb.connect(str(path), read_only=True) as con:
        rows = con.execute(QUERY).fetchall()
    out: dict[tuple[str, int], list[int]] = {}
    for venue, race, at in rows:
        if at[:4] == day[5:7] + day[8:]:
            out.setdefault((venue, int(race)), []).append(int(at[4:6]) * 60 + int(at[6:8]))
    return out


def newest(times: Sequence[int], fetched: float) -> int | None:
    """取り込んだ時刻（分）までの、最後の発表。"""
    return max((at for at in times if at <= fetched), default=None)


def in_json(day: str, race_id: str) -> int | None:
    """直前.json に残った、使った発表の時刻（分）。無ければ None。"""
    path = cadence.NOTIFY / day / f"{race_id}.直前.json"
    text = str(json.loads(path.read_text(encoding="utf-8")).get("オッズの発表月日時分") or "") if path.exists() else ""
    return int(text[4:6]) * 60 + int(text[6:]) if len(text) == 8 else None


def used() -> pd.DataFrame:
    """通知1件ごとの（日・場・レース番号・発走の何分前の発表を使ったか・直前.json で数えた値）。"""
    rows = []
    for day, notice in notify_log.all_days():
        if day < SINCE or not (notice.race_id and notice.fetched):
            continue
        venue, race = notice.race_id[8:10], int(notice.race_id[14:16])
        at, saved = newest(announced(day).get((venue, race), []), notice.extra.get("series", notice.fetched) / 60), in_json(day, notice.race_id)
        if at is not None:
            rows.append((day, report.VENUE.get(venue, venue), race, notice.post / 60 - at, None if saved is None else notice.post / 60 - saved))
    return pd.DataFrame(rows, columns=["日", "場", "レース", "発走の何分前", "直前.json"])


def main() -> None:
    write_guard.install(old_odds.OUT)
    table = used()
    table.to_csv(FILE, index=False, encoding="utf-8-sig")
    both = table.dropna(subset=["直前.json"])
    print(f"通知 {len(table)} 件（うち 直前.json にも時刻がある {len(both)} 件。2つの数え方が違うもの {int((both['発走の何分前'] != both['直前.json']).sum())} 件）")
    print(table.groupby("場")["発走の何分前"].agg(["size", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
