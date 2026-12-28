"""オッズの発表の間隔（何分おきに発表されるか）と、通知が実際に使ったオッズの古さを、日ごとに数える（オッズの値と結果は見ない）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a10_odds_cadence.py"

買う時刻の断面（K14 = 発走 14 分前までの発表）は、「発表は1分おき・届くまで約4分」を前提にしている。
発表の間隔が広がると、発走 10 分前に手元にあるオッズは、その前提より古くなる。その度合いを3つの記録から数える。

1. 通知が実際に使ったオッズ: 直前.json の「オッズの発表月日時分」と、進み具合の記録の発走時刻・取り込みの時刻。
2. 通知がその日に取った時系列（発走前の通知/地方/<日>/時系列オッズ.duckdb）の、発走前 30 分の発表の間隔。
3. あとから取った時系列の元ファイル（0B41）の、発走前 40 分の発表の間隔（月ごと。間引いて読む）。

出力は標準出力と reports/地方の4対象の予想/audit/オッズの発表の間隔.md。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
import notify_log  # noqa: E402
import raw_odds  # noqa: E402

NOTIFY = base.PROJECT / "reports" / "発走前の通知" / "地方"
OUT = base.REPORTS / "audit" / "オッズの発表の間隔.md"
DAY = re.compile(r"\d{4}-\d\d-\d\d")
NEAR, NEAR_FILE = 30, 40          # 発走の何分前からの発表を見るか（通知の時系列・元ファイル）
OLD = 20                          # 「古い」と数える境目（発走の何分前より前の発表か）
SAMPLE_VENUES = {"44": "大井", "54": "高知", "83": "帯広"}
EVERY = 5                         # 元ファイルは、この数に1レースだけ読む
FIRST_MONTH = "2024-01"


def used_by_notifier() -> pd.DataFrame:
    """通知1件ごとの（日・発走の何分前の発表を使ったか・発表から取り込みまでの分）。"""
    rows = []
    for day, notice in notify_log.all_days():
        path = NOTIFY / day / f"{notice.race_id}.直前.json"
        if not (notice.race_id and notice.fetched and path.exists()):
            continue
        text = str(json.loads(path.read_text(encoding="utf-8")).get("オッズの発表月日時分") or "")
        if len(text) != 8 or text[:4] != day[5:7] + day[8:]:
            continue
        announced = int(text[4:6]) * 60 + int(text[6:])
        if announced > notice.fetched / 60:          # あとから作り直した記録
            continue
        rows.append((day, notice.post / 60 - announced, notice.fetched / 60 - announced))
    return pd.DataFrame(rows, columns=["day", "age", "delay"])


def gaps_of(minutes: np.ndarray, near: int, post: int | None = None) -> tuple[float, int] | None:
    """発表時刻の並びから、終わりの ``near`` 分の（間隔のまん中・発表の数）。2つ未満なら None。"""
    last = minutes.max() if post is None else post
    close = np.sort(minutes[(minutes >= last - near) & (minutes <= last)])
    return (float(np.median(np.diff(close))), len(close)) if len(close) >= 2 else None


def notifier_series(day: str) -> list[tuple[float, int]]:
    """通知がその日に取った時系列の、レースごとの（間隔のまん中・発表の数）。"""
    path = NOTIFY / day / "時系列オッズ.duckdb"
    if not path.exists():
        return []
    with duckdb.connect(str(path), read_only=True) as con:
        table = con.execute('SELECT "競馬場コード" v, "レース番号" r, "発表月日時分" a FROM o1 WHERE "データ区分" = \'1\' GROUP BY ALL').df()
    table["m"] = table["a"].str[4:6].astype(int) * 60 + table["a"].str[6:8].astype(int)
    found = (gaps_of(part["m"].to_numpy(), NEAR) for _, part in table.groupby(["v", "r"]))
    return [item for item in found if item]


def file_series(races: pd.DataFrame) -> pd.DataFrame:
    """元ファイルの、レースごとの（月・日・場・間隔のまん中・発表の数・K14 の断面の古さ）。"""
    rows = []
    for race_id, date, venue, post_time in races[["race_id", "date", "venue", "post_time"]].itertuples(index=False, name=None):
        path = raw_odds.CACHE / race_id[:4] / f"0B41{race_id[:10]}{race_id[14:16]}.rtd"
        if not path.exists():
            continue
        post = int(post_time[:2]) * 60 + int(post_time[2:])
        minutes = np.array(sorted({raw_odds.minute(record) for record in raw_odds.records(path) if chr(record[2]) == raw_odds.MIDDLE} - {None}))
        found = gaps_of(minutes, NEAR_FILE, post) if len(minutes) else None
        if not found:
            continue
        before = minutes[minutes <= post - 14]
        rows.append((date[:7], date, venue, *found, post - before.max() if len(before) else np.nan))
    return pd.DataFrame(rows, columns=["month", "date", "venue", "gap", "count", "age14"])


def used_lines(used: pd.DataFrame) -> list[list[object]]:
    return [[day, len(part), f"{part['age'].median():.0f}", f"{part['age'].quantile(.9):.0f}", f"{part['age'].max():.0f}", common.pct((part["age"] <= 15).mean()),
             common.pct((part["age"] > OLD).mean()), f"{part['delay'].median():.1f}"] for day, part in used.groupby("day")]


def series_lines(days: list[str]) -> list[list[object]]:
    rows = []
    for day in days:
        found = notifier_series(day)
        if found:
            rows.append([day, len(found), f"{np.median([gap for gap, _ in found]):.1f}", f"{np.median([count for _, count in found]):.0f}"])
    return rows


def month_lines(table: pd.DataFrame) -> list[list[object]]:
    return [[month, SAMPLE_VENUES[venue], len(part), f"{part['gap'].median():.1f}", f"{part['count'].median():.0f}", f"{part['age14'].median():.0f}", f"{part['age14'].quantile(.9):.0f}"]
            for (month, venue), part in table.groupby(["month", "venue"])]


def main() -> None:
    common.lower_priority()
    used = used_by_notifier()
    days = sorted(path.name for path in NOTIFY.iterdir() if path.is_dir() and DAY.fullmatch(path.name))
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "venue", "post_time"])
    races = races[(races["date"] >= FIRST_MONTH) & races["venue"].isin(list(SAMPLE_VENUES)) & races["post_time"].fillna("").str.fullmatch(r"\d{4}")]
    files = file_series(races.iloc[::EVERY])
    out = ["# オッズの発表の間隔と、通知が実際に使ったオッズの古さ", "",
           "買う時刻の断面（K14 = 発走 14 分前までの発表）は「発表は1分おき・届くまで約4分」を前提にしている。発表の間隔が広がると、発走 10 分前に手元にあるオッズは、その前提より古くなる。", "",
           "## 1. 通知が実際に使ったオッズ（通知は発走 10 分前に始める）", "",
           common.table(["日", "通知", "発走の何分前の発表か（まん中）", "9割点", "最大", "15分前より新しい", f"{OLD}分前より古い", "発表から取り込みまで（分・まん中）"], used_lines(used)), "",
           f"## 2. 通知がその日に取った時系列の、発走前 {NEAR} 分の発表", "",
           common.table(["日", "レース", "発表の間隔（分・まん中）", "発表の数（まん中）"], series_lines(days)), "",
           f"## 3. あとから取った時系列の元ファイルの、発走前 {NEAR_FILE} 分の発表（月ごと・{EVERY} レースに1つ）", "",
           common.table(["月", "場", "レース", "発表の間隔（分・まん中）", "発表の数（まん中）", "K14 の断面は発走の何分前の発表か（まん中）", "9割点"], month_lines(files)), ""]
    OUT.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
