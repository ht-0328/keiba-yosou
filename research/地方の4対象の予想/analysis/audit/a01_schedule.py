"""交流重賞の一覧を、公表されている年間日程（JRA の「地方競馬ダート交流重賞競走一覧」）の開催日と突き合わせる。

    uv run python "research/地方の4対象の予想/analysis/audit/a01_schedule.py"

日程の文字（reports/地方の4対象の予想/audit/公式の日程/<年>.txt）は、公開の PDF を pdftotext で文字にしたもの。2024〜2026 年は、文字にすると崩れるので、公表の一覧を日付と競馬場で書き写したもの。
見るのは開催日の数だけ（PDF の字の形の都合で、レース名は文字にならない）。着順・払戻は読まない。
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base  # noqa: E402

FOLDER = base.REPORTS / "audit" / "公式の日程"
YEARS = range(2020, 2027)
DAY = re.compile(r"(?<!\d)(\d{1,2})月?\s*(\d{1,2})日?\s*[（(]")


def official_days(year: int, folder: Path = FOLDER) -> Counter:
    """その年の、交流重賞の開催日（MM-DD）と、その日の数。"""
    text = (folder / f"{year}.txt").read_text(encoding="utf-8", errors="replace")
    return Counter(f"{int(month):02d}-{int(day):02d}" for month, day in DAY.findall(text) if 1 <= int(month) <= 12 and 1 <= int(day) <= 31)


def compare(official: Counter, ours: Counter) -> dict[str, dict[str, int]]:
    """公式にだけある日・手元にだけある日（数の差）。"""
    return {"公式だけ": dict(official - ours), "手元だけ": dict(ours - official)}


def main() -> None:
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "name", "target", "stage", "starters"])
    graded = races[races["target"] == base.GRADED]
    for year in YEARS:
        part = graded[graded["date"].str[:4] == str(year)]
        official = official_days(year)
        print(f"{year}: 公式 {sum(official.values())}・手元 {len(part)}・区分 {part['stage'].value_counts().to_dict()}・食い違い {compare(official, Counter(part['date'].str[5:]))}")


if __name__ == "__main__":
    main()
