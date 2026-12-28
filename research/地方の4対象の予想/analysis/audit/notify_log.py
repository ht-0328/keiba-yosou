"""発走前の通知の進み具合の記録（logs/進み具合-地方-<日>.log）から、レースごとの時刻を拾う部品（読むだけ）。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import base

LOGS = base.PROJECT / "reports" / "発走前の通知" / "logs"
LINE = re.compile(r"^(\d\d):(\d\d):(\d\d) (.*)$")
START = re.compile(r"^(.+?)（(\d\d):(\d\d) 発走）: 速報を取り込んで予想します")
FETCHED = re.compile(r"^速報 0B30（(\d{16})）が終わりました")
SERIES = re.compile(r"^時系列オッズ 0B41（(\d{16})）が終わりました")
DONE = re.compile(r"^(\d{16}) の予想（(.+?)）が終わりました（(\d+) 秒）")
POSTED = re.compile(r"^(.+?)（(\d\d):(\d\d) 発走）: 投稿しました")


@dataclass
class Notice:
    """1レースの通知の時刻（その日の 0 時からの秒）。"""

    race_id: str = ""
    title: str = ""
    post: int = 0
    started: int | None = None
    fetched: int | None = None
    predicted: int | None = None
    posted: int | None = None
    extra: dict[str, int] = field(default_factory=dict)


def read(path: Path) -> list[Notice]:
    """1日ぶんの記録。予想を始めた行ごとに1件（同じレースをやり直したときは2件になる）。"""
    out: list[Notice] = []
    now: Notice | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        found = LINE.match(line)
        if not found:
            continue
        at = int(found[1]) * 3600 + int(found[2]) * 60 + int(found[3])
        body = found[4]
        if start := START.match(body):
            now = Notice(title=start[1], post=(int(start[2]) * 60 + int(start[3])) * 60, started=at)
            out.append(now)
        elif now is None:
            continue
        elif got := FETCHED.match(body):
            now.race_id, now.fetched = got[1], at
        elif got := SERIES.match(body):
            now.race_id = now.race_id or got[1]
            now.extra["series"] = at
        elif got := DONE.match(body):
            now.race_id, now.predicted = now.race_id or got[1], at
            now.extra[got[2]] = int(got[3])
        elif (got := POSTED.match(body)) and got[1] == now.title:
            now.posted = at
    return out


def all_days() -> list[tuple[str, Notice]]:
    return [(path.stem[-10:], notice) for path in sorted(LOGS.glob("進み具合-地方-*.log")) for notice in read(path)]
