"""発走前に、手元に届いている単勝・複勝・枠連のオッズの発表を読む。NV-Link が手元に残した時系列の元ファイル（.rtd）だけを読む。

通知は、予想の前にそのレースの時系列（0B41）を取り直す。その元ファイルに入っている、いちばん新しい発売中の発表が「買う時刻に届いていた発表」になる
（並行記録の「届いた分の版」が、あとから調べているものと同じ）。届いていない発表は、まだファイルに無いので、使いようがない。
過去のレースで確かめるとき（``until``）は、その時刻までの発表だけを見る。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import live_places  # noqa: F401
import base  # noqa: F401  前の研究の部品（raw_odds）の置き場を、検索の順番に足す
import raw_odds

SPEC = "0B41"


@dataclass(frozen=True)
class Arrival:
    race_id: str
    post: int                       # 発走（開催日の 0 時からの分）
    at: int                         # 届いていた発表の時刻（同じ）
    raw: bytes                      # その発表の断面
    records: tuple[bytes, ...]      # その発表までの、全部の断面（届いた順。オッズの動きを見る対象が使う）

    @property
    def minutes_before(self) -> int:
        """発走の何分前の発表か。"""
        return self.post - self.at


def key_of(race_id: str) -> str:
    return race_id[:10] + race_id[14:16]


def file_of(race_id: str, folder: Path | None = None) -> Path:
    key = key_of(race_id)
    return (folder or raw_odds.CACHE) / key[:4] / f"{SPEC}{key}.rtd"


def latest(race_id: str, post: int, records: list[bytes], until: int | None = None) -> Arrival | None:
    """``records``（届いた順）のうち、いちばん新しい発売中の発表。``until`` を渡すと、その時刻までの発表だけを見る。無ければ None。

    発走より後の時刻の発表は見ない。前日発売のあるレースは、前の晩の締めの断面が、開催日の日付と前の晩の時刻（20:51 など）で入っている。
    そのまま「いちばん新しい発表」にすると、前の晩のオッズで判断してしまう（決めた方式の表を作る raw_odds.choose も、発走より後の時刻の断面は選ばない）。
    """
    limit = post if until is None else min(until, post)
    timed = [(raw_odds.minute(record), record) for record in records]
    seen = [(minute, record) for minute, record in timed if minute is not None and minute <= limit]
    middles = [(minute, record) for minute, record in seen if chr(record[2]) == raw_odds.MIDDLE]
    if not middles:
        return None
    newest = max(minute for minute, _ in middles)
    raw = [record for minute, record in middles if minute == newest][-1]          # 同じ分なら、あとに届いたほう
    return Arrival(race_id, post, newest, raw, tuple(record for minute, record in seen if chr(record[2]) == raw_odds.MIDDLE))


def read(race_id: str, post: int, until: int | None = None, folder: Path | None = None) -> Arrival | None:
    """そのレースの、届いている発表。元ファイルが無いか、発売中の発表が1つも無ければ None。"""
    path = file_of(race_id, folder)
    return latest(race_id, post, raw_odds.records(path), until) if path.exists() else None
