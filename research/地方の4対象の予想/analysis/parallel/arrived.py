"""買う時刻（発走の 10 分前・8 分前）までに手元に届いていた、いちばん新しいオッズの発表を、レースごとに調べる部品。読むだけ（NV-Link も元DB も使わない）。

発表は、提供元が出してから手元に届くまでに何分かかかる。決めた方式の K14・K12 は「発走 14 分前・12 分前までに発表された分」で、発表が遅れて届く日は、
買う時刻にまだ届いていない分を使ってしまう。ここで調べるのは、実際に届いていた分。

決め方（上から順に使う）:
1. 通知の記録: 地方の通知が発走 10 分前に実際に使った発表（直前.json の「オッズの発表月日時分」）。ばんえいの通知には無い。
2. オッズの記録: 記録・通知が取った分の写し・NV-Link の置き場のうち、取った時刻が「買う時刻 + 60 秒」までの分の中で、いちばん新しい発表（単勝・複勝・枠連のレコード）。
3. どちらも無ければ「分からない」。
8 分前の版は、1 と 2 の新しいほうを使う（10 分前に届いていた分は、8 分前にも届いている）。
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

import places

sys.path.insert(0, str(places.HERE.parent / "pools"))

import base  # noqa: E402
import raw_odds  # noqa: E402
from pool_slip import OddsSlip  # noqa: E402

NOTICE, SHELF, UNKNOWN = "通知の記録", "オッズの記録", "分からない"
#: 買う時刻（発走の何分前か）→ そのとき使う、決めた方式の形（K14・K12 のモデルと線）。
MODEL_OF = {10: base.MAIN_MINUTES, 8: base.LATE_MINUTES}
#: 方式の名前の後ろに付ける印と、決めた方式の届いた分の版の名前。
SUFFIX = "（届いた分）"
METHOD = places.MAIN_METHOD + SUFFIX
#: 取った時刻が、買う時刻をこの秒数だけ過ぎていても、買う時刻に届いていたと見る。通知は買う時刻ちょうどに取り始め、オッズを取り終えるのは
#: その 20〜50 秒あとになる（通知の進み具合の記録で数えた。30 秒にすると、通知が実際に使った分の約3割を「分からない」にしてしまう）。
SLACK_SECONDS = 60
#: 通知が買い目を作り始める時刻（発走の何分前か）。通知の記録の発表は、この時刻には届いていた。
NOTICE_MINUTES = 10
#: 通知の記録の置き場と、発表の時刻の入っている項目。単勝・複勝・枠連のレコードの種別。
NOTIFY, KEY, WIN_RECORD = base.PROJECT / "reports" / "発走前の通知", "オッズの発表月日時分", "O1"
DAY = 1440
#: 届いていた発表が分からないレースの、理由の書き出し（成績の表が、この書き出しで数える）。
LOST = "届いた分が分からない"
#: 付表（レースごとの、届いていた発表。足すだけ）と、これから判断するレースの表（arrived_find.py が書き、arrived_mode.py が読む）と、判断を作れなかった組の記録。
SHEET, TABLE, FAILURES = places.OUT / "届いた発表.csv", places.WORK / "届いた分.parquet", places.WORK / "届いた分の失敗.json"
SHEET_COLUMNS = ["開催日", "対象", "race_id", "分前", "出どころ", "発表（0時からの分）", "発表の時刻", "発走の何分前の発表か", "買う時刻より何分前か", "取った時刻",
                 "決めた方式の断面は発走の何分前か", "決めた方式と同じ発表か", "調べた時刻"]
SHEET_NUMBERS = ("分前", "発表（0時からの分）", "発走の何分前の発表か", "買う時刻より何分前か", "決めた方式の断面は発走の何分前か")


def read_sheet(path: Path = SHEET) -> pd.DataFrame:
    """付表。数の列は数にして返す（空の所は NaN）。"""
    if not path.exists():
        return pd.DataFrame(columns=SHEET_COLUMNS)
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return table.assign(**{name: pd.to_numeric(table[name], errors="coerce") for name in SHEET_NUMBERS})


@dataclass(frozen=True)
class Arrival:
    """1つのレース・1つの買う時刻の、届いていた発表。``at`` は発表の時刻（開催日の 0 時からの分）。分からなければ None。"""

    source: str
    at: int | None = None
    taken: datetime | None = None


def minute_of(stamp: object, day: str) -> int | None:
    """発表の月日時分（MMDDHHMM）を、開催日（YYYY-MM-DD）の 0 時からの分にする。前の日の発売の分は負。読めなければ None。"""
    text = str(stamp or "")
    if len(text) != 8 or not text.isdigit():
        return None
    race_day = date.fromisoformat(day)
    try:
        announced = date(race_day.year, int(text[:2]), int(text[2:4]))
    except ValueError:
        return None
    gap = (announced - race_day).days
    if abs(gap) > 180:          # 年をまたぐ前の日の発売
        gap -= 365 * (1 if gap > 0 else -1)
    return gap * DAY + int(text[4:6]) * 60 + int(text[6:8])


def noticed(race_id: str, day: str, folder: Path = NOTIFY) -> int | None:
    """地方の通知が、発走 10 分前に実際に使った発表の時刻。記録が無いか、発表の時刻が書かれていなければ None。"""
    path = folder / "地方" / day / f"{race_id}.直前.json"
    if not path.exists():
        return None
    return minute_of(json.loads(path.read_text(encoding="utf-8")).get(KEY), day)


def shelved(slips: Sequence[OddsSlip], deadline: datetime) -> OddsSlip | None:
    """オッズの記録の断面のうち、``deadline`` までに取ってあった、いちばん新しい発売中の発表。"""
    seen = [slip for slip in slips if slip.spec == WIN_RECORD and slip.kind == raw_odds.MIDDLE and slip.taken <= deadline]
    return max(seen, key=lambda slip: (slip.at, -slip.taken.timestamp())) if seen else None


def deadline_of(day: str, post: int, buy: int) -> datetime:
    """買う時刻に、届いたと見る幅を足した時刻。``post`` は発走（開催日の 0 時からの分）。"""
    return datetime.fromisoformat(day) + timedelta(minutes=post - buy, seconds=SLACK_SECONDS)


def find(race_id: str, day: str, post: int, buy: int, slips: Sequence[OddsSlip], folder: Path = NOTIFY) -> Arrival:
    """そのレースの、買う時刻までに届いていた発表。``slips`` は、そのレースのオッズの記録の全部の断面。

    10 分前は、通知の記録があればそれを使う。8 分前は、通知の記録（10 分前にはもう届いていた分）と、オッズの記録の、新しいほうを使う。
    """
    told = noticed(race_id, day, folder)
    found = shelved(slips, deadline_of(day, post, buy))
    if told is not None and (buy == NOTICE_MINUTES or found is None or found.at <= told):
        return Arrival(NOTICE, told)
    return Arrival(SHELF, found.at, found.taken) if found else Arrival(UNKNOWN)


def record_at(records: Sequence[bytes], at: int) -> tuple[bytes, int] | None:
    """時系列の断面（届いた順）のうち、``at`` の発表（無ければ、それより前でいちばん新しい発表）の（レコード, その発表の時刻）。同じ分なら、あとに届いたほう。"""
    seen = [(minute, record) for record in records if chr(record[2]) == raw_odds.MIDDLE and (minute := raw_odds.minute(record)) is not None and minute <= at]
    if not seen:
        return None
    latest = max(minute for minute, _ in seen)
    return [record for minute, record in seen if minute == latest][-1], latest
