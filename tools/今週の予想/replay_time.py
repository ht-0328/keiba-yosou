"""予想の再現の基準時刻を決める。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from 発走前の通知.race_schedule import RaceSchedule


class ReplayTime:
    """``of`` は、基準時刻そのもの（``as_of``）か、発走の何分前か（``before``）のどちらか1つから、基準時刻を決める。
    両方ある・両方無い・発走時刻が分からない・基準時刻が発走より後、のときは ``ValueError``（発走のあとの値を見せないため）。

    例: 15:40 発走のレースで ``before`` が 10分なら 15:30。
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._schedule = RaceSchedule(db_path)

    def of(self, rid: str, as_of: datetime | None, before: timedelta | None) -> datetime:
        if (as_of is None) == (before is None):
            raise ValueError("--as-of（基準時刻）か --minutes-before（発走の何分前か）の、どちらか1つを渡してください")
        post = self._post(rid)
        chosen = as_of if as_of is not None else post - before
        if chosen >= post:
            raise ValueError(f"基準時刻（{chosen:%Y-%m-%d %H:%M}）は、発走（{post:%Y-%m-%d %H:%M}）より前にしてください")
        return chosen

    def _post(self, rid: str) -> datetime:
        day = f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"
        post = next((race.post for race in self._schedule.read(day) if race.rid == rid), None)
        if post is None:
            raise ValueError(f"発走時刻が分かりません（{rid}。平地のレースで、発走時刻が元DB に入っているレースだけ予想し直せる）")
        return post
