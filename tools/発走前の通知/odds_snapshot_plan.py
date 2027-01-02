"""オッズを残す1回分の予定（どのレースの、発走の何分前か）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from 発走前の通知.scheduled_race import ScheduledRace


@dataclass(frozen=True)
class OddsSnapshotPlan:
    race: ScheduledRace
    minutes: int

    @property
    def at(self) -> datetime:
        """取る時刻（発走の ``minutes`` 分前）。"""
        return self.race.due_at(self.minutes)

    @property
    def key(self) -> tuple[str, int]:
        return self.race.rid, self.minutes
