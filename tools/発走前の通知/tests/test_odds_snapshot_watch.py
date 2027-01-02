"""OddsSnapshotWatch（オッズの記録を別の糸で続ける）のテスト。"""

from __future__ import annotations

from datetime import datetime, timedelta

from 発走前の通知.odds_snapshot_watch import OddsSnapshotWatch
from 発走前の通知.scheduled_race import ScheduledRace

RACE = ScheduledRace("2025041905010101", "東京", 1, "", datetime(2025, 4, 19, 10, 0))


class _Snapshots:
    """決めた順に、次まで待つ長さ（か、例外）を返す。"""

    def __init__(self, answers: list[timedelta | None | Exception]) -> None:
        self._answers = list(answers)
        self.seen: list[list[str]] = []

    def step(self, races) -> timedelta | None:
        self.seen.append([race.rid for race in races])
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_取る分が無くなるまで続け_毎回いまのレースの一覧を見る() -> None:
    lists = [[RACE], [], [RACE]]
    snapshots = _Snapshots([timedelta(0), timedelta(milliseconds=5), None])
    watch = OddsSnapshotWatch(snapshots)
    watch.start(lambda: lists.pop(0))
    assert watch.join(5)
    assert snapshots.seen == [[RACE.rid], [], [RACE.rid]]


def test_例外が出ても外に出さず_記録に1行残して終わる() -> None:
    logs: list[str] = []
    watch = OddsSnapshotWatch(_Snapshots([ValueError("一覧が読めない")]), log=logs.append)
    watch.start(lambda: [RACE])
    assert watch.join(5)
    assert len(logs) == 1 and "通知は続けます" in logs[0] and "一覧が読めない" in logs[0]


def test_stopで眠りの途中でも終わる() -> None:
    watch = OddsSnapshotWatch(_Snapshots([timedelta(hours=1)] * 5), max_nap=timedelta(hours=1))
    watch.start(lambda: [RACE])
    assert not watch.join(0.05)
    watch.stop()
    assert watch.join(5)


def test_始めていなければ_待たない() -> None:
    assert OddsSnapshotWatch(_Snapshots([])).join(0)
