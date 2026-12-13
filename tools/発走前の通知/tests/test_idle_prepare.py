"""IdlePrepare（通知の合間の準備）のテスト。予想・見立て・時計は全部差し替える。値は架空。"""

from __future__ import annotations

from datetime import datetime, timedelta

from 発走前の通知.idle_prepare import IdlePrepare
from 発走前の通知.scheduled_race import ScheduledRace

RACE1 = ScheduledRace("2025041905010101", "東京", 1, "", datetime(2025, 4, 19, 10, 0))
RACE2 = ScheduledRace("2025041905010102", "東京", 2, "", datetime(2025, 4, 19, 10, 30))
RACE3 = ScheduledRace("2025041905010103", "東京", 3, "", datetime(2025, 4, 19, 11, 0))
#: 次の通知の取り込みを始める時刻（2R の発走 10:30 の 10分前）。
NEXT_DUE = datetime(2025, 4, 19, 10, 20)


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start


class _Views:
    """見立てのあるレースの rid の集まり。"""

    def __init__(self, saved: set[str]) -> None:
        self.saved = saved

    def exists(self, race_id: str) -> bool:
        return race_id in self.saved


class _Runner:
    """予想したことにして、見立てを作る。``fail`` のレースは失敗、``takes`` は1レースの予想で時計を進める長さ。"""

    def __init__(self, views: _Views, clock: _Clock, *, fail: str = "", takes: timedelta = timedelta(0)) -> None:
        self._views = views
        self._clock = clock
        self._fail = fail
        self._takes = takes
        self.calls: list[str] = []

    def run_race(self, rid: str, day: str) -> None:
        self.calls.append(f"run_race {rid} {day}")
        self._clock.now += self._takes
        if rid == self._fail:
            raise RuntimeError("予想できません")
        self._views.saved.add(rid)


def _prepare(views: _Views, clock: _Clock, runner: _Runner, logs: list[str] | None = None) -> IdlePrepare:
    return IdlePrepare(runner, views, room=timedelta(minutes=4), now=lambda: clock.now, log=(logs if logs is not None else []).append)


def test_時間があれば_見立ての無いレースのうち発走の早い1レースを予想する() -> None:
    views, clock = _Views({RACE1.rid}), _Clock(datetime(2025, 4, 19, 10, 2))
    runner, logs = _Runner(views, clock), []
    prepare = _prepare(views, clock, runner, logs)
    assert prepare.step([RACE1, RACE2, RACE3], set(), NEXT_DUE) is True
    assert runner.calls == [f"run_race {RACE2.rid} 2025-04-19"]
    assert "東京 2R（10:30 発走）: 次の通知まで時間があるので、先に予想して見立てを作っておきます" in logs
    # 2回目は残りの 3R、3回目は残りが無いので何もしない
    assert prepare.step([RACE1, RACE2, RACE3], set(), NEXT_DUE) is True
    assert prepare.step([RACE1, RACE2, RACE3], set(), NEXT_DUE) is False
    assert runner.calls == [f"run_race {RACE2.rid} 2025-04-19", f"run_race {RACE3.rid} 2025-04-19"]


def test_次の通知の取り込みまで4分を切っていたら始めない() -> None:
    views, clock = _Views(set()), _Clock(datetime(2025, 4, 19, 10, 16, 1))
    runner = _Runner(views, clock)
    assert _prepare(views, clock, runner).step([RACE2, RACE3], set(), NEXT_DUE) is False
    assert runner.calls == []


def test_通知を済ませたレースと_見立てのあるレースは予想しない() -> None:
    views, clock = _Views({RACE3.rid}), _Clock(datetime(2025, 4, 19, 10, 2))
    runner = _Runner(views, clock)
    assert _prepare(views, clock, runner).step([RACE1, RACE2, RACE3], {RACE1.rid, RACE2.rid}, NEXT_DUE) is False
    assert runner.calls == []


def test_失敗したレースは記録に残して_くり返さない() -> None:
    views, clock = _Views({RACE1.rid}), _Clock(datetime(2025, 4, 19, 10, 2))
    runner, logs = _Runner(views, clock, fail=RACE2.rid), []
    prepare = _prepare(views, clock, runner, logs)
    assert prepare.step([RACE1, RACE2], set(), NEXT_DUE) is True
    assert any("先の予想に失敗しました（通知のときに予想します）" in line for line in logs)
    assert prepare.step([RACE1, RACE2], set(), NEXT_DUE) is False
    assert runner.calls == [f"run_race {RACE2.rid} 2025-04-19"]


def test_予想が長くかかった日は_その1倍半の時間が無ければ次を始めない() -> None:
    views, clock = _Views(set()), _Clock(datetime(2025, 4, 19, 10, 0))
    runner = _Runner(views, clock, takes=timedelta(minutes=6))
    prepare = _prepare(views, clock, runner)
    # 10:00 に始めて 6分かかった（10:06）。次は 6分の1倍半 = 9分を見るので、10:20 まで 14分あれば始め、8分しかなければ始めない
    assert prepare.step([RACE2, RACE3], set(), NEXT_DUE) is True
    assert prepare.step([RACE2, RACE3], set(), datetime(2025, 4, 19, 10, 14)) is False
    assert prepare.step([RACE2, RACE3], set(), NEXT_DUE) is True
    assert runner.calls == [f"run_race {RACE2.rid} 2025-04-19", f"run_race {RACE3.rid} 2025-04-19"]
