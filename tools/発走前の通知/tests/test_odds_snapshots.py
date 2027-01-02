"""OddsSnapshots（発走の 30 分前・20 分前のオッズを、いつ取るか）のテスト。取り込みと時計は差し替える。値は架空。"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

from 発走前の通知.odds_snapshots import OddsSnapshots
from 発走前の通知.scheduled_race import ScheduledRace

RACE1 = ScheduledRace("2025041905010101", "東京", 1, "", datetime(2025, 4, 19, 10, 0))
RACE2 = ScheduledRace("2025041905010102", "東京", 2, "", datetime(2025, 4, 19, 10, 10))


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now


class _Fetcher:
    """取った rid と時刻を覚える。``fail`` は例外、``empty`` は発表なし。"""

    def __init__(self, clock: _Clock, fail: bool = False, empty: bool = False) -> None:
        self.calls: list[tuple[str, str]] = []
        self._clock = clock
        self._fail = fail
        self._empty = empty

    def fetch(self, rid: str, target: Path, log_path: Path) -> bool:
        self.calls.append((rid, f"{self._clock.now:%H:%M:%S}"))
        if self._fail:
            raise RuntimeError("JV-Link につながりません")
        if self._empty:
            return False
        target.write_bytes(b"O1")
        return True


def _run(snapshots: OddsSnapshots, clock: _Clock, races: list[ScheduledRace], until: datetime) -> None:
    """``until`` まで、言われた長さだけ時計を進めながら動かす。"""
    while clock.now < until:
        nap = snapshots.step(races)
        if nap is None:
            return
        clock.now += nap


def _snapshots(clock: _Clock, fetcher: _Fetcher, folder: Path) -> OddsSnapshots:
    return OddsSnapshots(fetcher, notice_minutes=10, folder=folder / "記録", log_folder=folder / "logs", now=clock)


def _takes(folder: Path) -> list[dict[str, str]]:
    with (folder / "記録" / "20250419" / "takes.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_発走の30分前と20分前に1回ずつ取り_元の記録と一覧を残す(tmp_path: Path) -> None:
    clock = _Clock(datetime(2025, 4, 19, 8, 30))
    fetcher = _Fetcher(clock)
    _run(_snapshots(clock, fetcher, tmp_path), clock, [RACE1], datetime(2025, 4, 19, 10, 0))
    assert fetcher.calls == [(RACE1.rid, "09:30:00"), (RACE1.rid, "09:40:00")]
    names = sorted(path.name for path in (tmp_path / "記録" / "20250419").iterdir())
    assert names == [f"0B30-{RACE1.rid}-20分前.rtd", f"0B30-{RACE1.rid}-30分前.rtd", "takes.csv"]
    assert [(row["key"], row["minutes_before"], row["post"], row["result"]) for row in _takes(tmp_path)] == [
        (RACE1.rid, "30", "2025-04-19 10:00", "残した"), (RACE1.rid, "20", "2025-04-19 10:00", "残した"),
    ]


def test_ほかのレースの通知の取り込みと同じ時刻なら_始まってから30秒あとに取る(tmp_path: Path) -> None:
    # 2R の 20 分前（9:50）は、1R の通知の取り込み（9:50）と同じ時刻
    clock = _Clock(datetime(2025, 4, 19, 9, 45))
    fetcher = _Fetcher(clock)
    _run(_snapshots(clock, fetcher, tmp_path), clock, [RACE1, RACE2], datetime(2025, 4, 19, 10, 0))
    assert fetcher.calls == [(RACE2.rid, "09:50:30")]


def test_通知の取り込みの前60秒は始めず_あけてから取る(tmp_path: Path) -> None:
    clock = _Clock(datetime(2025, 4, 19, 9, 49, 10))           # 1R の通知の取り込みまで 50 秒。1R の 20 分前（9:40）はもう遅い
    fetcher = _Fetcher(clock)
    late = ScheduledRace("2025041905010103", "東京", 3, "", datetime(2025, 4, 19, 10, 9))     # 20 分前は 9:49
    _run(_snapshots(clock, fetcher, tmp_path), clock, [RACE1, late], datetime(2025, 4, 19, 9, 55))
    assert fetcher.calls == [(late.rid, "09:50:30")]


def test_5分より遅れた分は取らず_取る分が無くなれば終わる(tmp_path: Path) -> None:
    clock = _Clock(datetime(2025, 4, 19, 9, 45))               # 1R の 30 分前は 15 分、20 分前は 5 分の遅れ
    fetcher = _Fetcher(clock)
    assert _snapshots(clock, fetcher, tmp_path).step([RACE1]) is None
    assert fetcher.calls == []


def test_取れなくても止まらず_くり返さずに_一覧と記録に残す(tmp_path: Path) -> None:
    clock = _Clock(datetime(2025, 4, 19, 9, 30))
    fetcher = _Fetcher(clock, fail=True)
    _run(_snapshots(clock, fetcher, tmp_path), clock, [RACE1], datetime(2025, 4, 19, 10, 0))
    assert [call[1] for call in fetcher.calls] == ["09:30:00", "09:40:00"]
    assert [row["result"] for row in _takes(tmp_path)] == ["失敗", "失敗"]
    assert "JV-Link につながりません" in (tmp_path / "logs" / "オッズの記録-2025-04-19.log").read_text(encoding="utf-8")


def test_発表がまだ無ければ_該当なしと残す(tmp_path: Path) -> None:
    clock = _Clock(datetime(2025, 4, 19, 9, 30))
    _run(_snapshots(clock, _Fetcher(clock, empty=True), tmp_path), clock, [RACE1], datetime(2025, 4, 19, 9, 31))
    assert [row["result"] for row in _takes(tmp_path)] == ["該当なし"]


def test_通知を起動し直しても_前に取った分を上書きしない(tmp_path: Path) -> None:
    clock = _Clock(datetime(2025, 4, 19, 9, 30))
    _run(_snapshots(clock, _Fetcher(clock), tmp_path), clock, [RACE1], datetime(2025, 4, 19, 9, 31))
    again = _Fetcher(clock)
    clock.now = datetime(2025, 4, 19, 9, 32)
    _run(_snapshots(clock, again, tmp_path), clock, [RACE1], datetime(2025, 4, 19, 9, 39))
    assert again.calls == []
    assert len(_takes(tmp_path)) == 1


def test_発走が遅れたら_新しい時刻から数える(tmp_path: Path) -> None:
    clock = _Clock(datetime(2025, 4, 19, 9, 29))
    fetcher = _Fetcher(clock)
    snapshots = _snapshots(clock, fetcher, tmp_path)
    assert snapshots.step([RACE1]) == timedelta(minutes=1)
    delayed = ScheduledRace(RACE1.rid, "東京", 1, "", datetime(2025, 4, 19, 10, 15))
    assert snapshots.step([delayed]) == timedelta(minutes=16)   # 30 分前は 9:45
    assert fetcher.calls == []
