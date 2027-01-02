"""中央のレースの、発走の 30 分前と 20 分前の全券種のオッズを残す。いつ・どのレースを取るかを決める。"""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

from 発走前の通知.folders import LOG_FOLDER, ODDS_SNAPSHOT_FOLDER
from 発走前の通知.odds_snapshot_plan import OddsSnapshotPlan
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.store_fetcher import RACE_DATASPEC

#: 発走の何分前のオッズを残すか。10 分前の分は、通知の取り込みが元DB に残している。
SNAPSHOT_MINUTES: tuple[int, ...] = (30, 20)
#: 取る時刻からこれより遅れたら、その分は取らない（30 分前・20 分前のオッズと呼べなくなる）。
GRACE = timedelta(minutes=5)
#: 通知の取り込みの前に空ける長さ。この間は始めない（時間切れで止めるまでの 30 秒より長くして、通知の取り込みを待たせない）。
NOTICE_ROOM = timedelta(seconds=60)
#: 通知の取り込みが始まる時刻から、これだけたつまでは始めない（同じ時刻に始まる通知に、JV-Link の順番を譲る）。
NOTICE_START = timedelta(seconds=30)
#: 取った回の一覧の列。
_COLUMNS = ("started", "finished", "dataspec", "key", "minutes_before", "post", "result")
#: 取った回の一覧のファイル名と、jvstore の出力を残す記録の名前の頭。
TAKES_FILE, LOG_NAME = "takes.csv", "オッズの記録-"
SAVED, EMPTY, FAILED = "残した", "該当なし", "失敗"


class Fetcher(Protocol):
    """1回分を取るもの（``OddsSnapshotFetcher``）。発表が無ければ False、取れなければ例外。"""

    def fetch(self, rid: str, target: Path, log_path: Path) -> bool: ...


class OddsSnapshots:
    """``step`` は、いま取る番の1回分を取り、次に見るまで待つ長さを返す（もう取る分が無ければ None）。

    予想・印・買い目には使わない。あとから「いつ、どの券種に票が入ったか」を調べるための記録だけを残す。
    置き場所は ``reports/中央のオッズの記録/<開催日>/0B30-<rid>-30分前.rtd``（元の記録のまま）と、取った回の一覧 ``takes.csv``。

    通知の邪魔をしない決まり:
    - 通知の取り込み（発走の ``notice_minutes`` 分前）の前 60 秒と、始まってから 30 秒は始めない。その間が取る時刻なら、あけてから取る。
    - 1回は1度だけ試す。失敗しても一覧に残すだけで、くり返さない。5 分より遅れた分は取らない。

    例: 10:20 発走のレースの 20 分前は 10:00。10:10 発走のレースの通知の取り込みも 10:00 に始まるので、10:00:30 に取る。
    """

    def __init__(self, fetcher: Fetcher, *, notice_minutes: int, folder: Path = ODDS_SNAPSHOT_FOLDER, log_folder: Path = LOG_FOLDER,
                 minutes: tuple[int, ...] = SNAPSHOT_MINUTES, now: Callable[[], datetime] = datetime.now) -> None:
        self._fetcher = fetcher
        self._notice_minutes = notice_minutes
        self._folder = folder
        self._log_folder = log_folder
        self._minutes = minutes
        self._now = now
        #: もう試した分（うまくいったかどうかに関わらず、2回目は試さない）。
        self._tried: set[tuple[str, int]] = set()

    def step(self, races: Sequence[ScheduledRace]) -> timedelta | None:
        now = self._now()
        waiting = [plan for plan in self._plans(races) if plan.key not in self._tried and now < plan.at + GRACE]
        if not waiting:
            return None
        plan = min(waiting, key=lambda each: (each.at, each.race.rid))
        if now < plan.at:
            return plan.at - now
        free = self._free_at(races, now)
        if free > now:
            return free - now
        self._tried.add(plan.key)
        if not self.path(plan).exists():       # 通知を起動し直したときに、前に取った分を上書きしない
            self._take(plan)
        return timedelta(0)

    def path(self, plan: OddsSnapshotPlan) -> Path:
        return self._day_folder(plan) / f"{RACE_DATASPEC}-{plan.race.rid}-{plan.minutes}分前.rtd"

    def _plans(self, races: Sequence[ScheduledRace]) -> list[OddsSnapshotPlan]:
        return [OddsSnapshotPlan(race, minutes) for race in races for minutes in self._minutes]

    def _free_at(self, races: Sequence[ScheduledRace], now: datetime) -> datetime:
        """始めてよい時刻。通知の取り込みの前後に当たっていなければ、いま。"""
        dues = [race.due_at(self._notice_minutes) for race in races]
        return max((due + NOTICE_START for due in dues if due - NOTICE_ROOM < now < due + NOTICE_START), default=now)

    def _take(self, plan: OddsSnapshotPlan) -> None:
        started = self._now()
        log_path = self._log_folder / f"{LOG_NAME}{plan.race.day}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._day_folder(plan).mkdir(parents=True, exist_ok=True)
        try:
            result = SAVED if self._fetcher.fetch(plan.race.rid, self.path(plan), log_path) else EMPTY
        except Exception as error:  # noqa: BLE001 — 取れなくても、残りの記録と通知は続ける
            result = FAILED
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"{plan.race.label} の {plan.minutes} 分前のオッズを残せませんでした。{error}\n")
        self._note(plan, started, result)

    def _note(self, plan: OddsSnapshotPlan, started: datetime, result: str) -> None:
        path = self._day_folder(plan) / TAKES_FILE
        new = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(_COLUMNS)
            writer.writerow([f"{started:%Y-%m-%d %H:%M:%S}", f"{self._now():%Y-%m-%d %H:%M:%S}", RACE_DATASPEC, plan.race.rid, plan.minutes,
                             f"{plan.race.post:%Y-%m-%d %H:%M}", result])

    def _day_folder(self, plan: OddsSnapshotPlan) -> Path:
        return self._folder / plan.race.day.replace("-", "")
