"""オッズを残す動きを、通知の流れとは別の糸（スレッド）で、その日の最後の分まで続ける。"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Protocol

from 発走前の通知.scheduled_race import ScheduledRace

#: 1回に眠る長さの上限。この間隔でレースの一覧を見直し、発走時刻の変更を拾う。
MAX_NAP = timedelta(minutes=1)


def _stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Snapshots(Protocol):
    """いつ・どのレースを取るかを決めるもの（``OddsSnapshots``）。"""

    def step(self, races: Sequence[ScheduledRace]) -> timedelta | None: ...


class OddsSnapshotWatch:
    """``start`` は、見張りの糸を始めてすぐ戻る。糸は、取る分が無くなるか ``stop`` を呼ぶまで続き、通知が終われば一緒に終わる（daemon）。

    通知の流れの中で取らないのは、朝の全レースの予想（50 分ほど）や1レースの予想（1〜3 分）の間に、30 分前・20 分前が来るため。
    ``races`` は、いまのレースの一覧を返す関数（通知が読み直した一覧をそのまま見る。この糸は元DB を開かない）。
    糸の中で何が起きても、通知は止めない（記録に1行残して、オッズの記録だけをやめる）。
    """

    def __init__(self, snapshots: Snapshots, *, max_nap: timedelta = MAX_NAP, log: Callable[[str], None] = _stderr) -> None:
        self._snapshots = snapshots
        self._max_nap = max_nap
        self._log = log
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, races: Callable[[], Sequence[ScheduledRace]]) -> None:
        self._thread = threading.Thread(target=self._run, args=(races,), name="オッズの記録", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()

    def join(self, seconds: float) -> bool:
        """終わるまで待つ。``seconds`` 秒のうちに終われば True（始めていなくても True）。"""
        if self._thread is None:
            return True
        self._thread.join(seconds)
        return not self._thread.is_alive()

    def _run(self, races: Callable[[], Sequence[ScheduledRace]]) -> None:
        try:
            while not self._stopped.is_set():
                nap = self._snapshots.step(races())
                if nap is None:
                    return
                self._stopped.wait(min(nap, self._max_nap).total_seconds())
        except Exception as error:  # noqa: BLE001 — オッズの記録が止まっても、通知は続ける
            self._log(f"オッズの記録（30 分前・20 分前）が止まりました（通知は続けます）。{error}")
