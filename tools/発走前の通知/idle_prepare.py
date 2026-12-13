"""通知の合間の準備: 朝の全レースの予想で見立てを作れなかったレースを、次の通知まで時間のあるときに1レースずつ予想しておく。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from 発走前の通知.day_notifier_protocols import Prepared, Runner
from 発走前の通知.scheduled_race import ScheduledRace

#: 1レースの予想にかかると見る長さの、初めの値（見立てをまだ作っていないレースは 2〜3分かかる）。
DEFAULT_ROOM = timedelta(minutes=4)
#: その日にいちばん長くかかった予想に掛ける余裕（次の1レースを始めてよいかを決めるときに見る長さ）。
ROOM_RATE = 1.5


class IdlePrepare:
    """``step`` は、次の通知の取り込みまでに1レースの予想が終わる時間があり、見立て（``Prepared``）の無いレースが残っていれば、
    発走のいちばん早い1レースを予想して True（呼ぶ側はレースを選び直す）。時間が無いか、残っていなければ何もせず False。

    朝の全レースの予想は最初の通知の前で打ち切るので、残ったレースは通知のときに見立てから作ることになり、予想が倍ほどかかる
    （投稿が1分ほど遅く届く）。通知と通知の間の空いた時間に作っておけば、通知のときは見立てを読むだけで済む。
    1レースは1回だけ試す（予想できないレースや失敗したレースをくり返さない）。失敗しても記録に残すだけで、通知は続ける。
    予想にかかると見る長さは、初めは ``room``。その日にいちばん長くかかった予想の ``ROOM_RATE`` 倍のほうが長ければ、そちらにする
    （電池で動いている日など予想が遅い日に、次の通知へ食い込まないため）。

    例: 次の通知の取り込みが 10:20、今が 10:02 で、見立ての無いレースが 3R・4R なら、3R を予想して True。今が 10:17 なら何もせず False。
    """

    def __init__(self, runner: Runner, prepared: Prepared, *, room: timedelta = DEFAULT_ROOM,
                 now: Callable[[], datetime] = datetime.now, log: Callable[[str], None] = print) -> None:
        self._runner = runner
        self._prepared = prepared
        self._room = room
        self._now = now
        self._log = log
        #: 先に予想してみたレース（うまくいったかどうかに関わらず、2回目は試さない）。
        self._tried: set[str] = set()

    def step(self, races: list[ScheduledRace], done: set[str], next_due: datetime) -> bool:
        """``races`` はその日のレース、``done`` は通知を済ませたレースの rid、``next_due`` は次の通知の取り込みを始める時刻。"""
        started = self._now()
        if started + self._room > next_due:
            return False
        race = self._pick(races, done)
        if race is None:
            return False
        self._tried.add(race.rid)
        self._log(f"{race.label}: 次の通知まで時間があるので、先に予想して見立てを作っておきます")
        try:
            self._runner.run_race(race.rid, race.day)
        except Exception as error:  # noqa: BLE001 — 先に作れなくても、そのレースの通知のときに予想する
            self._log(f"{race.label}: 先の予想に失敗しました（通知のときに予想します）。{error}")
        self._room = max(self._room, (self._now() - started) * ROOM_RATE)
        return True

    def _pick(self, races: list[ScheduledRace], done: set[str]) -> ScheduledRace | None:
        """まだ通知していない・まだ試していない・見立ての無いレースのうち、発走のいちばん早いもの（無ければ None）。"""
        waiting = [race for race in races
                   if race.rid not in done and race.rid not in self._tried and not self._prepared.exists(race.rid)]
        return min(waiting, key=lambda race: (race.post, race.rid)) if waiting else None
