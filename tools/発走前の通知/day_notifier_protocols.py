"""1日の流れ（DayNotifier）の部品のつなぎ目。

中央（RaceSchedule・StoreFetcher・ForecastRunner・RaceMessage・ForecastStore・Win5Job）と
地方（LocalRaceSchedule・StoreFetcher.local()・LocalForecastRunner・LocalRaceMessage・LocalForecastStore）を同じ流れで動かす。
その日の成績（中央は JraDayResults、地方は LocalDayResults）も、同じ1日の終わりの段（DayClosing）で投稿する。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol

from 発走前の通知.race_notice import RaceNotice
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.win5_slot import Win5Slot


class Schedule(Protocol):
    def read(self, day: str) -> list[ScheduledRace]: ...


class ResultFetcher(Protocol):
    """結果（着順・払戻）の速報を取り込むもの。1日の終わりの段（``DayClosing``）が使う。"""

    def fetch_results(self, day: str) -> None: ...


class Fetcher(ResultFetcher, Protocol):
    def sync(self) -> None: ...

    def fetch_day(self, day: str) -> None: ...

    def fetch_race(self, day: str, rid: str) -> None: ...


class Runner(Protocol):
    def run_day(self, day: str, until: datetime | None = None) -> None:
        """朝の全レースの予想。``until`` を過ぎたら残りのレースは予想しない（地方とばんえいは朝に予想しないので使わない）。"""
        ...

    def run_race(self, rid: str, day: str) -> None: ...

    def log_path(self, day: str) -> Path: ...


class Prepared(Protocol):
    """朝の準備で作るもの（中央の見立て。``OwnViewStore``）が、そのレースについてもうあるかを答えるもの。
    通知の合間の準備（``IdlePrepare``）が、先に予想しておくレースを選ぶのに使う。"""

    def exists(self, race_id: str) -> bool: ...


class Message(Protocol):
    def build(self, rid: str) -> RaceNotice: ...


class SavedAt(Protocol):
    def saved_at(self, rid: str) -> datetime | None: ...


class Poster(Protocol):
    def post(self, text: str, attachments: Sequence[Path] = ()) -> None: ...


class Win5(Protocol):
    """WIN5 の段（中央の ``Win5Job``）。``start`` は短い前の段（取り込みと元DB の写し）を済ませて、予想を裏で始める。
    ``finished`` は裏の予想が終わったか、``build`` は終わった予想から文を作る（失敗なら例外）、``cancel`` は裏の予想を止める。"""

    def slot(self, day: str) -> Win5Slot | None: ...

    def start(self, slot: Win5Slot) -> None: ...

    def finished(self) -> bool: ...

    def build(self, slot: Win5Slot) -> RaceNotice: ...

    def cancel(self) -> None: ...


class AutoBuy(Protocol):
    """自動購入の見張り（``AutoBuyWatcher``）。``start`` は、その開催日の見張りを裏で始めてすぐ戻る（始められなければ例外）。"""

    def start(self, day: str) -> None: ...


class OddsWatch(Protocol):
    """発走の 30 分前・20 分前のオッズを残す見張り（``OddsSnapshotWatch``）。``start`` は別の糸で始めてすぐ戻る。``races`` は、いまのレースの一覧を返す。"""

    def start(self, races: Callable[[], Sequence[ScheduledRace]]) -> None: ...

    def stop(self) -> None: ...


class DayResults(Protocol):
    """その日の成績（中央は ``JraDayResults``、地方は ``LocalDayResults``）。``days`` は成績を出せる開催日（``since`` 以上 ``before`` 未満）、
    ``waiting`` は結果のまだ届いていないレースの数、``build`` は成績をファイルに書いて投稿する文を作る（失敗なら例外）。"""

    def days(self, since: str, before: str) -> list[str]: ...

    def waiting(self, day: str) -> int: ...

    def build(self, day: str) -> RaceNotice: ...
