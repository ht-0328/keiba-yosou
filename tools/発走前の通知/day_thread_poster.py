"""その日の通知を、チャンネルに1日1つ作るスレッドの中に投稿する。"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from 発走前の通知.day_thread_store import DayThreadStore
from 発走前の通知.discord_bot import DiscordBot
from 発走前の通知.discord_webhook import DiscordWebhook

#: 曜日の字（``date.weekday()`` の順）。
_WEEKDAYS = "月火水木金土日"
#: スレッドを作れない・スレッドに出せないときに受ける失敗（そのときはチャンネルにそのまま出す）。
_FAILURES = (RuntimeError, OSError, KeyError, ValueError)


def _stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class DayThreadPoster:
    """投稿のたびに、その日（投稿する時の日付）のスレッドを確かめて、その中に出す。スレッドの名前は ``12/29（火）地方競馬`` の形で、
    その日の最初の投稿のときにボットが作り、``store`` に覚える（起動し直しても同じスレッドに続ける）。中央と地方は ``kind`` で別のスレッドになる。

    スレッドの中の投稿は、参加している人にしか知らせが届かないので、作ったときに ``members`` の人を参加させる（空なら、サーバーの持ち主）。
    スレッドを作れなかった日と、スレッドへの投稿に失敗した投稿は、これまでどおりチャンネルにそのまま出す（通知を止めない）。
    """

    def __init__(self, webhook: DiscordWebhook, bot: DiscordBot, store: DayThreadStore, kind: str, *, members: Sequence[str] = (),
                 today: Callable[[], date] = date.today, log: Callable[[str], None] = _stderr) -> None:
        self._webhook = webhook
        self._bot = bot
        self._store = store
        self._kind = kind
        self._members = tuple(members)
        self._today = today
        self._log = log
        self._day = ""
        self._thread_id: str | None = None
        self._gave_up = False

    def post(self, text: str, attachments: Sequence[Path] = ()) -> None:
        thread_id = self._thread()
        if thread_id is not None and self._posted_in(thread_id, text, attachments):
            return
        self._webhook.post(text, attachments)

    def _posted_in(self, thread_id: str, text: str, attachments: Sequence[Path]) -> bool:
        try:
            self._webhook.in_thread(thread_id).post(text, attachments)
        except _FAILURES as error:
            self._log(f"スレッドに投稿できなかったので、チャンネルにそのまま出します。{type(error).__name__}: {error}")
            return False
        return True

    def _thread(self) -> str | None:
        """その日のスレッドの ID。作れなかった日は None（その日は作り直さない。同じ名前のスレッドをいくつも作らないため）。"""
        today = self._today()
        day = today.isoformat()
        if day != self._day:
            self._day, self._thread_id, self._gave_up = day, self._store.load(day, self._kind), False
        if self._thread_id is None and not self._gave_up:
            try:
                self._thread_id = self._start(today)
            except _FAILURES as error:
                self._gave_up = True
                self._log(f"{day} のスレッドを作れなかったので、今日はチャンネルにそのまま出します。{type(error).__name__}: {error}")
        return self._thread_id

    def _start(self, today: date) -> str:
        channel_id, guild_id = self._webhook.place()
        name = f"{today.month}/{today.day}（{_WEEKDAYS[today.weekday()]}）{self._kind}"
        thread_id = self._bot.start_thread(channel_id, name)
        self._store.save(today.isoformat(), self._kind, thread_id, name)
        self._log(f"スレッド「{name}」を作りました。今日の通知はこの中に出します。")
        self._invite(thread_id, guild_id)
        return thread_id

    def _invite(self, thread_id: str, guild_id: str) -> None:
        """見る人をスレッドに参加させる。できなくても、スレッドへの投稿は続ける。"""
        try:
            for member in self._members or (self._bot.owner_of(guild_id),):
                self._bot.add_member(thread_id, member)
        except _FAILURES as error:
            self._log(f"スレッドに参加させられませんでした（スレッドの中の投稿の知らせが届かないことがあります）。{type(error).__name__}: {error}")
