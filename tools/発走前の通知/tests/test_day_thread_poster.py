"""DayThreadPoster（その日のスレッドの中に投稿する）のテスト。Discord には送らず、ウェブフックとボットを作り物に差し替える。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from 発走前の通知.day_thread_poster import DayThreadPoster
from 発走前の通知.day_thread_store import DayThreadStore


class _Webhook:
    """投稿を（スレッドの ID か None, 文）で覚える。``broken`` のスレッドへの投稿は失敗する。"""

    def __init__(self, posts: list | None = None, thread_id: str | None = None, broken: frozenset[str] = frozenset()) -> None:
        self.posts = [] if posts is None else posts
        self._thread_id = thread_id
        self._broken = broken

    def in_thread(self, thread_id: str) -> _Webhook:
        return _Webhook(self.posts, thread_id, self._broken)

    def place(self) -> tuple[str, str]:
        return "チャンネル", "サーバー"

    def post(self, text: str, attachments=()) -> None:
        if self._thread_id in self._broken:
            raise RuntimeError("スレッドが無い")
        self.posts.append((self._thread_id, text))


class _Bot:
    """作ったスレッドと、参加させた人を覚える。``fail`` なら、スレッドを作れない。"""

    def __init__(self, fail: bool = False) -> None:
        self.started: list[tuple[str, str]] = []
        self.members: list[tuple[str, str]] = []
        self._fail = fail

    def start_thread(self, channel_id: str, name: str) -> str:
        if self._fail:
            raise RuntimeError("権限が無い")
        self.started.append((channel_id, name))
        return f"スレッド{len(self.started)}"

    def add_member(self, thread_id: str, user_id: str) -> None:
        self.members.append((thread_id, user_id))

    def owner_of(self, guild_id: str) -> str:
        return f"{guild_id}の持ち主"


class _Clock:
    def __init__(self, today: date) -> None:
        self.today = today

    def __call__(self) -> date:
        return self.today


def _poster(tmp_path: Path, webhook: _Webhook, bot: _Bot, clock: _Clock, **options) -> DayThreadPoster:
    return DayThreadPoster(webhook, bot, DayThreadStore(tmp_path), "地方競馬", today=clock, log=lambda _text: None, **options)


def test_その日の最初の投稿でスレッドを作り_その日の投稿を全部その中に出す(tmp_path: Path) -> None:
    webhook, bot = _Webhook(), _Bot()
    poster = _poster(tmp_path, webhook, bot, _Clock(date(2026, 12, 29)))
    poster.post("1R の通知")
    poster.post("2R の通知")
    assert bot.started == [("チャンネル", "12/29（火）地方競馬")]                    # スレッドは1日に1つ
    assert bot.members == [("スレッド1", "サーバーの持ち主")]                        # 参加させる人を書かなければ、サーバーの持ち主
    assert webhook.posts == [("スレッド1", "1R の通知"), ("スレッド1", "2R の通知")]


def test_起動し直しても_覚えているスレッドに続けて出す(tmp_path: Path) -> None:
    clock = _Clock(date(2026, 12, 29))
    _poster(tmp_path, _Webhook(), _Bot(), clock).post("1R の通知")
    webhook, bot = _Webhook(), _Bot()
    _poster(tmp_path, webhook, bot, clock).post("5R の通知")
    assert bot.started == [] and webhook.posts == [("スレッド1", "5R の通知")]


def test_日付が変わったら_新しいスレッドを作る(tmp_path: Path) -> None:
    webhook, bot, clock = _Webhook(), _Bot(), _Clock(date(2026, 12, 29))
    poster = _poster(tmp_path, webhook, bot, clock, members=("見る人",))
    poster.post("29日の通知")
    clock.today = date(2026, 12, 30)
    poster.post("30日の通知")
    assert [name for _, name in bot.started] == ["12/29（火）地方競馬", "12/30（水）地方競馬"]
    assert bot.members == [("スレッド1", "見る人"), ("スレッド2", "見る人")]
    assert webhook.posts == [("スレッド1", "29日の通知"), ("スレッド2", "30日の通知")]


def test_スレッドを作れない日は_チャンネルにそのまま出し_作り直さない(tmp_path: Path) -> None:
    webhook, bot = _Webhook(), _Bot(fail=True)
    poster = _poster(tmp_path, webhook, bot, _Clock(date(2026, 12, 29)))
    poster.post("1R の通知")
    poster.post("2R の通知")
    assert webhook.posts == [(None, "1R の通知"), (None, "2R の通知")]


def test_スレッドに出せなかった投稿は_チャンネルにそのまま出す(tmp_path: Path) -> None:
    webhook, bot = _Webhook(broken=frozenset({"スレッド1"})), _Bot()
    poster = _poster(tmp_path, webhook, bot, _Clock(date(2026, 12, 29)))
    poster.post("1R の通知")
    assert webhook.posts == [(None, "1R の通知")]


def test_中央と地方は_別のスレッド(tmp_path: Path) -> None:
    store, clock = DayThreadStore(tmp_path), _Clock(date(2026, 12, 27))
    local, central = _Bot(), _Bot()
    DayThreadPoster(_Webhook(), local, store, "地方競馬", today=clock, log=lambda _text: None).post("地方")
    DayThreadPoster(_Webhook(), central, store, "中央競馬", today=clock, log=lambda _text: None).post("中央")
    assert local.started == [("チャンネル", "12/27（日）地方競馬")] and central.started == [("チャンネル", "12/27（日）中央競馬")]
    assert store.load("2026-12-27", "地方競馬") == "スレッド1" and store.load("2026-12-28", "地方競馬") is None
