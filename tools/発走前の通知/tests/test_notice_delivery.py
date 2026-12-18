"""NoticeDelivery（文を作って投稿する段）のテスト。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from 発走前の通知.notice_delivery import NoticeDelivery
from 発走前の通知.race_notice import RaceNotice


class _Poster:
    def __init__(self) -> None:
        self.posts: list[tuple[str, tuple]] = []

    def post(self, text: str, attachments=()) -> None:
        self.posts.append((text, tuple(attachments)))


def test_AIだけの予想を添付つきで先に投稿し_続けてAIとロジックの予想を別に投稿する() -> None:
    poster = _Poster()
    delivery = NoticeDelivery(poster, lambda: datetime(2026, 11, 28, 10), lambda seconds: None, lambda text: None)
    notice = RaceNotice("AI の予想", (Path("a.png"),), ("AI＋ロジック予想",))
    assert delivery.deliver("京都 1R", lambda: notice, datetime(2026, 11, 28, 11))
    assert poster.posts == [("AI の予想", (Path("a.png"),)), ("AI＋ロジック予想", ())]


class _Receipt:
    """投稿の結果を書かれた順に覚える控え。``broken`` なら書くときに失敗する。"""

    notice_id = "2026112808050101-20261128T100000"

    def __init__(self, broken: bool = False) -> None:
        self.written: list[tuple] = []
        self._broken = broken

    def posted(self, when: datetime) -> None:
        if self._broken:
            raise OSError("書けない")
        self.written.append(("成功", when))

    def failed(self, when: datetime, failure: str) -> None:
        self.written.append(("失敗", when, failure))


class _BrokenPoster:
    def __init__(self) -> None:
        self.posts: list[str] = []

    def post(self, text: str, attachments=()) -> None:
        if attachments:
            raise ConnectionError("届かない")
        self.posts.append(text)


def test_投稿できたら_通知の控えに成功と書く() -> None:
    now = datetime(2026, 11, 28, 10)
    receipt = _Receipt()
    delivery = NoticeDelivery(_Poster(), lambda: now, lambda seconds: None, lambda text: None)
    assert delivery.deliver("京都 1R", lambda: RaceNotice("AI の予想", (Path("a.png"),), receipt=receipt), datetime(2026, 11, 28, 11))
    assert receipt.written == [("成功", now)]


def test_投稿に失敗したら_通知の控えに失敗と理由を書いて_失敗を知らせる() -> None:
    now = datetime(2026, 11, 28, 10)
    receipt, poster = _Receipt(), _BrokenPoster()
    delivery = NoticeDelivery(poster, lambda: now, lambda seconds: None, lambda text: None)
    assert not delivery.deliver("京都 1R", lambda: RaceNotice("AI の予想", (Path("a.png"),), receipt=receipt), datetime(2026, 11, 28, 11))
    assert receipt.written == [("失敗", now, "ConnectionError: 届かない")]
    assert len(poster.posts) == 1 and poster.posts[0].startswith("⚠")


def test_控えに書けなくても_通知は止めない() -> None:
    poster, logs = _Poster(), []
    delivery = NoticeDelivery(poster, lambda: datetime(2026, 11, 28, 10), lambda seconds: None, logs.append)
    notice = RaceNotice("AI の予想", (Path("a.png"),), ("AI＋ロジック予想",), receipt=_Receipt(broken=True))
    assert delivery.deliver("京都 1R", lambda: notice, datetime(2026, 11, 28, 11))
    assert [text for text, _ in poster.posts] == ["AI の予想", "AI＋ロジック予想"]
    assert any("通知の記録に投稿の結果を書けませんでした" in line for line in logs)
