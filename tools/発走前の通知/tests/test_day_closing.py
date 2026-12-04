"""DayClosing（1日の終わりの段）と PostedResults（投稿済みの記録）のテスト。取り込み・成績・投稿・時計は全部差し替える。値は架空。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from 発走前の通知.day_closing import DayClosing
from 発走前の通知.notice_delivery import NoticeDelivery
from 発走前の通知.posted_results import PostedResults
from 発走前の通知.race_notice import RaceNotice

DAY = "2025-04-19"
#: 最後のレースの発走。
LAST_POST = datetime(2025, 4, 19, 16, 0)


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start
        self.naps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.naps.append(seconds)
        self.now += timedelta(seconds=seconds)


class _Results:
    """``waiting`` は呼ぶたびに ``waits`` の先頭から返す（無くなれば 0）。``fail`` の日は ``build`` が失敗する。"""

    def __init__(self, days: list[str] | None = None, waits: list[int] | None = None, fail: str = "") -> None:
        self._days = days or []
        self._waits = list(waits or [])
        self._fail = fail
        self.asked: tuple[str, str] | None = None

    def days(self, since: str, before: str) -> list[str]:
        self.asked = (since, before)
        return list(self._days)

    def waiting(self, day: str) -> int:
        return self._waits.pop(0) if self._waits else 0

    def build(self, day: str) -> RaceNotice:
        if day == self._fail:
            raise LookupError("予想の結果がありません")
        return RaceNotice(f"成績 {day}", (Path(f"{day}.md"),))


class _Fetcher:
    def __init__(self, fail: bool = False) -> None:
        self.days: list[str] = []
        self._fail = fail

    def fetch_results(self, day: str) -> None:
        self.days.append(day)
        if self._fail:
            raise OSError("uv が見つかりません")


class _Poster:
    def __init__(self) -> None:
        self.posts: list[tuple[str, tuple[Path, ...]]] = []

    def post(self, text: str, attachments=()) -> None:
        self.posts.append((text, tuple(attachments)))


def _closing(tmp_path: Path, clock: _Clock, results: _Results, fetcher: _Fetcher, poster: _Poster, *, keep: bool = True) -> DayClosing:
    delivery = NoticeDelivery(poster, lambda: clock.now, clock.sleep, lambda _: None)
    return DayClosing(results, fetcher, PostedResults(tmp_path, "中央-", keep=keep), poster, delivery,
                      now=lambda: clock.now, sleep=clock.sleep, log=lambda _: None)


def test_最後の発走の30分後まで待って結果を取り込み_成績を投稿して残す(tmp_path: Path) -> None:
    clock, fetcher, poster = _Clock(datetime(2025, 4, 19, 15, 52)), _Fetcher(), _Poster()
    assert _closing(tmp_path, clock, _Results(), fetcher, poster).close(DAY, LAST_POST) is True
    # 16:30 まで 5分ずつ7回と残りの3分
    assert clock.naps == [300.0] * 7 + [180.0]
    assert fetcher.days == [DAY]
    assert poster.posts == [(f"成績 {DAY}", (Path(f"{DAY}.md"),))]
    assert (tmp_path / f"中央-{DAY}.md").read_text(encoding="utf-8") == f"成績 {DAY}\n"


def test_結果待ちがあれば10分おきに取り直し_そろったら投稿する(tmp_path: Path) -> None:
    clock, fetcher, poster = _Clock(datetime(2025, 4, 19, 16, 30)), _Fetcher(), _Poster()
    assert _closing(tmp_path, clock, _Results(waits=[2, 1, 0]), fetcher, poster).close(DAY, LAST_POST) is True
    assert clock.naps == [600.0, 600.0] and fetcher.days == [DAY] * 3
    assert PostedResults(tmp_path, "中央-").has(DAY)


def test_発走の70分後にも結果待ちが残れば_届いた分で投稿して_投稿済みにはしない(tmp_path: Path) -> None:
    clock, fetcher, poster = _Clock(datetime(2025, 4, 19, 16, 30)), _Fetcher(), _Poster()
    assert _closing(tmp_path, clock, _Results(waits=[1] * 9), fetcher, poster).close(DAY, LAST_POST) is True
    # 16:30・16:40・16:50・17:00・17:10 に取り直し、17:10 で打ち切る
    assert clock.naps == [600.0] * 4 and clock.now == datetime(2025, 4, 19, 17, 10)
    assert [text for text, _ in poster.posts] == [f"成績 {DAY}"]
    assert not PostedResults(tmp_path, "中央-").has(DAY)          # 次の朝のさかのぼりで投稿し直す


def test_投稿済みの日は何もしない_取り込みが失敗しても元DBの結果で投稿する(tmp_path: Path) -> None:
    clock, poster = _Clock(datetime(2025, 4, 19, 17, 0)), _Poster()
    assert _closing(tmp_path, clock, _Results(), _Fetcher(fail=True), poster).close(DAY, LAST_POST) is True
    assert len(poster.posts) == 1
    again = _Fetcher()
    assert _closing(tmp_path, clock, _Results(), again, poster).close(DAY, LAST_POST) is False
    assert again.days == [] and len(poster.posts) == 1


def test_成績を作れなければ知らせて_投稿済みにはしない(tmp_path: Path) -> None:
    clock, poster = _Clock(datetime(2025, 4, 19, 17, 0)), _Poster()
    assert _closing(tmp_path, clock, _Results(fail=DAY), _Fetcher(), poster).close(DAY, LAST_POST) is False
    assert poster.posts[0][0] == f"⚠ {DAY} の成績を投稿できませんでした。\n予想の結果がありません"
    assert not PostedResults(tmp_path, "中央-").has(DAY)


def test_朝は_成績を投稿していない前の日を7日前までさかのぼって古い順に投稿する(tmp_path: Path) -> None:
    clock, fetcher, poster = _Clock(datetime(2025, 4, 19, 8, 30)), _Fetcher(), _Poster()
    PostedResults(tmp_path, "中央-").add("2025-04-13", "前に投稿した文")
    results = _Results(days=["2025-04-12", "2025-04-13", "2025-04-18"])
    assert _closing(tmp_path, clock, results, fetcher, poster).catch_up(DAY) == 2
    assert results.asked == ("2025-04-12", DAY)
    assert fetcher.days == ["2025-04-12", "2025-04-18"]
    assert [text for text, _ in poster.posts] == ["成績 2025-04-12", "成績 2025-04-18"]
    assert clock.naps == []                                      # 朝は待たない
    assert PostedResults(tmp_path, "中央-").has("2025-04-18")


def test_朝のさかのぼりは_1日が失敗しても残りの日を投稿する(tmp_path: Path) -> None:
    clock, poster = _Clock(datetime(2025, 4, 19, 8, 30)), _Poster()
    results = _Results(days=["2025-04-17", "2025-04-18"], fail="2025-04-17")
    assert _closing(tmp_path, clock, results, _Fetcher(), poster).catch_up(DAY) == 1
    assert poster.posts[0][0].startswith("⚠ 2025-04-17 の成績を投稿できませんでした。")
    assert poster.posts[1][0] == "成績 2025-04-18"


def test_画面に出すだけのときは_投稿済みにしない(tmp_path: Path) -> None:
    clock, poster = _Clock(datetime(2025, 4, 19, 17, 0)), _Poster()
    assert _closing(tmp_path, clock, _Results(), _Fetcher(), poster, keep=False).close(DAY, LAST_POST) is True
    assert not PostedResults(tmp_path, "中央-").has(DAY) and list(tmp_path.iterdir()) == []


def test_中央と地方の投稿済みは別に持つ(tmp_path: Path) -> None:
    PostedResults(tmp_path, "地方-").add(DAY, "文")
    assert PostedResults(tmp_path, "地方-").has(DAY) and not PostedResults(tmp_path, "中央-").has(DAY)
