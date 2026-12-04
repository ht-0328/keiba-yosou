"""1日の終わりの段: 最後のレースのあとに結果を取り込み、その日の成績を作って Discord に投稿する。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta

from 発走前の通知.day_notifier_protocols import DayResults, Poster, ResultFetcher
from 発走前の通知.notice_delivery import NoticeDelivery
from 発走前の通知.posted_results import PostedResults

#: 最後のレースの発走から、結果を取り込み始めるまでの待ち（着順と払戻の速報は、発走の 10〜30 分後に届く）。
RESULT_WAIT = timedelta(minutes=30)
#: 結果待ちのレースが残っているときに、取り直すまでの待ち。
RESULT_RETRY = timedelta(minutes=10)
#: 最後のレースの発走からこれだけたっても結果待ちが残っていれば、届いた分だけで投稿する（残りは次に起動した朝に投稿し直す）。
RESULT_LIMIT = timedelta(minutes=70)
#: 待つときに1回に眠る長さの上限。
MAX_NAP = timedelta(minutes=5)
#: 朝にさかのぼって投稿する日数（速報の提供期間が約1週間なので、それより前の結果は取り直せない）。
CATCH_UP_DAYS = 7


class DayClosing:
    """成績を人が手で作らなくても毎日たまるようにする段（``DayNotifier`` が呼ぶ）。

    - ``close``: 最後のレースの発走の 30 分後まで待ち、結果の速報を取り込んで、その日の成績（``DayResults.build``）を投稿する。
      結果待ちのレースがあれば 10 分おきに取り直し、発走の 70 分後には届いた分だけで投稿する。
    - ``catch_up``: 朝に、予想はあるのに成績を投稿していない前の日（7 日前まで）を、古い順に投稿する。パソコンを切るなどで
      通知が最後のレースまで動かなかった日と、結果待ちを残して投稿した日がここで埋まる。

    投稿した日は ``PostedResults`` に残す（結果待ちを残して投稿した日は残さず、次の朝に投稿し直す）。失敗したら、その旨を投稿して続ける。
    時計と眠りは差し替えられる（テストのため）。
    """

    def __init__(self, results: DayResults, fetcher: ResultFetcher, posted: PostedResults, poster: Poster, delivery: NoticeDelivery, *,
                 now: Callable[[], datetime], sleep: Callable[[float], None], log: Callable[[str], None]) -> None:
        self._results = results
        self._fetcher = fetcher
        self._posted = posted
        self._poster = poster
        self._delivery = delivery
        self._now = now
        self._sleep = sleep
        self._log = log

    def catch_up(self, today: str) -> int:
        """``today`` より前の、まだ成績を投稿していない開催日を投稿する。投稿できた日数を返す。"""
        since = (date.fromisoformat(today) - timedelta(days=CATCH_UP_DAYS)).isoformat()
        try:
            days = [day for day in self._results.days(since, today) if not self._posted.has(day)]
        except Exception as error:  # noqa: BLE001 — 成績を出せなくても、その日の通知は始める
            self._log(f"成績を投稿していない日を調べられませんでした。{error}")
            return 0
        return sum(int(self._post_after_fetch(day)) for day in days)

    def close(self, day: str, last_post: datetime) -> bool:
        """その日の成績を投稿する。投稿できたら True（もう投稿してある日は何もせず False）。"""
        if self._posted.has(day):
            self._log(f"{day} の成績はもう投稿してあります")
            return False
        self._wait_until(last_post + RESULT_WAIT, day)
        give_up = last_post + RESULT_LIMIT
        waiting = self._waiting_after_fetch(day)
        while waiting and self._now() + RESULT_RETRY <= give_up:
            self._log(f"{day} の成績: 結果待ちが {waiting} レースあります。{RESULT_RETRY.total_seconds() / 60:.0f} 分待って取り直します")
            self._sleep(RESULT_RETRY.total_seconds())
            waiting = self._waiting_after_fetch(day)
        return self._post(day, final=not waiting)

    def _post_after_fetch(self, day: str) -> bool:
        self._log(f"{day} の成績をまだ投稿していないので、結果を取り込んで投稿します")
        self._fetch(day)
        return self._post(day, final=True)

    def _waiting_after_fetch(self, day: str) -> int:
        """結果の速報を取り直して、結果待ちのレースの数を数える。数えられなければ 1（まだ待つ）。"""
        self._fetch(day)
        try:
            return self._results.waiting(day)
        except Exception as error:  # noqa: BLE001 — 元DB が使用中などで数えられないときは、待って数え直す
            self._log(f"{day} の成績: 結果待ちのレースを数えられませんでした。{error}")
            return 1

    def _fetch(self, day: str) -> None:
        """結果の速報を取り込む。取れなくても止めない（元DB にある結果で数える）。"""
        try:
            self._fetcher.fetch_results(day)
        except Exception as error:  # noqa: BLE001 — 取り込めなくても、元DB にある結果で成績を出す
            self._log(f"{day} の成績: 結果の速報を取り込めませんでした（元DB にある結果で数えます）。{error}")

    def _post(self, day: str, *, final: bool) -> bool:
        """成績の文を作って投稿する。``final`` なら投稿済みとして残す。"""
        label = f"{day} の成績"
        try:
            notice = self._results.build(day)
            self._poster.post(notice.text, notice.attachments)
        except Exception as error:  # noqa: BLE001 — 成績を出せなくても通知は止めず、理由を投稿する
            self._delivery.warn(label, f"{label}を投稿できませんでした。\n{error}")
            return False
        self._log(f"{label}: 投稿しました" if final else f"{label}: 結果待ちを残して投稿しました（次に起動した朝に投稿し直します）")
        if final:
            self._posted.add(day, notice.text)
        return True

    def _wait_until(self, when: datetime, day: str) -> None:
        remaining = when - self._now()
        while remaining > timedelta(0):
            self._log(f"{day} の成績: {when:%H:%M} まで結果を待ちます（あと {remaining.total_seconds() / 60:.0f} 分）")
            self._sleep(min(remaining, MAX_NAP).total_seconds())
            remaining = when - self._now()
