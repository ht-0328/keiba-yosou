"""期間の、候補案を比べるレース（投稿できた通知の記録と結果）を読む。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from 共通 import db

from その日の結果.day_finishes import DayFinishes
from その日の結果.day_payouts import DayPayouts
from 発走前の通知.notice_record_store import NoticeRecordStore

from 候補案の比較.candidate_race import CandidateRace
from 候補案の比較.day_not_ran import DayNotRan


class CandidateDays:
    """``read`` は ``since`` から ``until`` まで（両端を含む）の、投稿できた通知の記録があって、着順と払戻の届いたレースを、開催日・rid の順に返す。
    ``counts`` は、最後に読んだ期間の件数（通知の記録のある開催日・投稿できた通知のレース・結果の届いたレース）。
    通知の記録の無い日は、元DB を開かない。"""

    def __init__(self, records: NoticeRecordStore | None = None, db_path: Path | None = None) -> None:
        self._records = records or NoticeRecordStore()
        self._db = db_path
        self.counts: dict[str, int] = {}

    def read(self, since: date, until: date) -> list[CandidateRace]:
        races: list[CandidateRace] = []
        days = posted = 0
        for offset in range((until - since).days + 1):
            day = since + timedelta(days=offset)
            notified = self._records.settled(day)
            if not notified:
                continue
            days += 1
            posted += len(notified)
            races += self._day(day, notified)
        self.counts = {"通知の記録のある開催日": days, "投稿できた通知のレース": posted, "結果の届いたレース": len(races)}
        return races

    def _day(self, day: date, notified: dict) -> list[CandidateRace]:
        with db.open_db(self._db) as con:
            finishes = DayFinishes().read(con, day)
            payouts = DayPayouts().read(con, day)
            not_ran = DayNotRan().read(con, day)
        return [CandidateRace(record, frozenset(number for _, number in finishes[rid]), not_ran.get(rid, frozenset()), payouts)
                for rid, record in sorted(notified.items()) if rid in finishes and payouts.has(rid)]
