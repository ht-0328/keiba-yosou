"""通知1回ぶんの、投稿の結果を記録に書くための控え。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from 発走前の通知.notice_record_store import NoticeRecordStore


@dataclass(frozen=True)
class NoticeReceipt:
    """通知の文を作る側（``RaceMessage``）が ``RaceNotice`` に付けて渡し、投稿する側（``NoticeDelivery``）が、投稿できたか失敗したかを
    同じ通知ID の記録に書く。"""

    store: NoticeRecordStore
    notice_id: str

    def posted(self, when: datetime) -> None:
        self.store.mark_posted(self.notice_id, when)

    def failed(self, when: datetime, failure: str) -> None:
        self.store.mark_failed(self.notice_id, when, failure)
