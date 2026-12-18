"""中央の通知の記録を ``reports/発走前の通知/通知の記録/中央/`` に書く・読む。"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from 発走前の通知.folders import NOTICE_RECORD_FOLDER
from 発走前の通知.notice_record import NoticeRecord


class NoticeRecordStore:
    """1回の通知につき1つのファイル（``<置き場所>/<開催日>/<通知ID>.json``）。同じレースを通知し直しても、前の記録は書き換えない
    （通知ID が違うので別のファイルになる）。書き換えるのは、同じ通知の投稿の結果だけ（``mark_posted``・``mark_failed``）。

    ``settled`` は、その開催日の rid → 精算する記録。投稿できた記録のうち、いちばん後に作ったもの1つだけを選ぶ
    （通知し直しても同じレースを二重に精算しない。投稿できなかった記録は精算しない）。
    """

    def __init__(self, folder: Path = NOTICE_RECORD_FOLDER) -> None:
        self._folder = Path(folder)

    @property
    def folder(self) -> Path:
        return self._folder

    def save(self, record: NoticeRecord) -> Path:
        path = self._path(record.notice_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        return path

    def load(self, notice_id: str) -> NoticeRecord | None:
        path = self._path(notice_id)
        return NoticeRecord.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None

    def mark_posted(self, notice_id: str, when: datetime) -> None:
        """投稿できたと書く。記録が無ければ ``LookupError``。"""
        self.save(self._existing(notice_id).delivered(when))

    def mark_failed(self, notice_id: str, when: datetime, failure: str) -> None:
        """投稿に失敗したと書く。記録が無ければ ``LookupError``。"""
        self.save(self._existing(notice_id).undelivered(when, failure))

    def load_day(self, day: date) -> list[NoticeRecord]:
        """その開催日の記録を全部、作った時刻の順（同じ時刻は通知ID の順）で。無ければ空。"""
        folder = self._folder / day.isoformat()
        if not folder.is_dir():
            return []
        records = [NoticeRecord.from_dict(json.loads(path.read_text(encoding="utf-8"))) for path in sorted(folder.glob("*.json"))]
        return sorted(records, key=lambda record: (record.made_at, record.notice_id))

    def settled(self, day: date) -> dict[str, NoticeRecord]:
        return {record.rid: record for record in self.load_day(day) if record.posted}

    def _existing(self, notice_id: str) -> NoticeRecord:
        record = self.load(notice_id)
        if record is None:
            raise LookupError(f"通知の記録がありません（{notice_id}）")
        return record

    def _path(self, notice_id: str) -> Path:
        rid = notice_id.split("-")[0]
        return self._folder / f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}" / f"{notice_id}.json"
