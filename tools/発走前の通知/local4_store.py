"""地方の4対象（ばんえい・交流重賞・高知ファイナル・南関東）の、1レースの判断と通知の文の置き場所と読み出し。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from 発走前の通知.folders import LOCAL4_FOLDER

#: 記録の項目の名前（書くのは研究「地方の4対象の予想」の analysis/live/decide.py）。
TARGET, TEXT, FAILURE = "対象", "文", "失敗"
#: 4対象でないレースの「対象」の値。
OTHER = "対象外"


class Local4Store:
    """``reports/発走前の通知/地方4対象/<開催日>/<rid>.json``。書くのは 4対象の予想（decide.py の ``--out``）で、ここは場所と読み出しだけ。
    4対象でないレースの記録は「対象外」とだけ書いてある。途中で失敗したレースの記録には「失敗」と理由が入る。"""

    def __init__(self, folder: Path = LOCAL4_FOLDER) -> None:
        self._folder = folder

    def path(self, rid: str) -> Path:
        return self._folder / f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}" / f"{rid}.json"

    def clear(self, rid: str) -> None:
        """前に作った記録を消す（作り直しに失敗したとき、古い判断を通知しないように）。"""
        self.path(rid).unlink(missing_ok=True)

    def saved_at(self, rid: str) -> datetime | None:
        path = self.path(rid)
        return datetime.fromtimestamp(path.stat().st_mtime) if path.is_file() else None

    def load(self, rid: str) -> dict[str, Any] | None:
        """記録（無いか、書きかけで読めなければ None）。"""
        path = self.path(rid)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def ready(self, rid: str) -> bool:
        """4対象のレースで、通知の文までできているか。"""
        record = self.load(rid)
        return bool(record) and record.get(TARGET) not in (None, OTHER) and bool(record.get(TEXT)) and not record.get(FAILURE)

    def days(self, since: str, before: str) -> list[str]:
        """``since`` 以上 ``before`` 未満（YYYY-MM-DD）で、4対象のレースの判断がある開催日を早い順に。"""
        folders = sorted(path for path in self._folder.glob("????-??-??") if path.is_dir() and since <= path.name < before)
        return [folder.name for folder in folders if any(self.ready(path.stem) for path in folder.glob("*.json"))]
