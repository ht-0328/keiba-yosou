"""通知の文を、4対象（ばんえい・交流重賞・高知ファイナル・南関東）の決めた方式のものに差し替えたレース。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: 4対象の判断の記録の置き場所の名前（発走前の通知のフォルダの下。直前の買い目のフォルダ「地方」の隣）。
FOLDER_NAME = "地方4対象"
#: 記録の項目の名前（書くのは研究「地方の4対象の予想」の analysis/live/decide.py）。
TARGET, TEXT, FAILURE, REPLAY = "対象", "文", "失敗", "確かめ（過去のレース）"
#: 4対象でないレースの「対象」の値と、対象を調べる前に失敗したときの値。
OTHER, UNKNOWN = "対象外", "不明"


class ReplacedNotices:
    """``<置き場所>/<開催日>/<rid>.json``（4対象の1レースの判断と通知の文）。4対象のレースで文までできていれば、通知にはその文だけを出す。
    そのレースの直前の買い目は、ファイルに書いただけで通知していないので、実際の通知の成績には数えない（``SavedLateBets.notified``）。
    4対象でないレース（「対象外」とだけ書いてある）・途中で失敗したレース・記録の無いレースは、これまでの文を通知している。"""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    @classmethod
    def beside(cls, late_folder: Path) -> ReplacedNotices:
        """直前の買い目のフォルダ（``…/発走前の通知/地方``）の隣の置き場所。"""
        return cls(late_folder.parent / FOLDER_NAME)

    def path(self, rid: str) -> Path:
        return self._folder / f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}" / f"{rid}.json"

    def load(self, rid: str) -> dict[str, Any] | None:
        """記録（無いか、書きかけで読めなければ None）。"""
        path = self.path(rid)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def has(self, rid: str) -> bool:
        """4対象のレースで、通知の文までできているか（その文を通知したレース）。過去のレースの確かめの記録は入れない。"""
        record = self.load(rid)
        if not record or record.get(TARGET) in (None, OTHER, UNKNOWN):
            return False
        return bool(record.get(TEXT)) and not record.get(FAILURE) and not record.get(REPLAY)
