"""地方のその日の成績: 勝負のレースの買い目（直前の買い目）の成績（道具「地方の直前の買い目」の results.py と同じ表）をファイルに書き、その日と通算を Discord に投稿する文にする。"""

from __future__ import annotations

from pathlib import Path

from 共通 import render

from 地方の直前の買い目.late_digest import LateDigest
from 地方の直前の買い目.late_record import DEFAULT_OUT, LateRecord
from 地方の直前の買い目.late_summary import LateSummary
from 地方の直前の買い目.saved_late_bets import DEFAULT_FOLDER, SavedLateBets

from 発走前の通知.race_notice import RaceNotice

#: 開催日のフォルダの名前の形（YYYY-MM-DD）と、直前の買い目のファイルの名前の形。
_DAY_GLOB = "????-??-??"
_BETS_GLOB = "*.直前.json"
#: 通算を数える最初の開催日（最初から。今の決まりで書いた買い目だけが集まる）。
_FIRST_DAY = "0000-00-00"


class LocalDayResults:
    """1日の終わりの段（``DayClosing``）に差し込む、地方の成績。読むのは通知が書いた直前の買い目（``<開催日>/<rid>.直前.json``）と、
    地方の元DB の払戻。数えるのは、今の決まり（荒れそうなレースで、1番人気以外の軸から 6つの券種を買う）で書いた買い目だけ（``SavedLateBets``。前の決まりで書いた日は選び方が違うので出さない）。
    通知の文を 4対象の決めた方式のものに差し替えたレースの買い目は、通知していないので数えない（``SavedLateBets.notified``）。
    ``build`` は通算の表を ``reports/地方の直前の買い目/results.md`` に書き、文（その日と通算。``LateDigest``）にそのファイルを添付する。"""

    def __init__(self, folder: Path = DEFAULT_FOLDER, db_path: Path | None = None, out: Path = DEFAULT_OUT) -> None:
        self._folder = Path(folder)
        self._db = db_path
        self._out = Path(out)
        self._saved = SavedLateBets(self._folder)

    def days(self, since: str, before: str) -> list[str]:
        """``since`` 以上 ``before`` 未満（YYYY-MM-DD）で、今の決まりで書いた直前の買い目のある開催日を早い順に。"""
        folders = sorted(path for path in self._folder.glob(_DAY_GLOB) if path.is_dir() and since <= path.name < before)
        return [folder.name for folder in folders if any(folder.glob(_BETS_GLOB)) and self._saved.notified(folder.name, folder.name)]

    def waiting(self, day: str) -> int:
        """その日の、買う馬がいたのに払戻のまだ届いていないレースの数。"""
        return LateRecord.read(day, day, folder=self._folder, db_path=self._db).waiting()

    def build(self, day: str) -> RaceNotice:
        record = LateRecord.read(_FIRST_DAY, day, folder=self._folder, db_path=self._db)
        if not record.saved:
            raise LookupError(f"今の決まりで書いた直前の買い目のファイルがありません（{self._folder} の {day} まで）")
        title = f"地方の直前の買い目: 実際の通知の成績（{record.days[0]}〜{record.days[-1]}）"
        render.write(render.render(LateSummary().table(record.settled, title, record.note()), "markdown"), self._out, fmt="markdown")
        return RaceNotice(self._text(day, record), (self._out,))

    def _text(self, day: str, record: LateRecord) -> str:
        today = record.of_day(day)
        digest = LateDigest()
        first = f"{record.days[0][:4]}-{record.days[0][4:6]}-{record.days[0][6:]}"
        lines = [f"**{day} 地方の勝負の買い目の成績**（1点 100円）", *digest.lines("その日", today.settled),
                 *digest.lines(f"{first} からの通算", record.settled)]
        if today.waiting():
            lines.append(f"その日の結果待ち: {today.waiting()} レース（まだ数えていない）")
        return "\n".join(lines)
