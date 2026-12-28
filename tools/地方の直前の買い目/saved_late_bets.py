"""発走前の通知が書いた直前の買い目のファイル（``<開催日>/<rid>.直前.json``）を、期間で集める。"""

from __future__ import annotations

from pathlib import Path

from .late_bet_file import LateBetFile
from .late_bets import LateBets
from .replaced_notices import ReplacedNotices

#: 既定の置き場所（発走前の通知の地方の予想のフォルダ。Git 対象外）。
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_FOLDER = PROJECT / "reports" / "発走前の通知" / "地方"
_SUFFIX = ".直前.json"


class SavedLateBets:
    """開催日のフォルダ名は YYYY-MM-DD。``read`` は（レースID, 直前の買い目）を開催日・レースID の順に返す。
    集めるのは、今の決まり（``late_bets.RULE``。荒れそうなレースで、1番人気以外の軸から 6つの券種を買う）で書いたファイルだけ。
    前の決まりで書いたファイルは、買う馬の選び方が違うので入れない。
    ``notified`` は、そのうち通知に出したものだけ（通知の文を 4対象の決めた方式のものに差し替えたレースを除く。``ReplacedNotices``）。"""

    def __init__(self, folder: Path = DEFAULT_FOLDER, file: LateBetFile | None = None, replaced: ReplacedNotices | None = None) -> None:
        self._folder = folder
        self._file = file or LateBetFile()
        self._replaced = replaced or ReplacedNotices.beside(folder)

    def read(self, day_from: str, day_to: str) -> list[tuple[str, LateBets]]:
        """``day_from``〜``day_to``（YYYY-MM-DD。両端を含む）のファイル。"""
        days = sorted(path for path in self._folder.glob("????-??-??") if path.is_dir() and day_from <= path.name <= day_to)
        found: list[tuple[str, LateBets]] = []
        for day in days:
            for path in sorted(day.glob(f"*{_SUFFIX}")):
                bets = self._file.read(path)
                if bets is not None and bets.current:
                    found.append((path.name.removesuffix(_SUFFIX), bets))
        return found

    def notified(self, day_from: str, day_to: str) -> list[tuple[str, LateBets]]:
        """``read`` のうち、通知に出した買い目だけ（実際の通知の成績は、これを数える）。"""
        return [(rid, bets) for rid, bets in self.read(day_from, day_to) if not self._replaced.has(rid)]
