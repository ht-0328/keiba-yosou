"""期間の、発走前の通知が出した直前の買い目と、確定の払戻で数えた精算。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from 共通 import db

from .late_bets import BATTLE, UNDECIDED, LateBets
from .late_pick import LatePick
from .late_settlement import COLUMNS, LateSettlement
from .repository import ExactaPayoutRepository, TrifectaPayoutRepository, WinPayoutRepository
from .saved_late_bets import DEFAULT_FOLDER, PROJECT, SavedLateBets

#: 通算の成績の表を書く場所（Git 対象外）。
DEFAULT_OUT = PROJECT / "reports" / "地方の直前の買い目" / "results.md"


@dataclass(frozen=True)
class LateRecord:
    """``saved`` は（レースID, 直前の買い目）を開催日・レースID の順に、``settled`` は結果のある馬の成績の表（1頭1行。``LateSettlement``）。
    道具の ``results.py`` と、発走前の通知のその日の成績（``発走前の通知/local_day_results.py``）が同じ読み方で使う。"""

    saved: list[tuple[str, LateBets]]
    settled: pd.DataFrame

    @classmethod
    def read(cls, day_from: str, day_to: str, *, folder: Path = DEFAULT_FOLDER, db_path: Path | None = None) -> LateRecord:
        """``day_from``〜``day_to``（YYYY-MM-DD。両端を含む）。買い目のファイルが無ければ、元DB を開かずに空を返す。"""
        saved = SavedLateBets(folder).read(day_from, day_to)
        if not saved:
            return cls([], pd.DataFrame(columns=list(COLUMNS)))
        first, last = saved[0][0][:8], saved[-1][0][:8]
        with db.open_db(db_path, default=db.LOCAL) as con:
            settlement = LateSettlement(WinPayoutRepository(con).load(first, last), ExactaPayoutRepository(con).load(first, last),
                                        TrifectaPayoutRepository(con).load(first, last))
        picks = [(rid, pick) for rid, bets in saved for pick in bets.picks]
        return cls(saved, settlement.settle(picks))

    @property
    def picks(self) -> list[tuple[str, LatePick]]:
        """（レースID, 買った馬）の並び。"""
        return [(rid, pick) for rid, bets in self.saved for pick in bets.picks]

    @property
    def days(self) -> list[str]:
        """買い目のファイルのある開催日（YYYYMMDD）を早い順に。"""
        return sorted({rid[:8] for rid, _ in self.saved})

    def waiting(self) -> int:
        """買う馬がいたのに、結果（払戻）のまだ無いレースの数。"""
        return len({rid for rid, _ in self.picks} - {str(rid) for rid in self.settled["race_id"]})

    def of_day(self, day: str) -> LateRecord:
        """その開催日（YYYY-MM-DD）だけ。"""
        key = day.replace("-", "")
        settled = self.settled[self.settled["race_id"].astype(str).str[:8] == key]
        return LateRecord([(rid, bets) for rid, bets in self.saved if rid[:8] == key], settled)

    def note(self) -> str:
        """何レースのうち何レースを買ったかの1行。"""
        battles = sum(1 for _, bets in self.saved if bets.kind == BATTLE)
        unavailable = sum(1 for _, bets in self.saved if bets.kind == UNDECIDED)
        return (f"通知が型を決めようとした {len(self.saved):,} レースのうち、勝負のレースは {battles:,} レース、"
                f"材料がそろわず決められなかったのは {unavailable:,} レース。結果のあるのは {len(self.settled):,} レース。1点 100円。")
